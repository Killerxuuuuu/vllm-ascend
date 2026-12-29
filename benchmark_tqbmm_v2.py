# SPDX-License-Identifier: Apache-2.0
"""Isolated A3 V2 experiment. Parent/--dry-run need only the Python stdlib."""

import argparse
import csv
import faulthandler
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import tempfile
from dataclasses import asdict, replace
from pathlib import Path
from statistics import median
from types import MappingProxyType
from unittest.mock import patch

from tools.dsv4_a3_wo.runtime_options import internal_format_enabled
from tools.dsv4_a3_wo.tune_tqbmm import WorkerFailure, run_worker, write_json

ROOT = Path(__file__).resolve().parent
LAYOUT_CASES = ("composition", "native_prepacked", "v2", "v2_prepacked")
MACRO_CASES = ("v2_macro", "v2_macro_prepacked")
TILE_MAJOR_CASE = "v2_macro_tile_major"
L0_PAIR_CASE = "v2_macro_l0_pair"
L0_QUAD_CASE = "v2_macro_l0_quad"
W_LOOKAHEAD_CASE = "v2_macro_w_lookahead"
L0_AB_CASES = ("composition", "native_prepacked", TILE_MAJOR_CASE, L0_PAIR_CASE)
RAW_CASES = ("P0", "P1", "PK", "PA", "PAK", "PWK256", "PWK512", "PWK512R", "PWK512R2", "PWK512F")
R_SWEEP_TOKENS = 8192
R_SWEEP = (
    "WKN512R-on", "WKN512RU2-on", "WKN512RU4-on", "WKN512RU8-on",
    "WKN512RS-on", "WKN512RSU2-on", "WKN512RSU4-on", "WKN512RSU8-on",
)
R_SUPPLY_CASES = ("WKN512RW-on", "WKN512RWL-on", "WKN512RA-on", "WKN512RAW-on", "WKN512RA512-on")
R_LOOKAHEAD_CASES = ("WKN512RWL-MBoff-on", "WKN512RWL2-on", "WKN512RWL2-MBoff-on")
R_SPLIT_CASES = ("WKN512RN64-on", "WKN512RAN64-on", "WKN512RK64-on", "WKN512RAK64-on")
# Keep the part before '-' identical: all four cases bind the same R kernel.
R_SYNC_FLAGS = ("--enable-hivm-graph-sync-solver", "--enable-hivm-cross-core-gss")
R_SYNC_CASES = MappingProxyType({
    "WKN512R-on": (None, None),  # preserve the installed compiler defaults
    "WKN512R-S1-on": (False, True),
    "WKN512R-S2-on": (False, False),
    "WKN512R-S3-on": (True, False),
})
STRUCTURE_CASES = (
    *RAW_CASES, "K", "N-off", "KN-off", "N-on", "KN-on", "KNG-on", "KNS-on", "KNGS-on",
    "AN-on", "AKN-on", "WKN256-on", "WKN512-on",
    *R_SWEEP, *R_SUPPLY_CASES, *R_LOOKAHEAD_CASES, *R_SPLIT_CASES,
    *(case for case in R_SYNC_CASES if case not in R_SWEEP),
    "WKN512R2-on", "WKN512F-on", "WKN512V-on", "WKN512FV-on",
)
PROFILE_CONTROLS = ("B", "I")
PROFILE_STACK_SECONDS = 90


def v1_options():
    return {"block_shape": (128, 64, 128), "num_stages": 2, "reuse_m": 1, "reuse_n": 2}


def configure_internal_format(torch_npu):
    # On torch_npu 2.10 the Python config is a setter, not a getter.
    torch_npu.npu.config.allow_internal_format = True
    enabled = internal_format_enabled(torch_npu._C._npu_getOption("ALLOW_INTERNAL_FORMAT"))
    if not enabled:
        raise RuntimeError("V2 benchmark requires ALLOW_INTERNAL_FORMAT=enable, but the runtime reports it disabled")
    return enabled


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quant-model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New directory, never overwrite an existing run")
    parser.add_argument("--tokens", type=int, nargs="+", help="Default: 1024 8192; R sweeps default to 8192")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument("--tp-size", type=int, default=8)
    parser.add_argument("--tp-rank", type=int, default=0)
    parser.add_argument("--block-shape", type=int, nargs=3, default=[64, 64, 64], metavar=("M", "N", "DOT_K"))
    parser.add_argument("--panel-k", type=int, default=128)
    parser.add_argument("--num-stages", type=int, choices=[1, 2], default=2)
    parser.add_argument(
        "--programs", type=int, default=0, help="0 queries num_aicore; otherwise explicit persistent programs"
    )
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=60)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--graph-batch-size", type=int, default=4)
    parser.add_argument("--timing-mode", choices=["eager", "graph", "both"], default="both")
    parser.add_argument("--timeout", type=int, default=900, help="Timeout per fresh T/seed process, seconds")
    parser.add_argument("--check-only", action="store_true")
    sweeps = parser.add_mutually_exclusive_group()
    sweeps.add_argument(
        "--r-sweep", action="store_true",
        help="Compare WKN512R with K unroll 2/4/8, fixed-shape RS and combinations at T=8192.",
    )
    sweeps.add_argument(
        "--r-supply", action="store_true",
        help="Compare R with RW/RWL (W first/lookahead) and RA/RAW/RA512 (asymmetric X/W panels).",
    )
    sweeps.add_argument(
        "--r-lookahead", action="store_true",
        help="Compare R, RWL without automatic multi-buffering, and pair-local RWL2 with and without it.",
    )
    sweeps.add_argument(
        "--r-split", action="store_true",
        help="R and RA512 vs two 64 KiB W loads split along N or K, keeping dot K=512.",
    )
    sweeps.add_argument(
        "--r-sync", action="store_true",
        help="Compare unchanged R against S1 (intra-core InjectSync), S2 (both legacy), S3 (legacy cross-core).",
    )
    parser.add_argument(
        "--dump-sync-ir", action="store_true",
        help="Save post-sync BiShengIR and MmadL1 events for R/S1/S2/S3 only, outside timing.",
    )
    parser.add_argument(
        "--structure-cases", nargs="+", choices=STRUCTURE_CASES,
        help="A/B/I + probe. P* raw INT32. Wide 512: R persistent, R2 paired, F prefetch, V delayed store, FV both.",
    )
    parser.add_argument(
        "--profile-targets", nargs="+", choices=(*PROFILE_CONTROLS, *STRUCTURE_CASES),
        help="Profile exactly these structure targets in separate processes, without adding B or I.",
    )
    parser.add_argument("--layout-abcd", action="store_true", help="G=1 prequantized native/layout comparison, no V1")
    parser.add_argument(
        "--macro-tile",
        type=int,
        nargs=2,
        metavar=("BM", "BN"),
        help="Add original/packed block-IO kernels to ABCD. BK and stages match the V2 control.",
    )
    parser.add_argument(
        "--tile-major-weight",
        action="store_true",
        help="Add G: compare F with the same macro kernel reading a static tile-major W (setup excluded).",
    )
    parser.add_argument(
        "--l0-panel-ab",
        action="store_true",
        help="Focused A/B/G/H experiment. G and H share tile-major W, X, scales and output; H submits a K=512 dot.",
    )
    parser.add_argument(
        "--l0-quad", action="store_true", help="With --l0-panel-ab, also time I: K=1024 on H's buffers."
    )
    parser.add_argument("--w-lookahead", action="store_true", help="Add J alongside I; pre-load the next W panel.")
    parser.add_argument(
        "--macro-bind-off", action="store_true", help="A3 diagnostic: disable sub-block binding only for macro JITs."
    )
    parser.add_argument(
        "--profile-metric",
        choices=("PipeUtilization", "MemoryAccess", "L2Cache"),
        help="Profile Graph replays instead of timing; use --timing-mode graph with layout or structure cases.",
    )
    parser.add_argument(
        "--profile-cases",
        nargs="+",
        choices=(*LAYOUT_CASES, *MACRO_CASES, TILE_MAJOR_CASE, L0_PAIR_CASE, L0_QUAD_CASE, W_LOOKAHEAD_CASE),
        help="Default: all enabled layouts in the same worker",
    )
    parser.add_argument("--profile-replays", type=int, default=4)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.r_sweep or args.r_supply or args.r_lookahead or args.r_split or args.r_sync:
        if args.structure_cases or args.profile_targets or args.worker:
            parser.error("R sweeps replace --structure-cases and --profile-targets in the parent")
        if args.r_sweep:
            args.structure_cases = list(R_SWEEP)
        elif args.r_sync:
            args.structure_cases = list(R_SYNC_CASES)
        elif args.r_split:
            args.structure_cases = ["WKN512R-on", "WKN512RA512-on", *R_SPLIT_CASES]
        else:
            cases = R_LOOKAHEAD_CASES if args.r_lookahead else R_SUPPLY_CASES
            args.structure_cases = ["WKN512R-on", *cases]
        if args.tokens is None:
            args.tokens = [R_SWEEP_TOKENS]
    if args.profile_targets:
        if not args.profile_metric or args.structure_cases:
            parser.error("--profile-targets requires --profile-metric and replaces --structure-cases")
        args.structure_cases = args.profile_targets
    elif args.profile_metric and args.structure_cases and not args.worker:
        # A profiler stop can hang on the second capture in the same process.
        # Each T/seed gets independent B and I controls, not one pair per probe.
        args.structure_cases = [*PROFILE_CONTROLS, *args.structure_cases]
    if args.dump_sync_ir and (
        not args.structure_cases or not set(args.structure_cases).intersection(R_SYNC_CASES)
        or set(args.structure_cases).difference(R_SYNC_CASES, PROFILE_CONTROLS)
    ):
        parser.error("--dump-sync-ir requires --r-sync or R/S1/S2/S3 structure targets")
    if any(case.startswith("WKN512RS") for case in args.structure_cases or ()):
        if args.tokens and set(args.tokens) != {R_SWEEP_TOKENS}:
            parser.error("WKN512RS variants require --tokens 8192")
        args.tokens = [R_SWEEP_TOKENS]
    elif args.tokens is None:
        args.tokens = [1024, 8192]
    if args.structure_cases:
        if args.worker and len(args.structure_cases) != 1:
            parser.error("Each worker must have exactly one structure case")
        if any((args.l0_panel_ab, args.l0_quad, args.w_lookahead, args.macro_bind_off,
                args.profile_cases, args.layout_abcd, args.macro_tile, args.tile_major_weight)):
            parser.error("--structure-cases manages its own controls, binding and profiling targets")
        args.structure_cases = list(dict.fromkeys(args.structure_cases))
        args.l0_panel_ab = args.macro_bind_off = True
    if args.macro_bind_off and not args.l0_panel_ab:
        parser.error("--macro-bind-off requires --l0-panel-ab")
    if args.w_lookahead and not args.l0_quad:
        parser.error("--w-lookahead requires --l0-quad")
    if W_LOOKAHEAD_CASE in (args.profile_cases or ()) and not args.w_lookahead:
        parser.error(f"{W_LOOKAHEAD_CASE} requires --w-lookahead")
    if args.l0_quad and not args.l0_panel_ab:
        parser.error("--l0-quad requires --l0-panel-ab")
    if L0_QUAD_CASE in (args.profile_cases or ()) and not args.l0_quad:
        parser.error(f"{L0_QUAD_CASE} requires --l0-quad")
    if args.l0_panel_ab:
        if args.num_stages != 2 or args.macro_tile or args.layout_abcd or args.tile_major_weight:
            parser.error("--l0-panel-ab is a standalone A/B/G/H mode with fixed macro tiles and stages=2")
        if any(getattr(args, name) != parser.get_default(name) for name in ("block_shape", "panel_k", "programs")):
            parser.error("--l0-panel-ab fixes G/H scheduling; do not supply V2 persistent tuning options")
        if set(args.profile_cases or ()) - {*L0_AB_CASES, L0_QUAD_CASE, W_LOOKAHEAD_CASE}:
            parser.error("--l0-panel-ab only profiles A/B/G/H and enabled I/J variants")
        args.layout_abcd = True
        args.tile_major_weight = True
    elif L0_PAIR_CASE in (args.profile_cases or ()):
        parser.error(f"{L0_PAIR_CASE} requires --l0-panel-ab")
    if args.macro_tile and (
        not args.layout_abcd
        or any(size not in (16, 32, 64, 128) for size in args.macro_tile)
        or args.block_shape[2] not in (32, 64, 128)
    ):
        parser.error("--macro-tile requires --layout-abcd, BM/BN in 16,32,64,128 and BK in 32,64,128")
    if not args.macro_tile and any(name in MACRO_CASES for name in args.profile_cases or ()):
        parser.error("Macro profile cases require --macro-tile")
    if args.tile_major_weight and not (args.macro_tile or args.l0_panel_ab):
        parser.error("--tile-major-weight requires --macro-tile and --layout-abcd")
    if TILE_MAJOR_CASE in (args.profile_cases or ()) and not args.tile_major_weight:
        parser.error(f"{TILE_MAJOR_CASE} requires --tile-major-weight")
    if args.profile_metric and (not args.layout_abcd or args.timing_mode != "graph" or args.check_only):
        parser.error("--profile-metric requires --layout-abcd --timing-mode graph and is separate from --check-only")
    if args.profile_cases and not args.profile_metric:
        parser.error("--profile-cases requires --profile-metric")
    if args.profile_replays < 1:
        parser.error("--profile-replays must be positive")
    if any(value <= 0 for value in (*args.tokens, args.iterations, args.repeats, args.graph_batch_size, args.timeout)):
        parser.error("tokens/iterations/repeats/graph-batch-size/timeout must be positive")
    if (
        args.warmup < 1
        or args.programs < 0
        or args.layer < 0
        or args.tp_size < 1
        or not 0 <= args.tp_rank < args.tp_size
    ):
        parser.error("Require warmup>=1, programs>=0, layer>=0 and 0<=tp-rank<tp-size")
    args.tokens = list(dict.fromkeys(args.tokens))
    args.seeds = list(dict.fromkeys(args.seeds))
    if args.worker and (len(args.tokens) != 1 or len(args.seeds) != 1):
        parser.error("worker takes exactly one T and seed")
    return args


def worker_command(args, tokens, seed, structure_case=None):
    command = [
        sys.executable,
        "-u",
        str(Path(__file__).resolve()),
        "--worker",
        "--quant-model",
        str(args.quant_model.resolve()),
        "--output",
        str(args.output.resolve()),
        "--tokens",
        str(tokens),
        "--seeds",
        str(seed),
        "--device",
        args.device,
        "--layer",
        str(args.layer),
        "--tp-size",
        str(args.tp_size),
        "--tp-rank",
        str(args.tp_rank),
        "--num-stages",
        str(args.num_stages),
        "--warmup",
        str(args.warmup),
        "--iterations",
        str(args.iterations),
        "--repeats",
        str(args.repeats),
        "--graph-batch-size",
        str(args.graph_batch_size),
        "--timing-mode",
        args.timing_mode,
    ]
    if not args.l0_panel_ab:
        command.extend(
            [
                "--block-shape",
                *map(str, args.block_shape),
                "--panel-k",
                str(args.panel_k),
                "--programs",
                str(args.programs),
            ]
        )
    if args.check_only:
        command.append("--check-only")
    if args.structure_cases:
        option = "--profile-targets" if args.profile_metric else "--structure-cases"
        case = structure_case or args.structure_cases[0]
        command.extend([option, case])
        if args.dump_sync_ir and case in R_SYNC_CASES:
            command.append("--dump-sync-ir")
    elif args.l0_panel_ab:
        command.append("--l0-panel-ab")
        if args.l0_quad:
            command.append("--l0-quad")
        if args.w_lookahead:
            command.append("--w-lookahead")
        if args.macro_bind_off:
            command.append("--macro-bind-off")
    elif args.layout_abcd:
        command.append("--layout-abcd")
    if args.macro_tile:
        command.extend(["--macro-tile", *map(str, args.macro_tile)])
    if args.tile_major_weight and not args.l0_panel_ab:
        command.append("--tile-major-weight")
    if args.profile_metric:
        command.extend(["--profile-metric", args.profile_metric, "--profile-replays", str(args.profile_replays)])
        if args.profile_cases:
            command.extend(["--profile-cases", *dict.fromkeys(args.profile_cases)])
    return command


def measure(functions, args, timer):
    """Rotate order to avoid always timing the same implementation first."""
    samples = {name: [] for name in functions}
    items = list(functions.items())
    for repeat in range(args.repeats):
        rotated = items[repeat % len(items) :] + items[: repeat % len(items)]
        for name, function in rotated:
            duration = timer(
                function,
                args.warmup,
                args.iterations,
                timing_mode=args.current_mode,
                graph_batch_size=args.graph_batch_size,
            )
            if not math.isfinite(duration) or duration <= 0:
                raise ValueError(f"Invalid duration for {name}: {duration}")
            samples[name].append(duration)
    return {"median_ms": {name: median(values) for name, values in samples.items()}, "samples_ms": samples}


def source_hashes():
    names = (
        "benchmark_tqbmm_v2.py",
        "profile_tqbmm.py",
        "analyze_tqbmm_profile.py",
        "vllm_ascend/ops/triton/transpose_quant_batch_matmul_v2.py",
        "vllm_ascend/ops/triton/transpose_quant_batch_matmul.py",
        "tools/dsv4_a3_wo/benchmark_tqbmm.py",
    )
    return {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in names}


def layout_cases(q, weight, sx, sw, dtype, config, reference, native, prepare, *, native_only=False):
    """Pack once. B's 2-D weight is a view of D's 3-D allocation, not another copy."""
    if weight.shape[0] != 1 or weight.is_contiguous() or weight.stride(1) != 1:
        raise ValueError("ABCD requires G=1 and the original noncontiguous transposed [G,K,N] weight")
    packed = weight.contiguous()
    q2, w2, sx1, sw1 = q[:, 0], packed[0], sx[:, 0], sw[0]
    if not all(tensor.is_contiguous() for tensor in (q2, w2, sx1, sw1)):
        raise ValueError("Native B requires contiguous input/scale views; no hidden packing")
    cases = {
        "composition": lambda: reference(q, weight, sx, sw, dtype),
        "native_prepacked": lambda: native(q2, w2, sw1, pertoken_scale=sx1, output_dtype=dtype).unsqueeze(1),
    }
    if not native_only:
        cases["v2"] = prepare(q, weight, sx, sw, config=config, output_dtype=dtype)
        cases["v2_prepacked"] = prepare(q, packed, sx, sw, config=config, output_dtype=dtype)
    return cases, packed


def check_layout_graphs(torch, functions, q, *, original_cpu=None, golden_cpu=None):
    """Replay on the NPU, but keep validation buffers and reductions off the device."""
    if golden_cpu is None:
        golden_cpu = functions["composition"]().cpu()
    if not golden_cpu.any().item():
        raise ValueError("Changed-input gate needs a nonzero reference")
    zero_cpu = torch.zeros_like(golden_cpu)
    if original_cpu is None:
        original_cpu = q.cpu()
    for name, function in functions.items():
        function()
        torch.npu.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            captured = function()
        try:
            q.zero_()
            graph.replay()
            torch.npu.synchronize()
            torch.testing.assert_close(captured.cpu(), zero_cpu, atol=0, rtol=0)
        finally:
            q.copy_(original_cpu)
        graph.replay()
        torch.npu.synchronize()
        torch.testing.assert_close(captured.cpu(), golden_cpu, atol=0, rtol=0)
        del captured, graph
        print(f"Changed-input graph check passed: {name}", flush=True)


def tile_cost(t, g, k, n, bm, bn, bk):
    """Source-level INT8 operand bytes (valid lanes); not HBM transactions or allocated UB."""
    mt, nt, kt = (t + bm - 1) // bm, (n + bn - 1) // bn, (k + bk - 1) // bk
    x = g * t * k * nt
    w = g * k * n * mt
    return {
        "x_bytes": x,
        "w_bytes": w,
        "input_bytes": x + w,
        "tiles": g * mt * nt,
        "logical_dots": g * mt * nt * kt,
        "acc_bytes_per_tile": bm * bn * 4,
        "int8_operand_bytes_per_k_step": (bm + bn) * bk,
    }


def supply_cost(t, g, k, n, tile, schedule):
    """Source panel requests, excluding padding effects on physical transactions."""
    bm, bn, bk = tile
    ak = schedule["AK"]
    wn, wk = schedule.get("WN", bn), schedule.get("WK", bk)
    dots_per_step = bn // wn
    cost = tile_cost(t, g, k, n, bm, bn, bk)
    cost.update(
        x_loads_per_tile=k // ak,
        w_loads_per_tile=(k // wk) * dots_per_step,
        x_panel_bytes=bm * ak,
        w_panel_bytes=wn * wk,
        dots_per_x_panel=(ak // bk) * dots_per_step,
        logical_dots=cost["logical_dots"] * dots_per_step,
        source_dot_shape=(bm, wn, bk),
    )
    return cost


def worker(args):
    # Worker isolation: no torch/vLLM imports in the orchestration process.
    import torch
    import torch_npu

    from tools.dsv4_a3_wo.benchmark_tqbmm import (
        dynamic_qbmm_reference,
        elapsed_ms,
        load_wo_a,
        qbmm_reference,
    )
    from tools.dsv4_a3_wo.qbmm_probe import error_metrics
    from vllm_ascend.ops.triton.transpose_quant_batch_matmul import PreparedDynamicWoA, PreparedTQBMM
    from vllm_ascend.ops.triton.transpose_quant_batch_matmul_v2 import (
        ASYM_A_K,
        ASYM_B_K,
        ASYM_PROBES,
        ASYM_TILE,
        L0_PAIR_CONTROL_TILE,
        L0_PAIR_PANEL_K,
        L0_QUAD_PANEL_K,
        PreparedDynamicWoAV2,
        PreparedMacroTQBMMV2,
        PreparedTQBMMV2,
        V2Config,
        wide_dot_tile,
        wide_schedule,
    )
    from vllm_ascend.utils import AscendDeviceType, get_ascend_device_type

    if not torch.npu.is_available() or get_ascend_device_type() != AscendDeviceType.A3:
        raise RuntimeError("V2 experiment requires an A3 NPU with Triton-Ascend")
    hooks = [
        value
        for value in os.environ.get("LD_PRELOAD", "").replace(":", " ").split()
        if any(key in value.lower() for key in ("msmemscope", "leaks_ascend", "ascend_kernel_hook"))
    ]
    modules = [name for name in sys.modules if "msmemscope" in name.lower()]
    if hooks or modules:
        raise RuntimeError(f"Disable memory instrumentation first: {hooks}, {modules}")
    torch.npu.set_device(args.device)
    allow_internal_format = configure_internal_format(torch_npu)
    torch.manual_seed(args.seeds[0])
    config = V2Config(tuple(args.block_shape), args.panel_k, True, args.programs, args.num_stages)
    control = replace(config, prefetch=False)
    with torch.inference_mode():
        weight, sw = load_wo_a(args)
        groups, inner, columns = weight.shape
        tokens = args.tokens[0]
        activation = torch.randn(tokens, groups, inner, device=args.device, dtype=torch.bfloat16)
        output_dtype = activation.dtype
        q, sx = torch_npu.npu_dynamic_quant(activation.view(tokens * groups, inner), dst_type=torch.int8)
        q, sx = q.view(tokens, groups, inner), sx.view(tokens, groups)
        layout_metadata = {}
        if args.layout_abcd:
            # Layout cases only consume the quantized activation from here on.
            del activation
            prequantized, packed = layout_cases(
                q,
                weight,
                sx,
                sw,
                output_dtype,
                config,
                qbmm_reference,
                torch_npu.npu_quant_matmul,
                PreparedTQBMMV2,
                native_only=args.l0_panel_ab,
            )
            dynamic = {}
            layout_metadata = {
                "packed_weight_stride": list(packed.stride()),
                "packed_weight_format": torch_npu.get_npu_format(packed),
                "scope": "G=1 prequantized only; B/D share packed ND weight; A retains copies and stack",
            }
            if args.l0_panel_ab:
                g_plan = PreparedMacroTQBMMV2(
                    q,
                    packed,
                    sx,
                    sw,
                    block_shape=L0_PAIR_CONTROL_TILE,
                    num_stages=2,
                    output_dtype=output_dtype,
                    tile_major_weight=True,
                )
                if args.structure_cases:
                    probe = args.structure_cases[0]
                    variant = probe.split("-")[0]
                    if not args.profile_metric or probe == "I":
                        prequantized[L0_QUAD_CASE] = g_plan.bind_l0_quad()
                    if probe in PROFILE_CONTROLS:
                        target = "native_prepacked" if probe == "B" else L0_QUAD_CASE
                    elif probe == "P0":
                        target = "native_raw_int32"
                        q2, w2 = q[:, 0], packed[0]
                        unit_scale = torch.ones(columns, dtype=torch.float32, device=q.device)

                        def candidate():
                            return torch_npu.npu_quant_matmul(q2, w2, unit_scale, output_dtype=torch.int32).unsqueeze(1)
                    else:
                        target = "v2_probe_" + probe
                        candidate = g_plan.bind_structure_probe(variant)
                        if probe not in RAW_CASES:
                            prequantized[target] = candidate
                    layout_metadata.update(
                        scope="isolated profile; prepack excluded" if args.profile_metric else "A/B/I + isolated probe",
                        probe=probe, target=target, probe_dtype="int32" if probe in RAW_CASES else "bfloat16",
                        macro_control_shape=L0_PAIR_CONTROL_TILE, dot_k=L0_QUAD_PANEL_K, num_stages=2,
                    )
                    wide = wide_dot_tile(variant)
                    if variant in ASYM_PROBES or wide:
                        tile = wide or ASYM_TILE
                        prediction = tile_cost(tokens, groups, inner, columns, *tile)
                        layout_metadata.update(
                            probe_tile=tile, dot_k=tile[2],
                            a_panel_k=tile[2] if wide else ASYM_A_K, b_panel_k=tile[2] if wide else ASYM_B_K,
                            weight_panel="NK" if "K" in probe else "KN",
                            predicted_probe=prediction,
                        )
                        tiles_per_group = prediction["tiles"] // groups
                        schedule = wide_schedule(variant, tiles_per_group)
                        if schedule:
                            if "AK" in schedule:
                                layout_metadata.update(
                                    a_panel_k=schedule["AK"],
                                    b_panel_k=schedule.get("WK", tile[2]),
                                    b_panel_n=schedule.get("WN", tile[1]),
                                    predicted_probe=supply_cost(tokens, groups, inner, columns, tile, schedule),
                                )
                            programs = schedule["PROGRAMS"]
                            pairs = tiles_per_group // (2 * programs) if schedule.get("PAIR") else 0
                            layout_metadata.update(
                                persistent_schedule=schedule,
                                logical_grid=[programs, groups],
                                full_waves=tiles_per_group // programs,
                                tail_tiles=tiles_per_group % programs,
                                pairs_per_program=pairs,
                                unpaired_tiles_per_group=tiles_per_group - 2 * programs * pairs,
                            )
                else:
                    prequantized[TILE_MAJOR_CASE] = g_plan
                    prequantized[L0_PAIR_CASE] = g_plan.bind_l0_pair()
                    layout_metadata.update(
                        scope="A/B/G/H prequantized; G/H share input, tile-major snapshot, scales, output and grid",
                        macro_control_shape=L0_PAIR_CONTROL_TILE,
                        h_dot_k=L0_PAIR_PANEL_K,
                        num_stages=2,
                        predicted_g=tile_cost(tokens, groups, inner, columns, *L0_PAIR_CONTROL_TILE),
                        predicted_h=tile_cost(
                            tokens, groups, inner, columns, *L0_PAIR_CONTROL_TILE[:2], L0_PAIR_PANEL_K
                        ),
                    )
                if args.l0_quad:
                    prequantized[L0_QUAD_CASE] = g_plan.bind_l0_quad()
                    layout_metadata.update(
                        scope="A/B/G/H/I prequantized; G/H/I share input, tile-major snapshot, scales, output and grid",
                        i_dot_k=L0_QUAD_PANEL_K,
                        predicted_i=tile_cost(
                            tokens, groups, inner, columns, *L0_PAIR_CONTROL_TILE[:2], L0_QUAD_PANEL_K
                        ),
                    )
                if args.w_lookahead:
                    prequantized[W_LOOKAHEAD_CASE] = g_plan.bind_w_lookahead()
                    layout_metadata.update(scope="A/B/G/H/I/J prequantized; J shares I's buffers, grid and dot size")
            elif args.macro_tile:
                macro_shape = (*args.macro_tile, config.block_shape[2])
                for name, operand in zip(MACRO_CASES, (weight, packed)):
                    prequantized[name] = PreparedMacroTQBMMV2(
                        q,
                        operand,
                        sx,
                        sw,
                        block_shape=macro_shape,
                        num_stages=config.num_stages,
                        output_dtype=output_dtype,
                    )
                if args.tile_major_weight:
                    prequantized[TILE_MAJOR_CASE] = PreparedMacroTQBMMV2(
                        q,
                        packed,
                        sx,
                        sw,
                        block_shape=macro_shape,
                        num_stages=config.num_stages,
                        output_dtype=output_dtype,
                        tile_major_weight=True,
                    )
                    bn = macro_shape[1]
                    layout_metadata["tile_major_weight"] = {
                        "physical_shape_G_Npanels_K_BN": [groups, (columns + bn - 1) // bn, inner, bn],
                        "w_row_stride_elements": bn,
                        "packing_in_timing_or_capture": False,
                    }
                layout_metadata.update(
                    macro_shape=macro_shape,
                    macro_schedule="one program per output rectangle",
                    predicted_v2=tile_cost(tokens, groups, inner, columns, *config.block_shape),
                    predicted_macro=tile_cost(tokens, groups, inner, columns, *macro_shape),
                )
        else:
            prequantized = {
                "composition": lambda: qbmm_reference(q, weight, sx, sw, activation.dtype),
                "v1": PreparedTQBMM(q, weight, sx, sw, output_dtype=activation.dtype, **v1_options()),
                "v2_no_prefetch": PreparedTQBMMV2(q, weight, sx, sw, config=control),
                "v2": PreparedTQBMMV2(q, weight, sx, sw, config=config),
            }
            dynamic_plans = {
                "v1": PreparedDynamicWoA(weight, sw, **v1_options()),
                "v2_no_prefetch": PreparedDynamicWoAV2(weight, sw, config=control),
                "v2": PreparedDynamicWoAV2(weight, sw, config=config),
            }
            dynamic = {"composition": lambda: dynamic_qbmm_reference(activation, weight, sw)}
            dynamic.update({name: lambda plan=plan: plan(activation) for name, plan in dynamic_plans.items()})
        domains = {"prequantized": prequantized}
        if dynamic:
            domains["including_quant"] = dynamic
        correctness = {}
        for domain, functions in domains.items():
            expected = functions["composition"]()
            for name, function in functions.items():
                print(f"Strict check begin: {domain}/{name}", flush=True)
                if args.structure_cases and name == target and probe != "B":
                    # I and the probe write the same output. A missed store must
                    # not inherit a correct result from I during the first check.
                    g_plan.output.fill_(float("nan"))
                actual = function()
                torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=False)
                correctness[f"{domain}/{name}"] = error_metrics(actual, expected)
                print(f"Strict check passed: {domain}/{name}", flush=True)
                del actual
            del expected
        # Independent selected INT64 CPU dots: not just agreement with CANN.
        q_cpu, w_cpu, sx_cpu, sw_cpu = q.cpu(), weight.cpu(), sx.cpu(), sw.cpu()
        sample_rows = sorted({0, tokens // 2, tokens - 1})
        sample_cols = sorted({0, columns // 2, columns - 1})
        for name, function in prequantized.items():
            actual_cpu = function().cpu()
            for group in range(groups):
                for row in sample_rows:
                    for col in sample_cols:
                        integer = (q_cpu[row, group].long() * w_cpu[group, :, col].long()).sum()
                        golden = ((integer.float() * sw_cpu[group, col]) * sx_cpu[row, group]).to(output_dtype)
                        torch.testing.assert_close(actual_cpu[row, group, col], golden, rtol=0, atol=0)
        # Dynamic bindings must read changed data, not cached activation ptrs.
        if args.layout_abcd:
            check_layout_graphs(torch, prequantized, q, original_cpu=q_cpu)
        if args.structure_cases and probe in RAW_CASES:
            # Independent of P0 support. Integer products and sums for K=4096
            # are exact in CPU FP64. Do not apply BF16 scales or relax tolerances.
            print(f"Strict check begin: raw_int32/{target}", flush=True)
            raw_cpu = (q_cpu[:, 0].double() @ w_cpu[0].double()).to(torch.int32).unsqueeze(1)
            raw_functions = {target: candidate}
            torch.testing.assert_close(candidate().cpu(), raw_cpu, atol=0, rtol=0)
            check_layout_graphs(torch, raw_functions, q, original_cpu=q_cpu, golden_cpu=raw_cpu)
            correctness[f"raw_int32/{target}"] = {"max_abs": 0}
            print(f"Strict check passed: raw_int32/{target}", flush=True)
        for name, function in dynamic.items():
            function()
            torch.npu.synchronize()
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph):
                captured = function()
            activation.mul_(0.5)
            try:
                graph.replay()
                torch.npu.synchronize()
                expected = dynamic_qbmm_reference(activation, weight, sw)
                torch.testing.assert_close(captured, expected, rtol=0, atol=0, equal_nan=False)
            finally:
                activation.mul_(2)
                torch.npu.synchronize()
            del captured, graph
            print(f"Changed-input graph check passed: {name}", flush=True)
        timings = {}
        profiles = {}
        if args.profile_metric:
            from profile_tqbmm import capture_layout_graph

            expected = prequantized["composition"]()
            selected = args.profile_cases or prequantized
            if args.structure_cases:
                selected = (target,)
            profile_root = args.output / probe if args.structure_cases else args.output
            for name in dict.fromkeys(selected):
                case_dir = profile_root / f"T{tokens}-seed{args.seeds[0]}" / name
                raw_case = args.structure_cases and probe in RAW_CASES and name == target
                profiles[name] = capture_layout_graph(
                    torch, torch_npu.profiler, candidate if raw_case else prequantized[name],
                    raw_cpu.to(q.device) if raw_case else expected, name, case_dir, args
                )
        elif not args.check_only:
            modes = ("eager", "graph") if args.timing_mode == "both" else (args.timing_mode,)
            for mode in modes:
                args.current_mode = mode
                if args.structure_cases and probe in RAW_CASES:
                    measured = measure({**prequantized, target: candidate}, args, elapsed_ms)
                    raw = {key: {target: values.pop(target)} for key, values in measured.items()}
                    timings[mode] = {"prequantized": measured, "raw_int32": raw}
                else:
                    timings[mode] = {
                        domain: measure(functions, args, elapsed_ms) for domain, functions in domains.items()
                    }
        return {
            "v2_experiment": "passed",
            "T": tokens,
            "seed": args.seeds[0],
            "shape_T_G_K_N": [tokens, groups, inner, columns],
            "weight_stride": list(weight.stride()),
            **({"layout_abcd": layout_metadata} if args.layout_abcd else {"v1": v1_options()}),
            **({"profiles": profiles} if args.profile_metric else {}),
            **(
                {}
                if args.l0_panel_ab
                else {
                    "v2": asdict(config),
                    "v2_prefetch_scheme": (
                        "paired full panels"
                        if tokens % config.block_shape[0]
                        == columns % config.block_shape[1]
                        == inner % config.panel_k
                        == 0
                        else "paired direct dot-width loads"
                    ),
                    "persistent_cores": prequantized["v2"]._cores,
                    "logical_accumulator_bytes": config.block_shape[0] * config.block_shape[1] * 4,
                }
            ),
            "memory_placement": "compiler-managed; panels/prefetch do not guarantee physical L1/overlap",
            "torch": torch.__version__,
            "torch_npu": torch_npu.__version__,
            "allow_internal_format": allow_internal_format,
            "storage_formats": {"weight": torch_npu.get_npu_format(weight), "q": torch_npu.get_npu_format(q)},
            "correctness": correctness,
            "cpu_sample_check": "passed",
            "changed_input_graph": "passed",
            "timings": timings,
            "source_sha256": source_hashes(),
        }


def timing_rows(report):
    for mode, domains in report.get("timings", {}).items():
        for domain, measurements in domains.items():
            durations = measurements["median_ms"]
            for name, duration in durations.items():
                if domain == "raw_int32":
                    yield {
                        "T": report["T"], "seed": report["seed"], "mode": mode, "domain": domain,
                        "implementation": name, "median_ms": duration, "speedup_vs_composition": None,
                        "time_over_native_prepacked": None,
                    }
                    continue
                yield {
                    "T": report["T"],
                    "seed": report["seed"],
                    "mode": mode,
                    "domain": domain,
                    "implementation": name,
                    "median_ms": duration,
                    "speedup_vs_composition": durations["composition"] / duration,
                    **(
                        {"time_over_native_prepacked": duration / durations["native_prepacked"]}
                        if "native_prepacked" in durations
                        else {"speedup_vs_v1": durations["v1"] / duration}
                    ),
                }


def structure_profile_rows(report):
    """One row per capture. Never attribute layout tasks or partial counter samples to matmul."""
    layout = report.get("layout_abcd", {})
    if "probe" not in layout or not report.get("profiles"):
        return
    labels = {"native_prepacked": "B", L0_QUAD_CASE: "I", layout["target"]: layout["probe"]}
    for name, focus in report["profiles"].items():
        calls = focus["logical_calls"]
        families = ("triton_tqbmm",) if name.startswith("v2") else ("native_quant_matmul_candidate", "other_matmul")
        ops = [op for op in focus["operators"] if op["family"] in families]
        valid = (
            not focus["invalid_rows"]
            and focus["matched_matmul_tasks"] == calls
            and len(ops) == 1
            and ops[0]["calls"] == calls
        )
        counters = ops[0].get("counter_call_means", {}) if valid else {}
        fields = focus["requested_fields_on_matmul"]
        values = {key: counters[key]["mean"] for key in fields if counters.get(key, {}).get("covered_calls") == calls}
        status = focus["counter_status"]
        if not valid:
            status = "check_tasks"
        elif len(values) != len(fields):
            status = "partial_coverage"
        yield {
            "T": report["T"], "seed": report["seed"], "metric": focus["requested_metric"],
            "probe": layout["probe"], "case": labels[name],
            "dtype": layout["probe_dtype"] if name == layout["target"] else "bfloat16",
            "logical_calls": calls, "matched": focus["matched_matmul_tasks"], "tasks": focus["observed_tasks"],
            "status": status, "matmul_us": ops[0]["mean_us"] if valid else None,
            **{key: values.get(key) for key in fields},
        }


def layout_comparisons(report):
    if "layout_abcd" not in report:
        return
    for mode, domains in report["timings"].items():
        ms = domains["prequantized"]["median_ms"]
        if "probe" in report["layout_abcd"]:
            probe = report["layout_abcd"]["probe"]
            raw = probe in RAW_CASES
            target = report["layout_abcd"]["target"]
            duration = domains["raw_int32" if raw else "prequantized"]["median_ms"][target]
            a, b, i = ms["composition"], ms["native_prepacked"], ms[L0_QUAD_CASE]
            comparison = {}
            if "r_baseline_ms" in report:
                r = report["r_baseline_ms"].get(mode)
                comparison = {
                    "R_ms": r, "R_over_probe": r / duration if r is not None else None,
                    "probe_minus_R_us": (duration - r) * 1000 if r is not None else None,
                }
            yield {
                "T": report["T"], "seed": report["seed"], "mode": mode, "probe": probe,
                "dtype": report["layout_abcd"]["probe_dtype"], "A_ms": a, "B_ms": b, "I_ms": i,
                "probe_ms": duration, "I_over_probe": None if raw else i / duration,
                "A_over_probe": None if raw else a / duration,
                "probe_over_B": None if raw else duration / b,
                "probe_minus_B_us": None if raw else (duration - b) * 1000,
                **comparison,
            }
            continue
        if L0_PAIR_CASE in ms:
            a, b, g, h = (ms[name] for name in L0_AB_CASES)
            row = {
                "T": report["T"],
                "seed": report["seed"],
                "mode": mode,
                "A_ms": a,
                "B_ms": b,
                "G_ms": g,
                "H_ms": h,
                "G_over_H": g / h,
                "A_over_H": a / h,
                "H_over_B": h / b,
            }
            if L0_QUAD_CASE in ms:
                i = ms[L0_QUAD_CASE]
                row.update(I_ms=i, H_over_I=h / i, A_over_I=a / i, I_over_B=i / b)
                if W_LOOKAHEAD_CASE in ms:
                    j = ms[W_LOOKAHEAD_CASE]
                    row.update(J_ms=j, I_over_J=i / j, A_over_J=a / j, J_over_B=j / b)
            yield row
            continue
        a, b, c, d = (ms[name] for name in LAYOUT_CASES)
        yield {
            "T": report["T"],
            "seed": report["seed"],
            "mode": mode,
            "A_ms": a,
            "B_ms": b,
            "C_ms": c,
            "D_ms": d,
            "A_over_B": a / b,
            "C_over_D": c / d,
            "D_over_B": d / b,
            "A_over_C": a / c,
            "A_minus_B_ms": a - b,
            "D_minus_B_ms": d - b,
            **(
                {
                    "E_macro_ms": ms["v2_macro"],
                    "F_macro_packed_ms": ms["v2_macro_prepacked"],
                    "A_over_E": a / ms["v2_macro"],
                    "C_over_E": c / ms["v2_macro"],
                    "D_over_F": d / ms["v2_macro_prepacked"],
                    "F_over_B": ms["v2_macro_prepacked"] / b,
                }
                if "v2_macro" in ms
                else {}
            ),
            **(
                {
                    "G_tile_major_ms": ms[TILE_MAJOR_CASE],
                    "F_over_G": ms["v2_macro_prepacked"] / ms[TILE_MAJOR_CASE],
                    "A_over_G": a / ms[TILE_MAJOR_CASE],
                }
                if TILE_MAJOR_CASE in ms
                else {}
            ),
        }


def r_sync_command(cmd, probe, source, dump_ir):
    """Override the two solvers independently; Triton's sync_solver couples them."""
    if "_transpose_quant_batch_matmul_v2_kernel_macro_probe_persistent" not in source:
        raise RuntimeError(f"{probe}: expected R persistent kernel")
    cmd = list(cmd)
    for option, value in zip(R_SYNC_FLAGS, R_SYNC_CASES[probe]):
        matches = [arg for arg in cmd if str(arg).partition("=")[0] == option]
        if len(matches) > 1 or (matches and str(matches[0]).partition("=")[2].lower() not in ("true", "false")):
            raise RuntimeError(f"{probe}: ambiguous {option}: {matches}")
        if value is not None:
            if matches:
                cmd.remove(matches[0])
            cmd.insert(1, f"{option}={value}")
    if dump_ir:
        # BiShengIR only whitelists selected passes for printing. Print the
        # intra-core pass, not the earlier cross-core pass before kernel split.
        inject = any(str(arg).lower() == R_SYNC_FLAGS[0] + "=false" for arg in cmd)
        sync_pass = "hivm-inject-sync" if inject else "hivm-graph-sync-solver"
        prefix = "--bishengir-print-ir-after="
        cmd = [arg for arg in cmd if not str(arg).startswith(prefix)]
        cmd.insert(1, prefix + sync_pass)
    return cmd


def sync_event_pairs(text):
    """Resolve MmadL1's two M -> MTE1 event operands within each function."""
    constants = {}
    pairs = []
    for line in text.splitlines():
        if "func.func " in line or "IR Dump After" in line:
            constants.clear()
        if "arith.constant" in line:
            match = re.search(r"(%[\w$.-]+)\s*=\s*arith\.constant\s+(-?\d+)\s*:\s*i64\b", line)
            if match:
                constants[match[1]] = match[2]
        if "mmadL1" not in line:
            continue
        match = re.search(r"\bmmadL1\s+sync_related_args\(([^)]*)\)", line)
        if match:
            args = [arg.strip() for arg in match[1].split(",")]
            if len(args) == 7:
                # Leave dynamic or unknown SSA values visible, never infer an ID from the name.
                pairs.append("/".join(constants.get(arg, arg) for arg in args[-2:]))
    return pairs


def record_sync_ir(args, probe, cmd, result, index):
    """Persist the actual JIT dump before launch, even if the kernel later fails."""
    directory = args.output / "sync_ir" / probe / f"T{args.tokens[0]}-seed{args.seeds[0]}"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"compile-{index:02}.txt"
    streams = (result.stderr, result.stdout)
    text = "\n".join(s.decode("utf-8", errors="replace") if isinstance(s, bytes) else s or "" for s in streams)
    path.write_text(text, encoding="utf-8")
    pairs = sync_event_pairs(text)
    passes = re.findall(r"IR Dump After [^\n]*?\((hivm-(?:graph-sync-solver|inject-sync))\)", text)
    info = {
        "T": args.tokens[0], "seed": args.seeds[0], "probe": probe,
        "intra_gss": next((s.split("=")[1] for s in cmd if str(s).startswith(R_SYNC_FLAGS[0] + "=")), "default"),
        "cross_gss": next((s.split("=")[1] for s in cmd if str(s).startswith(R_SYNC_FLAGS[1] + "=")), "default"),
        "observed_pass": ";".join(dict.fromkeys(passes)) or "not_observed",
        "mmad_sites": len(pairs), "event_pairs": ";".join(dict.fromkeys(pairs)) or "not_observed",
        "dump": str(path.relative_to(args.output)),
    }
    write_json(path.with_suffix(".json"), {**info, "command": list(map(str, cmd)), "returncode": result.returncode})
    print("[sync IR]", json.dumps(info), flush=True)
    return info


def bindoff_worker(args):
    """Keep I bind-off. Supply and synchronization experiments affect only the selected probe."""
    original = subprocess.run
    calls = []
    sync_ir = []
    seen = set()
    probe = args.structure_cases[0] if args.structure_cases else None

    def run(*pos, **kw):
        capture = False
        cmd = pos[0] if pos else kw.get("args")
        if isinstance(cmd, (list, tuple)) and cmd and Path(str(cmd[0])).name == "bishengir-compile":
            ir = [Path(s) for s in cmd if str(s).endswith(".mlir")]
            source = "\n".join(p.read_text(encoding="utf-8") for p in ir)
            if "_transpose_quant_batch_matmul_v2_kernel_macro" in source:
                is_probe = "_transpose_quant_batch_matmul_v2_kernel_macro_probe" in source
                enabled = is_probe and bool(probe and probe.endswith("-on"))
                kind = "probe" if is_probe else "control"
                seen.add(kind)
                prefix = "--enable-auto-bind-sub-block="
                if not any(str(s).startswith(prefix) for s in cmd) and not (is_probe and probe in RAW_CASES):
                    raise RuntimeError("Missing macro sub-block compiler flag")
                cmd = [prefix + str(enabled) if str(s).startswith(prefix) else s for s in cmd]
                if is_probe and probe in R_SYNC_CASES and (args.dump_sync_ir or probe != "WKN512R-on"):
                    capture = args.dump_sync_ir
                    cmd = r_sync_command(cmd, probe, source, capture)
                    flags = [str(s) for s in cmd if str(s).startswith(R_SYNC_FLAGS)]
                    print(f"[macro JIT] {probe}: {flags or 'default solvers'}", flush=True)
                if is_probe and probe in R_LOOKAHEAD_CASES:
                    if "_transpose_quant_batch_matmul_v2_kernel_macro_probe_r_supply" not in source:
                        raise RuntimeError("Expected R lookahead supply kernel")
                    mb_prefix = "--enable-auto-multi-buffer="
                    indices = [i for i, value in enumerate(cmd) if str(value).startswith(mb_prefix)]
                    if len(indices) != 1:
                        raise RuntimeError("Expected exactly one auto-multi-buffer compiler flag")
                    cmd[indices[0]] = mb_prefix + str("-MBoff-" not in probe)
                    print(f"[macro JIT] {probe}: {cmd[indices[0]]}", flush=True)
                calls.append([str(s) for s in cmd])
                flag = next((s for s in cmd if str(s).startswith(prefix)), "no sub-block flag")
                print(f"[macro JIT] {kind}: {flag}", flush=True)
                if pos:
                    pos = (cmd, *pos[1:])
                else:
                    kw["args"] = cmd
        if not capture:
            return original(*pos, **kw)
        try:
            result = original(*pos, **kw)
        except subprocess.CalledProcessError as exc:
            record_sync_ir(args, probe, cmd, exc, len(sync_ir))
            raise
        sync_ir.append(record_sync_ir(args, probe, cmd, result, len(sync_ir)))
        return result

    # A default-cache hit would bypass the hook and invalidate this comparison.
    with (
        tempfile.TemporaryDirectory(prefix="macro-jit-", dir=args.output) as cache,
        patch.dict(os.environ, {"TRITON_CACHE_DIR": cache}),
        patch.object(subprocess, "run", run),
    ):
        report = worker(args)
    if (not args.profile_metric or not probe or probe == "I") and "control" not in seen:
        raise RuntimeError("No bind-off macro compile observed")
    if probe and probe not in (*PROFILE_CONTROLS, "P0") and "probe" not in seen:
        raise RuntimeError("No structure probe compilation observed")
    report["structure_compiles" if probe else "macro_bindoff_compiles"] = calls
    if sync_ir:
        report["sync_ir"] = sync_ir
    return report


def write_summary(path, reports, extract):
    rows = [row for report in reports for row in extract(report)]
    if not rows:
        return
    # Core types can expose different counters. Publish a complete snapshot
    # after each capture, even if a later worker hangs or the run is stopped.
    temporary = path.with_suffix(".csv.tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(dict.fromkeys(key for row in rows for key in row)))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def main(argv=None):
    args = parse_args(argv)
    if args.worker:
        if args.profile_metric:
            faulthandler.dump_traceback_later(PROFILE_STACK_SECONDS, repeat=True)
        try:
            report = bindoff_worker(args) if args.macro_bind_off else worker(args)
            print(json.dumps(report, indent=2, allow_nan=False))
        finally:
            if args.profile_metric:
                faulthandler.cancel_dump_traceback_later()
        return
    commands = [
        worker_command(args, tokens, seed, case)
        for case in args.structure_cases or [None] for tokens in args.tokens for seed in args.seeds
    ]
    if args.dry_run:
        print(json.dumps({"commands": commands, "source_sha256": source_hashes()}, indent=2))
        return
    if not args.quant_model.is_dir():
        raise SystemExit("--quant-model must be an existing quantized checkpoint directory")
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "logs").mkdir()
    payload = {"run_status": "running", "commands": commands, "source_sha256": source_hashes(), "reports": []}
    r_baselines = {}
    write_json(args.output / "results.json", payload)
    try:
        for index, command in enumerate(commands):
            print(f"[{index + 1}/{len(commands)}] {command}", flush=True)
            log = args.output / "logs" / f"case-{index:03}.log"
            try:
                report = run_worker(command, log, args.timeout, "v2_experiment")
            except WorkerFailure as exc:
                if not args.structure_cases:
                    raise
                option = "--profile-targets" if args.profile_metric else "--structure-cases"
                case = command[command.index(option) + 1]
                payload.setdefault("failures", []).append({
                    "index": index, "probe": case, "kind": exc.kind, "log": str(log),
                    "T": int(command[command.index("--tokens") + 1]),
                    "seed": int(command[command.index("--seeds") + 1]),
                })
                write_json(args.output / "results.json", payload)
                print(f"FAILED {case}: {exc.kind}; {log}", flush=True)
                if exc.kind in ("device_error", "timeout"):
                    raise
                continue
            if args.r_sync and report["timings"]:
                # The sweep runs R first. Never substitute a different seed if R failed.
                key = (report["T"], report["seed"])
                if report["layout_abcd"]["probe"] == "WKN512R-on":
                    r_baselines[key] = {row["mode"]: row["probe_ms"] for row in layout_comparisons(report)}
                report["r_baseline_ms"] = r_baselines.get(key, {})
            payload["reports"].append(report)
            if args.structure_cases:
                for row in layout_comparisons(report):
                    print("RESULT", json.dumps(row, allow_nan=False), flush=True)
            write_json(args.output / "results.json", payload)
            if report.get("sync_ir"):
                write_summary(args.output / "sync_ir.csv", payload["reports"], lambda item: item.get("sync_ir", []))
            if args.profile_metric and args.structure_cases:
                write_summary(args.output / "profile_summary.csv", payload["reports"], structure_profile_rows)
            elif (args.r_supply or args.r_lookahead or args.r_split or args.r_sync) and not args.check_only:
                # Keep the completed R controls even if a later compilation hangs.
                write_summary(args.output / "layout_comparison.csv", payload["reports"], layout_comparisons)
        if not args.profile_metric:
            write_summary(args.output / "timings.csv", payload["reports"], timing_rows)
            write_summary(args.output / "layout_comparison.csv", payload["reports"], layout_comparisons)
        payload["run_status"] = "partial_failure" if payload.get("failures") else "completed"
    except BaseException as error:
        payload.update(run_status="failed", error=str(error))
        raise
    finally:
        write_json(args.output / "results.json", payload)
        print(args.output / "results.json", flush=True)
    if payload.get("failures"):
        raise SystemExit("Some structure probes failed; successful results retained. See results.json.")


if __name__ == "__main__":
    main()
