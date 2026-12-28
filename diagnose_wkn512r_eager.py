# SPDX-License-Identifier: Apache-2.0
"""Compare single-group A3 wo_a Eager paths including dynamic quantization.

Fixed 8192-token, single-stream diagnostic only. The two output-reuse
closures are never installed in a model or shared across requests.
"""

import argparse
import csv
import json
from functools import partial
from pathlib import Path

from diagnose_tqbmm_eager import TIMING_FIELDS, case_order, check_format, measure, save_report, summarize

BASELINE = "A_contiguous"
CASES = ("A_composition", BASELINE, "A_no_stack", "R_WKN512R", "R_preallocated", "R_direct_launch")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quant-model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New result directory")
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1])
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument("--tp-size", type=int, default=8)
    parser.add_argument("--tp-rank", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--repeats", type=int, default=12, help="Use multiples of six for balanced case order")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if args.layer < 0 or not 0 <= args.tp_rank < args.tp_size:
        parser.error("Expected layer >= 0 and 0 <= tp-rank < tp-size")
    if args.warmup < 0 or min(args.iterations, args.repeats) < 1:
        parser.error("Expected warmup >= 0 and positive iterations/repeats")
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Use distinct seeds")
    return args


def bind_reuse_cases(v2, plan, x, output):
    """Mirror PreparedWKN512R; only immutable metadata and one serial output are reusable."""
    tokens, groups, inner = plan.INPUT_SHAPE
    if x.shape != plan.INPUT_SHAPE or x.dtype != v2.torch.bfloat16 or x.device != plan._packed.device:
        raise ValueError("Expected the fixed WKN512R BF16 input on the weight device")
    if (
        output.shape != (tokens, groups, plan.COLUMNS)
        or output.dtype != x.dtype
        or output.device != x.device
        or not output.is_contiguous()
    ):
        raise ValueError("Expected a contiguous BF16 output on the input device")
    check_format(v2.torch_npu.get_npu_format, output)
    kernel = v2._transpose_quant_batch_matmul_v2_kernel_macro_probe_persistent
    quantize = v2.PreparedDynamicWoAV2.quantize

    def preallocated():
        if x.shape != plan.INPUT_SHAPE or x.dtype != v2.torch.bfloat16 or x.device != plan._packed.device:
            raise ValueError("WKN512R input changed")
        q, sx = quantize(x)
        check_format(v2.torch_npu.get_npu_format, output)
        kernel[plan._grid](
            q,
            plan._packed,
            sx,
            plan._scale,
            output,
            tokens,
            groups,
            inner,
            plan.COLUMNS,
            groups * inner,
            inner,
            1,
            groups,
            1,
            *plan._scale.stride(),
            **plan._options,
        )
        return output

    launch = kernel[plan._grid]
    packed, scale, options = plan._packed, plan._scale, plan._options
    geometry = (tokens, groups, inner, plan.COLUMNS, groups * inner, inner, 1, groups, 1, *scale.stride())

    def direct():
        # Bind the JIT launcher, not a compiled binary. Check fresh q/sx on every call.
        q, sx = quantize(x)
        launch(q, packed, sx, scale, output, *geometry, **options)
        return output

    return preallocated, direct


def make_cases(v2, reference, x, weight, contiguous, scale):
    plan = v2.PreparedWKN512R(contiguous, scale)
    output = v2.torch.empty((*x.shape[:2], plan.COLUMNS), dtype=x.dtype, device=x.device)
    preallocated, direct = bind_reuse_cases(v2, plan, x, output)
    return {
        "A_composition": partial(reference, x, weight, scale),
        BASELINE: partial(reference, x, contiguous, scale),
        "A_no_stack": partial(reference, x, contiguous, scale, single_group_view=True),
        "R_WKN512R": partial(plan, x),
        "R_preallocated": preallocated,
        "R_direct_launch": direct,
    }, output


def validate(torch, functions, output):
    expected = functions["A_composition"]()
    for name in CASES[1:]:
        # A prior reuse case must not mask missing stores in the next one.
        output.fill_(float("nan"))
        try:
            torch.testing.assert_close(functions[name](), expected, rtol=0, atol=0, equal_nan=False)
        except AssertionError as exc:
            raise AssertionError(f"Strict check failed: {name}: {exc}") from exc


def time_cases(functions, npu, args, samples):
    for name in CASES:
        for _ in range(args.warmup):
            functions[name]()
    for repeat in range(args.repeats):
        for name in case_order(repeat, CASES):
            samples[name].append(measure(functions[name], npu, args.iterations))


def summary_rows(seed, medians):
    baseline = medians[BASELINE]["wall_us"]
    for name in CASES:
        metrics = medians[name]
        yield {
            "seed": seed,
            "implementation": name,
            **metrics,
            "wall_minus_contiguous_us": metrics["wall_us"] - baseline,
            "contiguous_over_case": baseline / metrics["wall_us"],
        }


def run_seed(v2, reference, args, seed, weight, contiguous, scale, report):
    torch = v2.torch
    torch.manual_seed(seed)
    x = torch.randn(v2.PreparedWKN512R.INPUT_SHAPE, device=args.device, dtype=torch.bfloat16)
    functions, output = make_cases(v2, reference, x, weight, contiguous, scale)
    validate(torch, functions, output)
    x.neg_()
    validate(torch, functions, output)
    x.neg_()
    torch.npu.synchronize()
    print(f"seed={seed}: strict and changed-input checks passed", flush=True)
    result = {
        "shape_T_G_K_N": [*x.shape, weight.shape[-1]],
        "samples": {name: [] for name in CASES},
    }
    report["results"].append(result)
    time_cases(functions, torch.npu, args, result["samples"])
    validate(torch, functions, output)
    result["strict_correctness"] = True
    result["median_us"] = summarize(result["samples"])
    return result["median_us"]


def run_device(args):
    # Keep --dry-run and the control tests independent of the A3 runtime.
    import torch
    import torch_npu

    from tools.dsv4_a3_wo.benchmark_tqbmm import dynamic_qbmm_reference, load_wo_a
    from vllm_ascend.ops.triton import transpose_quant_batch_matmul_v2 as v2
    from vllm_ascend.utils import AscendDeviceType, get_ascend_device_type

    if not torch.npu.is_available() or get_ascend_device_type() != AscendDeviceType.A3:
        raise RuntimeError("Requires an A3 NPU and Triton-Ascend")
    torch.npu.set_device(args.device)
    args.output.mkdir(parents=True, exist_ok=False)
    with torch.inference_mode(), (args.output / "summary.csv").open("x", newline="", encoding="utf-8") as stream:
        weight, scale = load_wo_a(args)
        contiguous = weight.contiguous()
        if torch_npu.get_npu_format(contiguous) not in (0, 2):
            contiguous = torch_npu.npu_format_cast(contiguous, 2).contiguous()
        check_format(torch_npu.get_npu_format, contiguous)
        layouts = {
            name: {"stride": tensor.stride(), "format": torch_npu.get_npu_format(tensor)}
            for name, tensor in (("original", weight), ("contiguous", contiguous))
        }
        print("Weight layouts:", layouts, flush=True)
        fields = ("seed", "implementation", *TIMING_FIELDS, "wall_minus_contiguous_us", "contiguous_over_case")
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for seed in args.seeds:
            directory = args.output / f"seed-{seed}"
            directory.mkdir()
            report = {
                "status": "running",
                "seed": seed,
                "settings": {**vars(args), "quant_model": str(args.quant_model.resolve()), "output": str(directory)},
                "layouts": layouts,
                "kernel_source": v2.__file__,
                "results": [],
            }
            try:
                medians = run_seed(v2, dynamic_qbmm_reference, args, seed, weight, contiguous, scale, report)
                writer.writerows(summary_rows(seed, medians))
                stream.flush()
                report["status"] = "completed"
                print(f"seed={seed}: completed", flush=True)
            except (Exception, KeyboardInterrupt) as exc:
                report.update(status="failed", error=repr(exc))
                raise
            finally:
                save_report(directory, report)


def main(argv=None):
    args = parse_args(argv)
    if args.dry_run:
        print(json.dumps({"cases": CASES, "settings": vars(args)}, default=str, indent=2))
        return
    if not (args.quant_model / "config.json").is_file():
        raise ValueError("Pass the directory of the exported INT8 checkpoint")
    run_device(args)
    print(args.output / "summary.csv", flush=True)


if __name__ == "__main__":
    main()
