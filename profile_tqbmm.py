# SPDX-License-Identifier: Apache-2.0
"""Collect A3 TQBMM/CANN Eager and Graph profiles, without changing defaults.

Run in the vLLM NPU environment. --help/--dry-run need only Python's stdlib.
Each case runs in a fresh, serial subprocess. Capture/compilation/activation
quantization are outside the collection interval. Profiler times do not replace
the unprofiled benchmark. Only readable analysis copies and logs are archived.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
import traceback
from datetime import datetime
from pathlib import Path

from analyze_tqbmm_profile import (
    COUNTER_FIELDS,
    PIPELINE_TIME_FIELDS,
    entry,
    family,
    make_report,
    read_source,
    serialize_bounded,
)
from tools.dsv4_a3_wo.runtime_options import internal_format_enabled

REPO_ROOT = Path(__file__).resolve().parent
PROFILE_CASES = ("triton_eager", "triton_graph", "qbmm_eager", "qbmm_graph")
ANALYSIS_PATTERNS = ("kernel_details.csv", "op_summary*.csv", "trace_view.json")
DEFAULT_GRAPH_BATCH_SIZE = 16
DEFAULT_REPLAYS = 4
GRAPH_WARMUP_REPLAYS = 3
READABLE_DIRECTORY_MODE = 0o755
READABLE_FILE_MODE = 0o644


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quant-model", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--tokens", type=int, default=512)
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument("--tp-size", type=int, default=8)
    parser.add_argument("--tp-rank", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--block-shape", type=int, nargs=3, default=[64, 64, 128], metavar=("M", "N", "K"))
    parser.add_argument("--num-stages", type=int, choices=(1, 2), default=2)
    parser.add_argument("--reuse-m", type=int, choices=(1, 2), default=1)
    parser.add_argument("--reuse-n", type=int, choices=(1, 2), default=1)
    parser.add_argument("--allow-internal-format", choices=("inherit", "on", "off"), default="inherit")
    parser.add_argument("--reject-instrumentation", action="store_true", help="Reject detected msMemScope hooks")
    parser.add_argument("--transpose-weight-tile", action="store_true")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--graph-batch-size", type=int, default=DEFAULT_GRAPH_BATCH_SIZE)
    parser.add_argument("--replays", type=int, default=DEFAULT_REPLAYS)
    parser.add_argument("--timeout", type=int, default=600, help="Per-case seconds, including analysis")
    parser.add_argument("--cases", nargs="+", choices=PROFILE_CASES, default=list(PROFILE_CASES))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--worker-case", choices=PROFILE_CASES, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if min(args.tokens, args.tp_size, args.graph_batch_size, args.replays, args.timeout) <= 0 or args.warmup < 0:
        parser.error("tokens/TP/batch/replays/timeout must be positive; warmup must be nonnegative")
    if args.layer < 0 or not 0 <= args.tp_rank < args.tp_size:
        parser.error("layer must be nonnegative and tp-rank must be in [0,tp-size)")
    if any(size < 16 or size & (size - 1) for size in args.block_shape) or args.block_shape[2] < 32:
        parser.error("block-shape must contain powers of two >=16, with K>=32")
    if args.worker_case and args.output is None:
        parser.error("worker requires an output directory")
    args.cases = list(dict.fromkeys(args.cases))
    return args


def case_plan(args):
    calls = args.graph_batch_size * args.replays
    return [
        {
            "case": name,
            "implementation": name.split("_")[0],
            "mode": name.split("_")[1],
            "operator_calls": calls,
            "graph_replays": args.replays if name.endswith("graph") else 0,
            "status": "pending",
        }
        for name in args.cases
    ]


def launch_options(args):
    return {
        "block_shape": args.block_shape,
        "num_stages": args.num_stages,
        "reuse_m": args.reuse_m,
        "reuse_n": args.reuse_n,
        "transpose_weight_tile": args.transpose_weight_tile,
    }


def worker_command(args, name, output):
    command = [
        sys.executable,
        "-u",
        str(Path(__file__).resolve()),
        "--worker-case",
        name,
        "--quant-model",
        str(args.quant_model.resolve()),
        "--output",
        str(output.resolve()),
        "--device",
        args.device,
        "--tokens",
        str(args.tokens),
        "--layer",
        str(args.layer),
        "--tp-size",
        str(args.tp_size),
        "--tp-rank",
        str(args.tp_rank),
        "--seed",
        str(args.seed),
        "--block-shape",
        *map(str, args.block_shape),
        "--num-stages",
        str(args.num_stages),
        "--reuse-m",
        str(args.reuse_m),
        "--reuse-n",
        str(args.reuse_n),
        "--allow-internal-format",
        args.allow_internal_format,
        "--warmup",
        str(args.warmup),
        "--graph-batch-size",
        str(args.graph_batch_size),
        "--replays",
        str(args.replays),
    ]
    if args.transpose_weight_tile:
        command.append("--transpose-weight-tile")
    if args.reject_instrumentation:
        command.append("--reject-instrumentation")
    return command


def run_profile_calls(function, graph, batch_size, replays):
    result = None
    if graph is None:
        for _ in range(batch_size * replays):
            result = function()
    else:
        for _ in range(replays):
            graph.replay()
    return result


def metric_field(metric, key):
    key = key.lower()
    if metric == "PipeUtilization":
        return key in (*PIPELINE_TIME_FIELDS, *COUNTER_FIELDS)
    if metric == "L2Cache":
        return ("l2" in key or "_cache_" in key) and any(word in key for word in ("hit", "miss", "allocate"))
    return any(word in key for word in ("_bw", "bandwidth", "_datas", "_bytes", "(kb)", "(mb)", "(gb/s)"))


def layout_profile_focus(case_dir, name, metric, calls):
    """Use one export only. Some CANN builds put PMUs in op_summary, not kernel_details."""
    best = None
    best_score = None
    for pattern in ("kernel_details.csv", "op_summary*.csv"):
        files = sorted(case_dir.rglob(pattern))
        if len(files) > 1:
            raise RuntimeError(f"Ambiguous {pattern} in single-case capture: {files}")
        if not files:
            continue
        source = files[0]
        agg, _ = read_source(source, extra_counter_filter=lambda key: metric_field(metric, key))
        target_families = (
            ("triton_tqbmm",) if name.startswith("v2") else ("native_quant_matmul_candidate", "other_matmul")
        )
        target = [(key, stats) for key, stats in agg.names.items() if family(key[0], key[1]) in target_families]
        covered = sorted({k for _, stats in target for k in stats.counters if metric_field(metric, k)})
        # Prefer actual target PMU coverage; do not combine overlapping exports.
        score = (bool(covered), len(covered), sum(s.count for _, s in target))
        if best_score is not None and score <= best_score:
            continue
        total = sum(stats.total_us for stats in agg.names.values())
        target_calls = sum(stats.count for _, stats in target)
        ranked = sorted(agg.names.items(), key=lambda pair: -pair[1].total_us)
        best = {
            "source": str(source),
            "case": name,
            "requested_metric": metric,
            "logical_calls": calls,
            "observed_tasks": sum(stats.count for stats in agg.names.values()),
            "invalid_rows": agg.invalid,
            "matched_matmul_tasks": target_calls,
            "requested_fields_on_matmul": covered,
            "counter_status": "observed" if covered else "not_observed",
            "sum_device_task_us_per_logical_call": total / calls,
            "operators": [entry(key, stats, total) for key, stats in ranked[:12]],
        }
        best_score = score
    if best is None:
        raise RuntimeError(f"No kernel_details.csv or op_summary*.csv: {case_dir}")
    best["warnings"] = []
    if best["invalid_rows"] or best["matched_matmul_tasks"] != calls:
        best["warnings"].append("Check raw task names/counts against logical calls before comparing task sums.")
    if not best["requested_fields_on_matmul"]:
        best["warnings"].append(f"No numeric {metric} counters on recognized matmul rows; do not interpret as zero.")
    return best


def capture_layout_graph(torch, profiler, function, expected, name, case_dir, args):
    """Profile a checked V2/native closure from the same ABCD worker, never its setup."""
    metric = getattr(profiler.AiCMetrics, args.profile_metric, None)
    if metric is None:
        raise RuntimeError(f"torch_npu does not expose AiCMetrics.{args.profile_metric}")
    case_dir.mkdir(parents=True, exist_ok=False)
    for _ in range(args.warmup):
        function()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        for _ in range(args.graph_batch_size):
            captured = function()
    for _ in range(GRAPH_WARMUP_REPLAYS):
        graph.replay()
    torch.npu.synchronize()
    torch.testing.assert_close(captured, expected, rtol=0, atol=0)
    torch.npu.synchronize()
    print(f"Profiling {name}: {args.profile_metric} -> {case_dir}", flush=True)
    # Treat all measured replays as one active step. Warmup is already complete.
    # Complete RECORD_AND_SAVE explicitly before tearing down the context.
    with profiler.profile(
        activities=[profiler.ProfilerActivity.CPU, profiler.ProfilerActivity.NPU],
        schedule=profiler.schedule(wait=0, warmup=0, active=1, repeat=1),
        record_shapes=True,
        with_stack=False,
        profile_memory=False,
        experimental_config=profiler._ExperimentalConfig(
            profiler_level=profiler.ProfilerLevel.Level1,
            aic_metrics=metric,
            data_simplification=False,
        ),
        on_trace_ready=profiler.tensorboard_trace_handler(str(case_dir), analyse_flag=True),
    ) as session:
        print(f"{name}: replay.begin", flush=True)
        run_profile_calls(function, graph, args.graph_batch_size, args.profile_replays)
        torch.npu.synchronize()
        print(f"{name}: replay.done; save.begin", flush=True)
        session.step()
        print(f"{name}: save.returned", flush=True)
    print(f"{name}: context.closed", flush=True)
    torch.testing.assert_close(captured, expected, rtol=0, atol=0)
    focus = layout_profile_focus(case_dir, name, args.profile_metric, args.graph_batch_size * args.profile_replays)
    focus.update(graph_batch_size=args.graph_batch_size, replays=args.profile_replays)
    write_manifest(case_dir / "focus.json", focus)
    print(f"{name}: counter_status={focus['counter_status']}, {case_dir / 'focus.json'}", flush=True)
    return focus


def capture_case(args):
    # Runtime-only imports isolate NPU initialization to the worker process;
    # parent orchestration, --help, and --dry-run must remain CPU-only.
    import torch
    import torch_npu

    from tools.dsv4_a3_wo.benchmark_tqbmm import load_wo_a, qbmm_reference
    from vllm_ascend.ops.triton.transpose_quant_batch_matmul import transpose_quant_batch_matmul
    from vllm_ascend.utils import AscendDeviceType, get_ascend_device_type

    if not torch.npu.is_available() or get_ascend_device_type() != AscendDeviceType.A3:
        raise RuntimeError("This profiling script requires an Ascend A3 NPU")
    instrumentation = {
        "memscope_modules": sorted(name for name in sys.modules if "msmemscope" in name.lower()),
        "preload_hooks": [
            entry
            for entry in os.environ.get("LD_PRELOAD", "").replace(":", " ").split()
            if any(marker in entry.lower() for marker in ("msmemscope", "leaks_ascend", "ascend_kernel_hook"))
        ],
    }
    if args.reject_instrumentation and any(instrumentation.values()):
        raise RuntimeError("msMemScope hooks detected; unload its API environment before collecting")
    torch.npu.set_device(args.device)
    if args.allow_internal_format != "inherit":
        torch.npu.config.allow_internal_format = args.allow_internal_format == "on"
    torch.manual_seed(args.seed)
    case_dir = args.output / "raw" / args.worker_case
    case_dir.mkdir(parents=True, exist_ok=False)
    with torch.inference_mode():
        weight, sw = load_wo_a(args)
        groups, inner, columns = weight.shape
        activations = torch.randn((args.tokens, groups, inner), dtype=torch.bfloat16, device=args.device)
        x, sx = torch_npu.npu_dynamic_quant(activations.reshape(-1, inner), dst_type=torch.int8)
        x = x.reshape(args.tokens, groups, inner)
        sx = sx.reshape(args.tokens, groups).float()

        def fused():
            return transpose_quant_batch_matmul(
                x,
                weight,
                sx,
                sw,
                output_dtype=torch.bfloat16,
                block_shape=tuple(args.block_shape),
                num_stages=args.num_stages,
                transpose_weight_tile=args.transpose_weight_tile,
                reuse_m=args.reuse_m,
                reuse_n=args.reuse_n,
            )

        def reference():
            return qbmm_reference(x, weight, sx, sw, torch.bfloat16)

        actual, expected = fused(), reference()
        torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=False)
        function = fused if args.worker_case.startswith("triton") else reference
        for _ in range(args.warmup):
            function()
        torch.npu.synchronize()
        graph = None
        if args.worker_case.endswith("graph"):
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph):
                for _ in range(args.graph_batch_size):
                    captured = function()
            for _ in range(GRAPH_WARMUP_REPLAYS):
                graph.replay()
            torch.npu.synchronize()
            torch.testing.assert_close(captured, expected, rtol=0, atol=0, equal_nan=False)
            torch.npu.synchronize()

        print(f"Capture: {args.worker_case}; calls={args.graph_batch_size * args.replays}", flush=True)
        with (
            torch_npu.profiler.profile(
                activities=[torch_npu.profiler.ProfilerActivity.CPU, torch_npu.profiler.ProfilerActivity.NPU],
                record_shapes=True,
                profile_memory=False,
                with_stack=False,
                experimental_config=torch_npu.profiler._ExperimentalConfig(
                    profiler_level=torch_npu.profiler.ProfilerLevel.Level1,
                    aic_metrics=torch_npu.profiler.AiCMetrics.PipeUtilization,
                    data_simplification=False,
                ),
                on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(
                    str(case_dir / "profiler"), analyse_flag=True
                ),
            ),
            torch.profiler.record_function(args.worker_case),
        ):
            last_output = run_profile_calls(function, graph, args.graph_batch_size, args.replays)
            torch.npu.synchronize()

        # Outside collection: verify the final profiled output as well as the
        # pre-capture gate. This is not a check of every captured invocation.
        torch.testing.assert_close(
            captured if graph is not None else last_output, expected, rtol=0, atol=0, equal_nan=False
        )
        metadata = {
            "case": args.worker_case,
            "strict_correctness": True,
            "shape_T_G_K_N": [args.tokens, groups, inner, columns],
            "weight_stride": list(weight.stride()),
            "launch_options": launch_options(args),
            "allow_internal_format": internal_format_enabled(torch_npu._C._npu_getOption("ALLOW_INTERNAL_FORMAT")),
            "storage_formats": {"weight": torch_npu.get_npu_format(weight), "x": torch_npu.get_npu_format(x)},
            "instrumentation": instrumentation,
            "torch": torch.__version__,
            "torch_npu": torch_npu.__version__,
            "operator_calls": args.graph_batch_size * args.replays,
            "input_scope": "prequantized; dynamic quantization and graph capture are outside profiling",
            "graph_output_checked": graph is not None,
            "last_profiled_output_checked": True,
        }
        write_manifest(case_dir / "capture.json", metadata)
    return 0


def write_manifest(path, payload):
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    temporary.chmod(READABLE_FILE_MODE)
    temporary.replace(path)


def export_case(case_dir, export_dir, name):
    """Copy only nonempty analysis files; never change raw-tree permissions."""
    artifacts = []
    for pattern in ANALYSIS_PATTERNS:
        sources = sorted(case_dir.rglob(pattern))
        if not sources:
            raise RuntimeError(f"{name}: missing {pattern}; keep the raw profile and case log")
        for source in sources:
            if source.is_symlink() or not source.is_file() or source.stat().st_size == 0:
                raise RuntimeError(f"{name}: invalid/empty analysis file: {source}")
            source.resolve().relative_to(case_dir.resolve())
            destination = export_dir / f"{name}__{source.name}"
            if destination.exists():
                destination = export_dir / f"{name}__{len(artifacts)}__{source.name}"
            if destination.exists():
                raise RuntimeError(f"Refusing to overwrite export: {destination}")
            shutil.copyfile(source, destination)
            destination.chmod(READABLE_FILE_MODE)
            artifacts.append({"file": destination.name, "bytes": destination.stat().st_size})
    return artifacts


def announce(output, message):
    print(message, flush=True)
    with (output / "collect.log").open("a", encoding="utf-8") as stream:
        stream.write(message + "\n")


def execute_case(args, output, case):
    name = case["case"]
    log = output / f"{name}.log"
    command = worker_command(args, name, output)
    case.update(status="running", command=command, log=log.name)
    started = time.perf_counter()
    try:
        with log.open("w", encoding="utf-8") as stream:
            process = subprocess.run(
                command,
                cwd=REPO_ROOT,
                stdout=stream,
                stderr=subprocess.STDOUT,
                timeout=args.timeout,
                check=False,
            )
        if process.returncode:
            raise RuntimeError(f"{name}: worker exit={process.returncode}; see {log}")
        case_dir = output / "raw" / name
        metadata = json.loads((case_dir / "capture.json").read_text(encoding="utf-8"))
        if metadata.get("case") != name or metadata.get("strict_correctness") is not True:
            raise ValueError(f"{name}: missing strict correctness confirmation")
        if metadata.get("operator_calls") != case["operator_calls"]:
            raise ValueError(f"{name}: unexpected operator call count")
        if metadata.get("launch_options") != launch_options(args):
            raise ValueError(f"{name}: worker used different launch parameters")
        case["capture"] = metadata
        case["artifacts"] = export_case(case_dir, output / "export", name)
        # Read exactly one exported kernel CSV, never add op_summary again.
        kernels = [item for item in case["artifacts"] if item["file"].endswith("kernel_details.csv")]
        if len(kernels) != 1:
            raise ValueError(f"{name}: expected one kernel_details.csv, found {len(kernels)}")
        source = output / "export" / kernels[0]["file"]
        aggregate, upstream = read_source(source)
        focus = make_report(aggregate, source, 1, upstream, 3, name)
        focus["capture"] = metadata
        summary = output / "export" / f"{name}__pipeline_focus.json"
        summary.write_text(serialize_bounded(focus, 32), encoding="utf-8")
        summary.chmod(READABLE_FILE_MODE)
        case["artifacts"].append({"file": summary.name, "bytes": summary.stat().st_size})
        case["status"] = "completed"
    except KeyboardInterrupt:
        case["status"] = "interrupted"
        raise
    except Exception as error:
        case.update(status="failed", error=str(error))
        raise
    finally:
        case["wall_seconds"] = time.perf_counter() - started
        if log.exists():
            log.chmod(READABLE_FILE_MODE)
            with (
                (output / "collect.log").open("a", encoding="utf-8") as collected,
                log.open(encoding="utf-8", errors="replace") as worker_log,
            ):
                shutil.copyfileobj(worker_log, collected)


def archive_exports(output):
    archive = output / "export.tar.gz"
    temporary = output / "export.tar.gz.tmp"
    with tarfile.open(temporary, "w:gz") as bundle:
        for path in sorted((output / "export").iterdir()):
            bundle.add(path, arcname=path.name, recursive=False)
        for path in (output / "manifest.json", output / "collect.log"):
            bundle.add(path, arcname=path.name, recursive=False)
    temporary.chmod(READABLE_FILE_MODE)
    temporary.replace(archive)
    return archive


def main(argv=None):
    args = parse_args(argv)
    if args.dry_run:
        print(
            json.dumps(
                {
                    "parameters": launch_options(args),
                    "cases": case_plan(args),
                },
                indent=2,
            )
        )
        return 0
    if args.worker_case:
        return capture_case(args)
    if not (args.quant_model / "config.json").is_file():
        raise ValueError("quant-model must point to an existing exported model")
    output = args.output or REPO_ROOT.parent / f"tqbmm_profile_best_{datetime.now():%Y%m%d_%H%M%S_%f}"
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    output.chmod(READABLE_DIRECTORY_MODE)
    (output / "export").mkdir(mode=READABLE_DIRECTORY_MODE)
    (output / "export").chmod(READABLE_DIRECTORY_MODE)
    settings = {**vars(args), "quant_model": str(args.quant_model.resolve()), "output": str(output)}
    manifest = {
        "status": "running",
        "settings": settings,
        "cases": case_plan(args),
        "note": "Profiling is diagnostic, not steady-state benchmarking. Raw data is not in the archive.",
    }
    write_manifest(output / "manifest.json", manifest)
    announce(output, f"Output: {output}")
    try:
        for case in manifest["cases"]:
            announce(output, f"START {case['case']} ({case['operator_calls']} operator calls)")
            case["status"] = "running"
            write_manifest(output / "manifest.json", manifest)
            execute_case(args, output, case)
            write_manifest(output / "manifest.json", manifest)
            announce(output, f"DONE {case['case']}: {len(case['artifacts'])} analysis files")
        manifest["status"] = "completed"
        write_manifest(output / "manifest.json", manifest)
        (output / "collect.log").chmod(READABLE_FILE_MODE)
        archive = archive_exports(output)
        print(f"Archive: {archive} ({archive.stat().st_size} bytes)", flush=True)
        return 0
    except KeyboardInterrupt:
        manifest["status"] = "interrupted"
        announce(output, "Interrupted; logs, manifest and available raw data are preserved. No complete archive.")
        return 130
    except Exception as error:
        manifest.update(status="failed", error=str(error))
        announce(output, traceback.format_exc())
        announce(output, "FAILED: keep collect.log and raw; no complete archive is claimed.")
        return 1
    finally:
        write_manifest(output / "manifest.json", manifest)
        (output / "collect.log").chmod(READABLE_FILE_MODE)


if __name__ == "__main__":
    raise SystemExit(main())
