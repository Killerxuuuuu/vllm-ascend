# SPDX-License-Identifier: Apache-2.0
"""Resume the B/PWK512R/WKN512R-on study from a benchmark_tqbmm_v2 run.

Run: python -u resume_tqbmm_pmu.py /path/to/tqbmm-R-pmu.XXXXXX
The original captures are read-only. New outputs and logs go under offline/.
Each NPU worker exits before the separate msprof export process starts.
"""

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import benchmark_tqbmm_v2 as bench
import profile_tqbmm as profiler

METRICS = ("PipeUtilization", "MemoryAccess", "L2Cache")
TARGETS = ("B", "PWK512R", "WKN512R-on")
EXTRA_COUNTERS = (
    "aic_total_cycles",
    "aic_mte1_ratio",
    "aic_scalar_ratio",
    "aic_fixpipe_ratio",
    "aiv_total_cycles",
    "aiv_scalar_ratio",
)
CAPTURE_SECONDS = 300
EXPORT_SECONDS = 150


def load_plan(root):
    payload = json.loads((root / "PipeUtilization" / "results.json").read_text(encoding="utf-8"))
    # Only read the original options. Never execute a stored command or interpreter.
    plans = [bench.parse_args(cmd[3:]) for cmd in payload["commands"]]
    if not plans or any(
        not plan.worker
        or plan.profile_metric != METRICS[0]
        or plan.tokens != [8192]
        or plan.seeds != [0]
        or plan.graph_batch_size != 4
        or plan.profile_replays != 4
        for plan in plans
    ):
        raise ValueError("Expected the T8192, seed 0, 4x4 PipeUtilization worker plan")
    if [p.structure_cases for p in plans] != [[probe] for probe in TARGETS]:
        raise ValueError(f"Expected these three original targets: {TARGETS}")
    if payload["source_sha256"] != bench.source_hashes():
        raise ValueError("Benchmark sources changed since the original run; do not combine different versions")
    return plans[0]


def capture_worker(argv):
    # NPU imports and callback overrides stay inside a fresh capture process.
    import torch_npu

    args = bench.parse_args(argv)
    handler = torch_npu.profiler.tensorboard_trace_handler

    def raw_handler(path, **kwargs):
        return handler(path, **{**kwargs, "analyse_flag": False})

    def pending(case_dir, name, metric, calls):
        return {"case": name, "requested_metric": metric, "logical_calls": calls, "counter_status": "pending_export"}

    with (
        patch.object(torch_npu.profiler, "tensorboard_trace_handler", raw_handler),
        patch.object(profiler, "layout_profile_focus", pending),
    ):
        report = bench.bindoff_worker(args)
    bench.write_json(args.output / "capture.json", report)


def read_report(directory, metric, probe):
    name = "native_prepacked" if probe == "B" else "v2_probe_" + probe
    with patch.object(profiler, "COUNTER_FIELDS", profiler.COUNTER_FIELDS + EXTRA_COUNTERS):
        focus = profiler.layout_profile_focus(directory, name, metric, 16)
    report = {
        "T": 8192,
        "seed": 0,
        "layout_abcd": {
            "probe": probe,
            "target": name,
            "probe_dtype": "int32" if probe in bench.RAW_CASES else "bfloat16",
        },
        "profiles": {name: focus},
    }
    (row,) = bench.structure_profile_rows(report)
    if row["status"] != "observed" or not row["matmul_us"]:
        raise ValueError(f"{row['status']}: matched {row['matched']}/16; {focus['warnings']}")
    if metric == "PipeUtilization" and not row.get("aic_mac_ratio"):
        raise ValueError("Missing or zero aic_mac_ratio for matmul")
    return report


def run_logged(command, log, seconds):
    print(f"  log: {log}", flush=True)
    with log.open("w", encoding="utf-8") as stream:
        result = subprocess.run(
            ["timeout", "-k", "15s", f"{seconds}s", *command],
            stdout=stream,
            stderr=subprocess.STDOUT,
            check=False,
        )
    if result.returncode:
        tail = log.read_text(encoding="utf-8", errors="replace").splitlines()[-20:]
        raise RuntimeError(f"exit={result.returncode}: {log}\n" + "\n".join(tail))


def collect(plan, directory, metric, probe):
    directory.mkdir(parents=True, exist_ok=True)
    # A previous export timeout must not cost another NPU capture.
    captures = list(directory.glob("capture-*/capture.json"))
    if len(captures) > 1:
        raise RuntimeError(f"Ambiguous captures under {directory}")
    if captures:
        work = captures[0].parent
    else:
        work = Path(tempfile.mkdtemp(prefix="capture-", dir=directory))
        plan.output = work
        plan.profile_metric = metric
        command = bench.worker_command(plan, 8192, 0, probe)
        command[2:3] = [str(Path(__file__).resolve()), "--capture"]
        run_logged(command, work / "capture.log", CAPTURE_SECONDS)
    roots = [p for p in work.rglob("PROF_*") if p.is_dir()]
    if len(roots) != 1:
        raise RuntimeError(f"Expected one PROF directory under {work}, found {roots}")
    print(f"  exporting {roots[0]}", flush=True)
    run_logged(
        ["msprof", "--export=on", "--type=text", "--clear=off", f"--output={roots[0]}"],
        work / "export.log",
        EXPORT_SECONDS,
    )
    return read_report(work, metric, probe)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Original run containing PipeUtilization/results.json")
    parser.add_argument("--dry-run", action="store_true", help="Validate existing CSVs and list missing work only")
    args = parser.parse_args(argv)
    root = args.run.resolve(strict=True)
    plan = load_plan(root)
    out = root / "offline"
    print(f"Model: {plan.quant_model}  Device: {plan.device}\nOutput: {out}", flush=True)
    if not args.dry_run:
        if not (plan.quant_model / "config.json").is_file() or not all(shutil.which(c) for c in ("msprof", "timeout")):
            raise RuntimeError("Check the quantized model, msprof and timeout in the original container")
        out.mkdir(exist_ok=True)
    reports = []
    for metric in METRICS:
        for probe in TARGETS:
            print(f"{metric} / {probe}", flush=True)
            destination = out / metric / probe
            for directory in (root / metric / probe, destination):
                if not directory.is_dir():
                    continue
                try:
                    report = read_report(directory, metric, probe)
                except (ValueError, RuntimeError) as error:
                    print(f"  not reusable: {error}")
                    continue
                print(f"  reuse: {directory}")
                break
            else:
                if args.dry_run:
                    print("  pending")
                    continue
                report = collect(plan, destination, metric, probe)
            (row,) = bench.structure_profile_rows(report)
            print(f"  matched={row['matched']}/16  matmul_us={row['matmul_us']}", flush=True)
            reports.append(report)
            if not args.dry_run:
                bench.write_summary(out / "summary.csv", reports, bench.structure_profile_rows)
                bench.write_json(out / "reports.json", reports)
    if not args.dry_run:
        print((out / "summary.csv").read_text(encoding="utf-8"))
        print(out / "summary.csv")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--capture"]:
        capture_worker(sys.argv[2:])
    else:
        main()
