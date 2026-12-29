# SPDX-License-Identifier: Apache-2.0
"""Capture one real 8K prefill per A/S2 server, using the tested 0731 snapshot."""

import argparse
import csv
import errno
import json
import re
import signal
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path

# Run this file from the staged service directory. Only the controller needs
# the newer analysis helpers; never put their checkout in the workers' PYTHONPATH.
if __name__ == "__main__" and (Path.cwd() / "vllm_ascend/attention/tqbmm_0731.py").is_file():
    sys.path.insert(0, str(Path.cwd()))

import analyze_tqbmm_profile as focus
import compare_tqbmm_service as bench
from diagnose_tqbmm_service import STOP_TIMEOUT, post, profile_config

VARIANTS = (("a1", "composition"), ("s2", "wkn512r"))
PERSISTENT = "_transpose_quant_batch_matmul_v2_kernel_macro_probe_persistent"
START_TIMEOUT = 3600
SHUTDOWN_TIMEOUT = 180
POLL_SECONDS = 3
TP_SIZE = 8
NEIGHBORS = ("prev2", "prev1", "center", "next1")


def verify_snapshot(plan):
    if not (bench.REPO / "vllm_ascend/attention/tqbmm_0731.py").is_file():
        raise ValueError("Run from the tested 0731 S2 service snapshot, not the development checkout")
    args = plan["server_args"]
    if (
        plan.get("candidate") != "wkn512r"
        or plan["workload"].get("input_len") != bench.R_TOKENS
        or int(args[args.index("--tensor-parallel-size") + 1]) != TP_SIZE
        or int(args[args.index("--data-parallel-size") + 1]) != 1
        or "--no-enable-prefix-caching" not in args
        or "--profiler-config" in args
    ):
        raise ValueError("Expected an unprofiled TP8 DP1 WKN512R 8192-token study without prefix caching")
    kernel = bench.REPO / "vllm_ascend/ops/triton/transpose_quant_batch_matmul_v2.py"
    service = kernel.read_text(encoding="utf-8").split("class PreparedWKN512R:", 1)[-1]
    if not re.search(r"self\._options\s*=\s*dict\([^)]*sync_solver\s*=\s*False\b", service):
        raise ValueError("PreparedWKN512R does not have the S2 sync_solver=False option")
    if bench.runtime_identity(plan["model"]) != plan["identity"]:
        raise ValueError("Snapshot, interpreter, packages or model changed since the timing study")


def wait_ready(process, plan, log):
    deadline = time.monotonic() + START_TIMEOUT
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"Server exit={process.returncode}; see {log}")
        try:
            models = bench.http_json(plan["base_url"] + "/v1/models")
        except OSError:
            time.sleep(POLL_SECONDS)
            continue
        if plan["model_name"] not in {model["id"] for model in models["data"]}:
            raise ValueError("Unexpected model on the profiling port")
        return
    raise TimeoutError(f"Server startup timed out; see {log}")


def wait_port(port):
    # The first server can leave short-lived sockets behind during teardown.
    deadline = time.monotonic() + SHUTDOWN_TIMEOUT
    while True:
        try:
            bench.ensure_free_port(port)
            return
        except OSError as error:
            if error.errno != errno.EADDRINUSE or time.monotonic() >= deadline:
                raise
            print(f"Waiting for 127.0.0.1:{port}; stop the old benchmark server if still running", flush=True)
            time.sleep(POLL_SECONDS)


@contextmanager
def service(plan, folder, variant):
    environment = bench.child_env(variant)
    wait_port(plan["port"])
    trace = folder / "trace"
    trace.mkdir()
    command = [*bench.server_command(plan), "--profiler-config", json.dumps(profile_config(trace))]
    log = folder / "server.log"
    print(f"Starting {variant}: {log}", flush=True)
    with log.open("x", encoding="utf-8") as stream:
        process = subprocess.Popen(
            command, cwd=bench.REPO, env=environment, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True
        )
        try:
            manifest = {
                "pid": process.pid,
                "process_starttime": bench.process_token(process.pid),
                "variant": variant,
                "command": command,
                "wo_a_switch": environment[bench.VARIANT_ENV],
                "environment_hashes": bench.selected_env(environment),
                "source_plan": plan["plan_sha256"],
            }
            bench.write_json(folder / "server.json", manifest)
            wait_ready(process, plan, log)
            bench.check_server(manifest)
            actual = bench.process_environment(process.pid)
            if (
                bench.selected_env(actual) != manifest["environment_hashes"]
                or actual.get(bench.VARIANT_ENV) != manifest["wo_a_switch"]
            ):
                raise ValueError("Server environment or Wo_a switch mismatch")
            yield log
        finally:
            if process.poll() is None:
                print(f"Stopping this run's {variant} server PID={process.pid}", flush=True)
                process.send_signal(signal.SIGINT)
                process.wait(timeout=SHUTDOWN_TIMEOUT)


def capture(plan, folder, variant, prompt):
    url = plan["base_url"]
    state = {"variant": variant, "source_plan": plan["plan_sha256"], "status": "failed"}
    with service(plan, folder, variant) as log:
        try:
            smoke = bench.prefill_smoke(plan)
            if prompt is None:

                def tokens(text):
                    return post(
                        url + "/tokenize",
                        {
                            "model": plan["model_name"],
                            "prompt": text,
                            "add_special_tokens": False,
                        },
                    )["tokens"]

                filler = tokens("A short note about the weather. ")
                question = tokens("\nQuestion: What is 2 + 2? Answer with one digit.\nAnswer:")
                remaining = bench.R_TOKENS - len(question)
                if not filler or not question or remaining <= 0:
                    raise ValueError("Unexpected tokenizer response")
                prompt = (filler * (remaining // len(filler) + 1))[:remaining] + question
            if bench.digest(prompt) != smoke["prompt_sha256"]:
                raise ValueError("Token IDs differ from the benchmark smoke prompt")
            state["smoke"] = smoke
            body = {
                "model": plan["model_name"],
                "prompt": prompt,
                "max_tokens": 1,
                "temperature": 0,
                "add_special_tokens": False,
                "ignore_eos": True,
            }
            print(f"Smoke passed; capturing {variant} 8192 in / 1 out", flush=True)
            offset = log.stat().st_size
            try:
                post(url + "/start_profile", expect_json=False)
                response = post(url + "/v1/completions", body)
                state["usage"] = response["usage"]
                state["text"] = response["choices"][0]["text"]
                if (
                    state["usage"]["prompt_tokens"] != bench.R_TOKENS
                    or state["usage"]["completion_tokens"] != 1
                    or not state["text"]
                ):
                    raise ValueError("Invalid measured completion")
            finally:
                print("Stopping and exporting; do not send another stop request", flush=True)
                post(url + "/stop_profile", timeout=STOP_TIMEOUT, expect_json=False)
            state["layer0_hits"] = bench.count_r_hits(log, offset)
            if state["layer0_hits"] != int(variant == "wkn512r"):
                raise ValueError(f"Unexpected measured layer-0 hits: {state['layer0_hits']}")
            state["status"] = "completed"
            print(f"{variant}: {state['usage']}, layer0_hits={state['layer0_hits']}", flush=True)
        except BaseException as error:
            state["error"] = str(error) or type(error).__name__
            raise
        finally:
            bench.write_json(folder / "capture.json", state)
    return prompt


def matches_native(shapes):
    # Compare both operands, not every quantized projection in the model.
    dims = [int(value) for value in re.findall(r"\d+", shapes)]
    return dims[:4] in ([8192, 4096, 4096, 1024], [8192, 4096, 1024, 4096])


def neighborhoods(source, label):
    """Same-stream context, not attribution: adjacent tasks can belong to other ops."""
    streams = defaultdict(list)
    with source.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        reader.fieldnames = [key.strip() for key in reader.fieldnames or []]
        for row in reader:
            lane = focus.pick(row, "Stream ID", "Stream Id", "Stream_id")
            if not lane:
                continue
            try:
                start = focus.number(focus.pick(row, "Start Time(us)", "Task Start Time(us)"))
                duration = focus.number(focus.pick(row, "Duration(us)", "Task Duration(us)"))
            except ValueError:
                continue
            name = focus.pick(row, "Name", "Op Name")
            match = ""
            if label == "s2" and PERSISTENT in name:
                match = "persistent"
            elif (
                label == "a1"
                and focus.family(name, focus.pick(row, "Type", "OP Type")) == "native_quant_matmul_candidate"
            ):
                shapes = focus.pick(row, "Input Shapes")
                if not shapes:
                    match = "unknown_shape"
                elif matches_native(shapes):
                    match = "shape_candidate"
            streams[(focus.pick(row, "Device_id", "Device ID"), lane)].append((start, name, duration, match))

    patterns = {}
    for tasks in streams.values():
        tasks.sort(key=lambda task: task[0])
        for index, (_, _, _, match) in enumerate(tasks):
            if not match or index < 2 or index + 1 >= len(tasks):
                continue
            window = tasks[index - 2 : index + 2]
            names = tuple(task[1] for task in window)
            totals = patterns.setdefault((match, names), [0] * (len(NEIGHBORS) + 1))
            totals[0] += 1
            for position, task in enumerate(window, 1):
                totals[position] += task[2]
    for (match, names), (count, *totals) in sorted(patterns.items(), key=lambda pair: -pair[1][0]):
        result = {"match": match, "calls": count}
        for key, name, total in zip(NEIGHBORS, names, totals):
            result[key] = name
            result[f"{key}_mean_us"] = round(total / count, 3)
        yield result


def rank_report(source, label, layers):
    aggregate, _ = focus.read_source(source)
    rank = re.search(r"(?:^|[_-])tp[_-]?(\d+)(?:[_-]|$)", str(source.parent).lower())
    devices = [key for key in aggregate.devices if key != "unknown"]
    device = devices[0] if len(devices) == 1 else ""
    stats = focus.Stats()
    native = unshaped = triton = 0
    for (name, kind, _, shapes, _), item in aggregate.shapes.items():
        if PERSISTENT in name:
            triton += item.count
            matched = label == "s2"
        elif focus.family(name, kind) == "native_quant_matmul_candidate":
            if not shapes:
                unshaped += item.count
            if not matches_native(shapes):
                continue
            native += item.count
            matched = label == "a1"
        else:
            continue
        if matched:
            stats.add(item.count, item.total_us, item.min_us, item.max_us, {})
    problems = []
    if len(devices) > 1:
        problems.append("multiple_devices")
    if aggregate.invalid:
        problems.append("invalid_rows")
    if stats.count != layers:
        problems.append("check_count")
    if label == "a1" and unshaped:
        problems.append("missing_shapes")
    if label == "a1" and triton:
        problems.append("unexpected_R")
    return {
        "case": label,
        "tp": rank[1] if rank else "",
        "device": device,
        "calls": stats.count,
        "expected": layers,
        "mean_us": round(stats.total_us / stats.count, 3) if stats.count else "",
        "sum_ms": round(stats.total_us / 1000, 4) if stats.count else "",
        "native_shape_candidates": native,
        "native_no_shape": unshaped,
        "persistent_calls": triton,
        "status": "+".join(problems) or "count_matches",
    }


def summarize(folders, layers, output):
    rows = []
    nearby = []
    for label, folder in folders.items():
        sources = sorted((folder / "trace").rglob("kernel_details.csv"))
        if not sources:
            sources = sorted((folder / "trace").rglob("op_summary*.csv"))
        if len(sources) != TP_SIZE:
            print(f"WARNING: {label}: {len(sources)}/{TP_SIZE} reports; check export in {folder}")
        for source in sources:
            try:
                row = rank_report(source, label, layers)
            except (OSError, ValueError, csv.Error) as error:
                print(f"WARNING: {source}: {error}")
                continue
            rows.append({**row, "source": str(source)})
            context = {key: row[key] for key in ("case", "tp", "device")}
            nearby.extend({**context, **pattern, "source": str(source)} for pattern in neighborhoods(source, label))
    if not rows:
        raise ValueError("No readable exports yet. Keep traces and retry with --analyze-only")
    for prefix, records in (("summary", rows), ("nearby", nearby)):
        if not records:
            print(f"No {prefix} data; inspect the trace and exported column names")
            continue
        with tempfile.NamedTemporaryFile(
            mode="w", dir=output, prefix=prefix + "-", suffix=".csv", encoding="utf-8", newline="", delete=False
        ) as handle:
            writer = csv.DictWriter(handle, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
        print(f"{prefix} CSV: {handle.name}")
    print("Matmul tasks only; A is shape-filtered, not the entire composition. Never sum TP ranks.")
    print(",".join(list(rows[0])[:-1]))
    for row in rows:
        print(",".join(str(value) for key, value in row.items() if key != "source"))


def run(base, output, analyze_only):
    plan = bench.load_plan(base)
    if not analyze_only:
        if sys.platform != "linux":
            raise ValueError("Run capture in the Linux A3 container")
        verify_snapshot(plan)
        output.mkdir(exist_ok=True)
    settings = output / "profile.json"
    if not settings.exists() and not analyze_only:
        bench.write_json(
            settings,
            {
                "source_plan": plan["plan_sha256"],
                "environment_hashes": bench.selected_env(bench.child_env("composition")),
                "layers": bench.read_json(Path(plan["model"]) / "config.json")["num_hidden_layers"],
            },
        )
    metadata = bench.read_json(settings)
    if metadata["source_plan"] != plan["plan_sha256"]:
        raise ValueError("Use a new output directory for a different study")
    if not analyze_only and metadata["environment_hashes"] != bench.selected_env(bench.child_env("composition")):
        raise ValueError("Restore the original profiling shell environment before resuming")
    folders = {}
    prompt = None
    hashes = set()
    for label, variant in VARIANTS:
        completed = [
            path.parent
            for path in output.glob(f"{label}-*/capture.json")
            if bench.read_json(path).get("status") == "completed"
        ]
        if len(completed) > 1:
            raise ValueError(f"Duplicate completed {label} captures")
        if completed:
            folder = completed[0]
            print(f"Reusing {folder}")
        elif analyze_only:
            print(f"Missing completed {label} capture")
            continue
        else:
            folder = Path(tempfile.mkdtemp(dir=output, prefix=f"{label}-"))
            prompt = capture(plan, folder, variant, prompt)
        state = bench.read_json(folder / "capture.json")
        if state["source_plan"] != plan["plan_sha256"] or state["variant"] != variant:
            raise ValueError(f"Unexpected capture identity in {folder}")
        hashes.add(state["smoke"]["prompt_sha256"])
        if len(hashes) != 1:
            raise ValueError("A and S2 prompt hashes differ")
        folders[label] = folder
    summarize(folders, metadata["layers"], output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-study", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--analyze-only", action="store_true")
    args = parser.parse_args()
    run(args.base_study.resolve(), args.output.resolve(), args.analyze_only)
