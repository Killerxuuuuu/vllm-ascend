# SPDX-License-Identifier: Apache-2.0
"""CPU-only orchestrator tests, no NPU/vLLM imports; use --noconftest."""

import csv
import io
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import compare_tqbmm_service as comparison


def make_study(tmp_path, monkeypatch, extra=None):
    model = tmp_path / "model"
    model.mkdir(exist_ok=True)
    (model / "config.json").write_text("{}")
    monkeypatch.setattr(comparison, "runtime_identity", lambda model: {"python": "python", "model": str(model)})
    args = comparison.parse_args(
        [
            "init",
            "--study",
            str(tmp_path / "study"),
            "--model",
            str(model),
            "--concurrencies",
            "1",
            "8",
            "--repeats",
            "2",
            "--num-prompts",
            "8",
            *(extra or []),
        ]
    )
    plan = comparison.make_plan(args)
    args.study.mkdir()
    comparison.write_json(args.study / "plan.json", plan)
    return args.study, plan


def good_result(plan, count):
    work = plan["workload"]
    return {
        "completed": count,
        "failed": 0,
        "total_input_tokens": count * work["input_len"],
        "total_output_tokens": count * work["output_len"],
        **dict.fromkeys(comparison.METRICS, 10.0),
    }


def prepare_session(study, plan, variant="composition", name="a1"):
    folder = study / "sessions" / name
    folder.mkdir(parents=True)
    manifest = {
        "session": name,
        "variant": variant,
        "pid": 123,
        "process_starttime": "12345",
        "plan_sha256": plan["plan_sha256"],
        "wo_a_switch": comparison.child_env(variant)[comparison.VARIANT_ENV],
    }
    comparison.write_json(folder / "server.json", manifest)
    (folder / "server.log").write_text("Capturing CUDA graphs (decode, FULL): 100%\n", encoding="utf-8")
    return folder


def fake_runner(monkeypatch, plan, bad=False):
    calls = []

    def run(command, **kwargs):
        calls.append(command)
        output = Path(command[command.index("--result-dir") + 1]) / command[command.index("--result-filename") + 1]
        count = int(command[command.index("--num-prompts") + 1])
        length = int(command[command.index("--random-input-len") + 1])
        result = good_result({"workload": {**plan["workload"], "input_len": length}}, count)
        if bad and "warmup" not in output.name:
            result["total_output_tokens"] -= 1
        comparison.write_json(output, result)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(comparison, "require_ready", lambda *args: None)
    monkeypatch.setattr(comparison, "check_identity", lambda *args: None)
    monkeypatch.setattr(comparison, "npu_snapshot", lambda *args: None)
    monkeypatch.setattr(comparison, "process_environment", lambda pid: comparison.child_env("composition"))
    monkeypatch.setattr(comparison.subprocess, "run", run)
    return calls


def test_common_plan_has_no_profiler_prefix_cache_or_eager(tmp_path, monkeypatch):
    study, plan = make_study(tmp_path, monkeypatch)
    assert comparison.load_plan(study) == plan
    arguments = plan["server_args"]
    assert "--no-enable-prefix-caching" in arguments
    assert "--enforce-eager" not in arguments
    assert "--profiler-config" not in arguments
    assert "--speculative-config" not in arguments
    compilation = json.loads(arguments[arguments.index("--compilation-config") + 1])
    assert compilation == {"cudagraph_mode": "FULL_DECODE_ONLY", "cudagraph_capture_sizes": [8, 16, 24, 32]}
    assert plan["kernel_config"] == {"block_shape": [64, 64, 128], "num_stages": 2}


def test_two_child_environments_only_differ_in_existing_switch(monkeypatch):
    for name in comparison.PROFILE_ENV:
        monkeypatch.setenv(name, "enabled")
    a = comparison.child_env("composition")
    b = comparison.child_env("triton")
    assert {key for key in a if a[key] != b.get(key)} == {comparison.VARIANT_ENV}
    assert comparison.selected_env(a) == comparison.selected_env(b)
    assert all(name not in a for name in comparison.PROFILE_ENV)
    assert a["VLLM_LOGGING_LEVEL"] == "INFO"
    assert a["PYTHONPATH"].split(comparison.os.pathsep)[0] == str(comparison.REPO)


def test_secrets_are_not_stored_in_environment_manifest():
    value = "do-not-export-secret"
    hashed = comparison.selected_env({"VLLM_SECRET": value})
    assert value not in json.dumps(hashed)


def test_shared_workload_commands_reproduce_seed_and_token_lengths(tmp_path, monkeypatch):
    _, plan = make_study(tmp_path, monkeypatch)
    path = tmp_path / "c64-r1.json"
    command, count = comparison.bench_command(plan, 64, 0, path)
    assert count == 256
    assert command[command.index("--random-output-len") + 1] == "256"
    assert command[command.index("--seed") + 1] == "123"
    assert command[command.index("--temperature") + 1] == "0"
    assert "--ignore-eos" in command
    assert "--profile" not in command
    assert command == comparison.bench_command(plan, 64, 0, path)[0]
    warmup, warmup_count = comparison.bench_command(plan, 64, 0, path, warmup=True)
    assert warmup_count == 128
    assert warmup[warmup.index("--random-output-len") + 1] == "256"


@pytest.mark.parametrize(
    ("key", "bad"),
    [
        ("completed", 7),
        ("failed", 1),
        ("total_input_tokens", 0),
        ("total_output_tokens", 0),
        ("mean_ttft_ms", float("nan")),
        ("duration", 0),
        ("output_throughput", 0),
        ("mean_tpot_ms", -1),
    ],
)
def test_strict_result_rejection(tmp_path, monkeypatch, key, bad):
    _, plan = make_study(tmp_path, monkeypatch)
    result = good_result(plan, 8)
    result[key] = bad
    with pytest.raises(ValueError):
        comparison.validate_result(result, plan["workload"], 8)


def test_edited_plan_is_rejected(tmp_path, monkeypatch):
    study, plan = make_study(tmp_path, monkeypatch)
    plan["workload"]["repeats"] += 1
    (study / "plan.json").write_text(json.dumps(plan))
    with pytest.raises(ValueError, match="edited"):
        comparison.load_plan(study)


def test_check_identity_and_env_rejection(tmp_path, monkeypatch):
    _, plan = make_study(tmp_path, monkeypatch)
    environment = comparison.child_env("triton")
    comparison.check_identity(plan, environment)
    environment["ASCEND_VISIBLE_DEVICES"] = "0"
    with pytest.raises(ValueError, match="environment"):
        comparison.check_identity(plan, environment)
    monkeypatch.setattr(comparison, "runtime_identity", lambda model: {})
    with pytest.raises(ValueError, match="changed"):
        comparison.check_identity(plan, comparison.child_env("triton"))


def test_complete_run_warmups_rotation_and_manifest(tmp_path, monkeypatch):
    study, plan = make_study(tmp_path, monkeypatch)
    folder = prepare_session(study, plan)
    calls = fake_runner(monkeypatch, plan)
    args = SimpleNamespace(study=study, session="a1", timeout=5)
    comparison.run_bench(args, plan)
    report = comparison.read_json(folder / "validated.json")
    assert report["status"] == "completed"
    assert [(r["concurrency"], r["repeat"]) for r in report["records"]] == [(1, 1), (8, 1), (8, 2), (1, 2)]
    assert len(calls) == 8  # Four identical-protocol warmups, four measured rounds.
    with pytest.raises(FileExistsError):
        comparison.run_bench(args, plan)


@pytest.mark.parametrize(
    ("length", "tokens", "text"), [(8192, 8192, "4"), (8192, 8192, " "), (65536, 8192, "4"), (262144, 262144, "4")]
)
def test_r_smoke_checks_token_count_and_content(monkeypatch, length, tokens, text):
    opener = Mock()
    monkeypatch.setattr(comparison.urllib.request, "build_opener", lambda *args: opener)
    replies = [
        {"tokens": [1, 2, 3]},
        {"tokens": [4, 5]},
        {"choices": [{"text": text}], "usage": {"prompt_tokens": tokens}},
    ]
    streams = [io.BytesIO(json.dumps(reply).encode()) for reply in replies]
    for stream in streams:
        stream.status = 200
    opener.open.side_effect = streams
    plan = {"base_url": "http://127.0.0.1:8000", "model_name": "dsv4-int8", "workload": {"input_len": length}}
    if tokens == length and text.strip():
        assert comparison.prefill_smoke(plan)["text"] == text
    else:
        with pytest.raises(ValueError, match="nonempty completion"):
            comparison.prefill_smoke(plan)
    request = opener.open.call_args.args[0]
    assert request.full_url.endswith("/v1/completions")
    prompt = json.loads(request.data)["prompt"]
    assert len(prompt) == length and prompt[-2:] == [4, 5]


def test_long_prefill_sweep_uses_one_server_per_variant(tmp_path, monkeypatch):
    lengths = [65536, 131072, 262144]
    study, plan = make_study(
        tmp_path,
        monkeypatch,
        [
            "--candidate",
            "wkn512r",
            "--max-model-len",
            "262160",
            "--output-len",
            "16",
            "--input-lens",
            *map(str, lengths),
        ],
    )
    assert plan["kernel_config"]["shape"][0] == 8192
    assert plan["server_args"][plan["server_args"].index("--max-num-batched-tokens") + 1] == "8192"
    assert comparison.load_plan(study) == plan
    for name, variant in (("a1", "composition"), ("r1", "wkn512r")):
        folder = prepare_session(study, plan, variant, name)
        calls = fake_runner(monkeypatch, plan)
        monkeypatch.setattr(comparison, "process_environment", Mock(return_value=comparison.child_env(variant)))
        smoke = Mock(return_value={"text": "4"})
        monkeypatch.setattr(comparison, "prefill_smoke", smoke)
        monkeypatch.setattr(comparison, "count_r_hits", Mock(return_value=int(name == "r1")))
        comparison.run_bench(SimpleNamespace(study=study, session=name, timeout=5), plan)
        assert [call.args[0]["workload"]["input_len"] for call in smoke.call_args_list] == lengths
        assert [int(cmd[cmd.index("--random-input-len") + 1]) for cmd in calls] == [
            length for length in lengths for _ in range(8)
        ]
        for length in lengths:
            result = comparison.read_json(folder / f"input-{length}" / "validated.json")
            assert result["input_len"] == length and len(result["records"]) == 4
    args = SimpleNamespace(study=study, sessions=["a1", "r1"])
    comparison.compare(args, plan)
    with (study / "comparison-a1-r1.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert [(int(row["input_len"]), int(row["C"]), row["session"]) for row in rows] == [
        (n, c, s) for n in lengths for c in (1, 8) for s in args.sessions
    ]
    args.input_len = lengths[0]
    comparison.compare(args, plan)
    assert (study / "comparison-a1-r1-input-65536.csv").is_file()
    args.input_len = 8192
    with pytest.raises(ValueError, match="not in the frozen plan"):
        comparison.compare(args, plan)
    assert comparison.load_plan(study) == plan


def test_failed_longest_case_preserves_shorter_comparisons(tmp_path, monkeypatch):
    study, plan = make_study(
        tmp_path,
        monkeypatch,
        [
            "--candidate",
            "wkn512r",
            "--input-lens",
            "65536",
            "131072",
            "262144",
            "--max-model-len",
            "262272",
            "--output-len",
            "16",
        ],
    )
    for session, variant in (("a1", "composition"), ("r1", "wkn512r")):
        folder = prepare_session(study, plan, variant, session)
        fake_runner(monkeypatch, plan)
        monkeypatch.setattr(comparison, "process_environment", Mock(return_value=comparison.child_env(variant)))
        monkeypatch.setattr(comparison, "prefill_smoke", Mock(side_effect=[{}, {}, TimeoutError("long prefill")]))
        monkeypatch.setattr(comparison, "count_r_hits", Mock(return_value=int(session == "r1")))
        with pytest.raises(TimeoutError, match="long prefill"):
            comparison.run_bench(SimpleNamespace(study=study, session=session, timeout=5), plan)
        assert (folder / "input-262144/bench/failure.json").is_file()
        assert not (folder / "input-262144/validated.json").exists()
    args = SimpleNamespace(study=study, sessions=["a1", "r1"])
    with pytest.raises(FileNotFoundError):
        comparison.compare(args, plan)
    assert not (study / "comparison-a1-r1.csv").exists()
    for length in (65536, 131072):
        args.input_len = length
        comparison.compare(args, plan)
        assert (study / f"comparison-a1-r1-input-{length}.csv").is_file()


@pytest.mark.parametrize("hit", ["startup", "smoke", "measured"])
def test_wkn512r_must_run_after_startup_and_during_timing(tmp_path, monkeypatch, hit):
    study, plan = make_study(tmp_path, monkeypatch, ["--candidate", "wkn512r", "--input-len", "8192"])
    assert plan["kernel_config"]["shape"] == [8192, 1, 4096, 1024]
    folder = prepare_session(study, plan, "wkn512r", "r1")
    fake_runner(monkeypatch, plan)
    env = comparison.child_env("wkn512r")
    assert env[comparison.VARIANT_ENV] == "2"
    monkeypatch.setattr(comparison, "process_environment", lambda pid: env)

    def marker():
        with (folder / "server.log").open("a") as log:
            print(comparison.R_MARKER, file=log)

    marker()

    def smoke(plan):
        if hit != "startup":
            marker()
        return {"text": "4"}

    monkeypatch.setattr(comparison, "prefill_smoke", smoke)
    runner = comparison.subprocess.run

    def run(*args, **kwargs):
        if hit == "measured":
            marker()
        return runner(*args, **kwargs)

    monkeypatch.setattr(comparison.subprocess, "run", run)
    args = SimpleNamespace(study=study, session="r1", timeout=5)
    if hit == "measured":
        comparison.run_bench(args, plan)
        assert all(row["r_hits"] == 1 for row in comparison.read_json(folder / "validated.json")["records"])
    else:
        with pytest.raises(ValueError, match="WKN512R"):
            comparison.run_bench(args, plan)
        assert not (folder / "validated.json").exists()


def test_r_study_rejects_v1_and_wrong_token_budget(tmp_path, monkeypatch):
    with pytest.raises(SystemExit):
        make_study(tmp_path, monkeypatch, ["--candidate", "wkn512r"])
    study, plan = make_study(tmp_path, monkeypatch, ["--candidate", "wkn512r", "--input-len", "8192"])
    monkeypatch.setattr(comparison.sys, "platform", "linux")
    with pytest.raises(ValueError, match="frozen candidate"):
        comparison.serve(SimpleNamespace(study=study, session="old", variant="triton"), plan)


def test_bad_run_keeps_raw_data_but_has_no_validated_report(tmp_path, monkeypatch):
    study, plan = make_study(tmp_path, monkeypatch)
    folder = prepare_session(study, plan)
    fake_runner(monkeypatch, plan, bad=True)
    with pytest.raises(ValueError, match="total_output_tokens"):
        comparison.run_bench(SimpleNamespace(study=study, session="a1", timeout=5), plan)
    assert not (folder / "validated.json").exists()
    assert (folder / "bench/c1-r1.json").exists()
    assert comparison.read_json(folder / "bench/failure.json")["rankable"] is False


def test_missing_capture_prevents_client_requests(tmp_path, monkeypatch):
    study, plan = make_study(tmp_path, monkeypatch)
    folder = prepare_session(study, plan)
    (folder / "server.log").write_text("No capture\n")
    calls = fake_runner(monkeypatch, plan)
    with pytest.raises(ValueError, match="No Graph capture"):
        comparison.run_bench(SimpleNamespace(study=study, session="a1", timeout=5), plan)
    assert not calls


def test_pid_reuse_rejected(monkeypatch):
    monkeypatch.setattr(comparison, "process_token", lambda pid: "new")
    with pytest.raises(ValueError, match="reused"):
        comparison.check_server({"pid": 123, "process_starttime": "old"})


def test_serving_does_not_kill_existing_service(tmp_path, monkeypatch):
    study, plan = make_study(tmp_path, monkeypatch)
    monkeypatch.setattr(comparison.sys, "platform", "linux")
    monkeypatch.setattr(comparison, "check_identity", lambda *args: None)
    monkeypatch.setattr(comparison, "ensure_free_port", Mock(side_effect=OSError("already in use")))
    spawn = Mock()
    monkeypatch.setattr(comparison.subprocess, "Popen", spawn)
    with pytest.raises(OSError, match="already in use"):
        comparison.serve(SimpleNamespace(study=study, session="a1", variant="composition"), plan)
    spawn.assert_not_called()


@pytest.mark.parametrize("candidate", ["triton", "wkn512r"])
def test_compare_separate_baseline_sessions_and_deltas(tmp_path, monkeypatch, candidate):
    study, plan = make_study(tmp_path, monkeypatch, ["--candidate", candidate, "--input-len", "8192"])
    for name, variant, speed in [("a1", "composition", 10), ("b1", candidate, 12), ("a2", "composition", 11)]:
        folder = prepare_session(study, plan, variant, name)
        records = []
        for concurrency in plan["workload"]["concurrencies"]:
            for repeat in (1, 2):
                result = good_result(plan, 8)
                result["output_throughput"] = speed
                records.append({"concurrency": concurrency, "repeat": repeat, **result})
        comparison.write_json(
            folder / "validated.json",
            {
                "status": "completed",
                "session": name,
                "variant": variant,
                "plan_sha256": plan["plan_sha256"],
                "records": records,
            },
        )
    comparison.compare(SimpleNamespace(study=study, sessions=["a1", "b1", "a2"]), plan)
    report = comparison.read_json(study / "comparison-a1-b1-a2.json")
    pairs = report["by_concurrency"][0]["comparisons"]
    assert len(pairs) == 2
    assert pairs[0]["change_pct"]["output_throughput"] == pytest.approx(20)
    assert (study / "comparison-a1-b1-a2.csv").is_file()


@pytest.mark.parametrize("extra", [["--enforce-eager"], ["--profiler-config", "{}"], ["--additional-config", "[]"]])
def test_fixed_server_args_cannot_be_overridden(tmp_path, monkeypatch, extra):
    with pytest.raises(ValueError, match="Only"):
        make_study(tmp_path, monkeypatch, ["--server-extra-json", json.dumps(extra)])


@pytest.mark.parametrize(
    "options",
    [
        ["--repeats", "0"],
        ["--waves", "0"],
        ["--concurrencies", "1", "1"],
        ["--capture-sizes", "1", "8"],
        ["--output-len", "1"],
        ["--memory-utilization", "1"],
        ["--input-lens", "8192", "8192"],
        ["--candidate", "wkn512r", "--input-lens", "8192", "65535"],
        ["--candidate", "wkn512r", "--input-len", "65536", "--max-batched-tokens", "65536"],
        [
            "--candidate",
            "wkn512r",
            "--input-lens",
            "262144",
            "65536",
            "--max-model-len",
            "262144",
            "--output-len",
            "16",
        ],
    ],
)
def test_invalid_init_options(options):
    with pytest.raises(SystemExit):
        comparison.parse_args(["init", "--study", "unused", "--model", "unused", *options])


@pytest.mark.parametrize("name", ["../escape", "/tmp/a", "a b", "a" * 41])
def test_invalid_session_names(name):
    with pytest.raises(SystemExit):
        comparison.parse_args(["run", "--study", "unused", "--session", name])
