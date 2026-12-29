# SPDX-License-Identifier: Apache-2.0
import csv
import json
import signal
from contextlib import contextmanager
from unittest.mock import Mock

import pytest

import profile_tqbmm_0731 as profile


def test_snapshot_requires_s2_and_frozen_identity(tmp_path, monkeypatch):
    marker = tmp_path / "vllm_ascend/attention/tqbmm_0731.py"
    marker.parent.mkdir(parents=True)
    marker.touch()
    kernel = tmp_path / "vllm_ascend/ops/triton/transpose_quant_batch_matmul_v2.py"
    kernel.parent.mkdir(parents=True)
    monkeypatch.setattr(profile.bench, "REPO", tmp_path)
    monkeypatch.setattr(profile.bench, "runtime_identity", lambda _: {"snapshot": "same"})
    plan = {
        "model": "test",
        "identity": {"snapshot": "same"},
        "candidate": "wkn512r",
        "workload": {"input_len": 8192},
        "server_args": ["--tensor-parallel-size", "8", "--data-parallel-size", "1", "--no-enable-prefix-caching"],
    }
    kernel.write_text("class PreparedWKN512R:\n    self._options = dict(BM=bm, **schedule)")
    with pytest.raises(ValueError, match="sync_solver"):
        profile.verify_snapshot(plan)
    kernel.write_text("class PreparedWKN512R:\n    self._options = dict(BM=bm, sync_solver=False, **schedule)")
    profile.verify_snapshot(plan)
    plan["identity"] = {}
    with pytest.raises(ValueError, match="changed"):
        profile.verify_snapshot(plan)


@pytest.mark.parametrize("variant,switch", [("composition", "0"), ("wkn512r", "2")])
def test_service_reuses_staged_command_and_stops_own_process(tmp_path, monkeypatch, variant, switch):
    process = Mock(pid=456)
    process.poll.return_value = None
    launch = Mock(return_value=process)
    monkeypatch.setattr(profile.subprocess, "Popen", launch)
    monkeypatch.setattr(profile, "wait_port", Mock())
    monkeypatch.setattr(profile.bench, "server_command", lambda _: ["python", "-m", "server"])
    monkeypatch.setattr(profile.bench, "process_token", lambda _: "123")
    monkeypatch.setattr(profile.bench, "process_environment", lambda _: launch.call_args.kwargs["env"])
    monkeypatch.setattr(profile.bench, "http_json", lambda _: {"data": [{"id": "dsv4-int8"}]})
    plan = {"port": 18008, "model_name": "dsv4-int8", "base_url": "http://localhost", "plan_sha256": "abc"}
    with pytest.raises(RuntimeError, match="failed request"), profile.service(plan, tmp_path, variant):
        command = launch.call_args.args[0]
        assert command[:-1] == ["python", "-m", "server", "--profiler-config"]
        assert json.loads(command[-1])["torch_profiler_dir"] == str(tmp_path / "trace")
        assert launch.call_args.kwargs["env"][profile.bench.VARIANT_ENV] == switch
        raise RuntimeError("failed request")
    process.send_signal.assert_called_once_with(signal.SIGINT)
    process.wait.assert_called_once()


def test_nearby_same_stream_only_and_timestamp_order(tmp_path):
    path = tmp_path / "kernel_details.csv"
    path.write_text(
        "Name,Duration(us),Input Shapes,Start Time(us),Stream ID\n"
        "Stack,1,,80,0\n"
        'QuantBatchMatmulV3,30,"8192,4096;4096,1024",30,0\n'
        "DynamicQuant,5,,10,0\n"
        "Transpose,7,,20,0\n"
        "OtherStream,9,,25,1\n",
        encoding="utf-8",
    )
    (pattern,) = profile.neighborhoods(path, "a1")
    assert pattern["prev2"] == "DynamicQuant" and pattern["prev1"] == "Transpose"
    assert pattern["center_mean_us"] == 30 and pattern["next1"] == "Stack"
    assert list(profile.neighborhoods(path, "s2")) == []


def test_resume_after_failed_s2_does_not_restart_a(tmp_path, monkeypatch):
    plan = {"plan_sha256": "abc"}
    monkeypatch.setattr(profile.bench, "load_plan", lambda _: plan)
    monkeypatch.setattr(profile, "verify_snapshot", lambda _: None)
    monkeypatch.setattr(profile.sys, "platform", "linux")
    monkeypatch.setattr(profile, "summarize", Mock())
    env = profile.bench.selected_env(profile.bench.child_env("composition"))
    profile.bench.write_json(tmp_path / "profile.json", {"source_plan": "abc", "layers": 1, "environment_hashes": env})
    completed = {"source_plan": "abc", "status": "completed", "variant": "composition", "smoke": {"prompt_sha256": "x"}}
    profile.bench.write_json(tmp_path / "a1-success/capture.json", completed)
    profile.bench.write_json(tmp_path / "s2-failed/capture.json", {"status": "failed"})

    def capture(plan, folder, variant, prompt):
        assert variant == "wkn512r"
        profile.bench.write_json(folder / "capture.json", {**completed, "variant": variant})

    monkeypatch.setattr(profile, "capture", capture)
    profile.run(tmp_path, tmp_path, False)
    assert len(list(tmp_path.glob("s2-*/capture.json"))) == 2
    profile.summarize.assert_called_once()


def test_rank_report_filters_native_candidates_and_r(tmp_path):
    path = tmp_path / "pp0_tp5_ep5_ascend_pt" / "ASCEND_PROFILER_OUTPUT" / "kernel_details.csv"
    path.parent.mkdir(parents=True)
    path.write_text(
        "Name,Duration(us),Input Shapes,Device_id\n"
        'QuantBatchMatmulV3,30,"8192,4096;4096,1024;1024",5\n'
        'QuantBatchMatmulV3,32,"[8192,4096];[1024,4096]",5\n'
        'QuantBatchMatmulV3,85,"8192,4096;4096,4096",5\n'
        "QuantBatchMatmulV3,95,,5\n"
        f"{profile.PERSISTENT},22,,5\n"
        "_transpose_quant_batch_matmul_v2_kernel_macro,90,,5\n",
        encoding="utf-8",
    )
    a = profile.rank_report(path, "a1", 2)
    assert (a["tp"], a["device"], a["calls"], a["mean_us"]) == ("5", "5", 2, 31)
    assert a["native_no_shape"] == 1
    assert "unexpected_R" in a["status"]
    r = profile.rank_report(path, "s2", 1)
    assert r["calls"] == 1 and r["sum_ms"] == 0.022


@pytest.mark.parametrize("failure", [None, "request", "route", "export"])
def test_capture_single_prefill_and_stop(tmp_path, monkeypatch, failure):
    log = tmp_path / "server.log"
    calls = []
    tokens = [1] * (profile.bench.R_TOKENS - 1) + [2]

    @contextmanager
    def server(*args):
        log.write_text(profile.bench.R_MARKER)
        yield log

    def post(url, body=None, **kwargs):
        endpoint = url.split("/")[-1]
        calls.append(endpoint)
        if endpoint == "tokenize":
            return {"tokens": [2 if "Question:" in body["prompt"] else 1]}
        if endpoint == "completions":
            assert body["max_tokens"] == 1 and body["prompt"] == tokens
            if failure == "request":
                raise RuntimeError("broken request")
            if failure != "route":
                with log.open("a") as stream:
                    stream.write(profile.bench.R_MARKER)
            return {"choices": [{"text": "4"}], "usage": {"prompt_tokens": 8192, "completion_tokens": 1}}
        if endpoint == "stop_profile" and failure == "export":
            raise RuntimeError("failed export")

    monkeypatch.setattr(profile, "service", server)
    monkeypatch.setattr(profile, "post", post)
    monkeypatch.setattr(profile.bench, "prefill_smoke", lambda _: {"prompt_sha256": profile.bench.digest(tokens)})
    plan = {"base_url": "http://localhost", "model_name": "test", "plan_sha256": "plan"}
    if failure:
        with pytest.raises((RuntimeError, ValueError)):
            profile.capture(plan, tmp_path, "wkn512r", None)
    else:
        assert profile.capture(plan, tmp_path, "wkn512r", None) == tokens
    state = profile.bench.read_json(tmp_path / "capture.json")
    assert state["status"] == ("failed" if failure else "completed")
    assert calls == ["tokenize", "tokenize", "start_profile", "completions", "stop_profile"]


def test_analyze_only_no_server_or_duplicate_exports(tmp_path, monkeypatch):
    monkeypatch.setattr(profile.bench, "load_plan", lambda _: {"plan_sha256": "abc"})
    monkeypatch.setattr(profile, "capture", Mock(side_effect=AssertionError))
    profile.bench.write_json(tmp_path / "profile.json", {"source_plan": "abc", "layers": 1})
    for label, variant in profile.VARIANTS:
        folder = tmp_path / (label + "-test")
        profile.bench.write_json(
            folder / "capture.json",
            {"source_plan": "abc", "status": "completed", "variant": variant, "smoke": {"prompt_sha256": "test"}},
        )
        trace = folder / "trace"
        trace.mkdir()
        (trace / "kernel_details.csv").write_text("Name,Duration(us)\nOther,1\n")
        (trace / "op_summary_1.csv").write_text("Name,Duration(us)\nOther,1\n")
    profile.run(tmp_path, tmp_path, True)
    with next(tmp_path.glob("summary-*.csv")).open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 2
    assert all(row["status"] == "check_count" and row["sum_ms"] == "" for row in rows)
