# SPDX-License-Identifier: Apache-2.0
"""Offline capture orchestration tests; no NPU or msprof required."""

import csv
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import resume_tqbmm_pmu as resume


def make_plan(root):
    original = root / "PipeUtilization"
    original.mkdir()
    (root / "config.json").write_text("{}", encoding="utf-8")
    args = resume.bench.parse_args(
        [
            "--quant-model",
            str(root),
            "--output",
            str(original),
            "--profile-targets",
            *resume.TARGETS,
            "--profile-metric",
            "PipeUtilization",
            "--timing-mode",
            "graph",
            "--tokens",
            "8192",
            "--seeds",
            "0",
            "--device",
            "npu:4",
        ]
    )
    commands = [resume.bench.worker_command(args, 8192, 0, probe) for probe in resume.TARGETS]
    resume.bench.write_json(
        original / "results.json",
        {
            "commands": commands,
            "source_sha256": resume.bench.source_hashes(),
        },
    )
    return commands


def make_csv(path, probe, metric, calls=16):
    path.mkdir(parents=True, exist_ok=True)
    name = "QuantBatchMatmulV3" if probe == "B" else "_transpose_quant_batch_matmul_v2_kernel_macro_probe_persistent"
    field = {"PipeUtilization": "aic_mac_ratio", "MemoryAccess": "aic_GM_to_L1_datas(KB)", "L2Cache": "l2_hit"}[metric]
    (path / "op_summary_test.csv").write_text(
        f"Op Name,Task Duration(us),{field},aic_mte1_ratio,aic_total_cycles\n" + f"{name},600,0.75,0.6,12345\n" * calls,
        encoding="utf-8",
    )


def test_resume_seven_and_reuse_complete_run(tmp_path, monkeypatch, capsys):
    make_plan(tmp_path)
    for probe in resume.TARGETS[:2]:
        make_csv(tmp_path / "PipeUtilization" / probe, probe, "PipeUtilization")
    resume.main([str(tmp_path), "--dry-run"])
    assert capsys.readouterr().out.count("pending") == 7
    assert not (tmp_path / "offline").exists()
    monkeypatch.setattr(resume.shutil, "which", lambda cmd: cmd)
    launches = []

    def simulate(cmd, log, seconds):
        if cmd[0] == "msprof":
            raw = Path(cmd[-1].split("=", 1)[1])
            assert raw.is_dir()
            make_csv(raw, *launches[-1])
        else:
            assert cmd[3] == "--capture"
            worker = resume.bench.parse_args(cmd[4:])
            assert worker.worker and worker.device == "npu:4"
            launches.append((worker.profile_targets[0], worker.profile_metric))
            (worker.output / "PROF_mock").mkdir()
            (worker.output / "capture.json").write_text("{}", encoding="utf-8")

    monkeypatch.setattr(resume, "run_logged", simulate)
    resume.main([str(tmp_path)])
    resume.main([str(tmp_path)])
    assert launches == [(probe, metric) for metric in resume.METRICS for probe in resume.TARGETS][2:]
    with (tmp_path / "offline" / "summary.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 9
    assert rows[1]["aic_mte1_ratio"] == "0.6"
    assert rows[1]["aic_total_cycles"] == "12345.0"


def test_incomplete_csv_not_reused(tmp_path):
    make_csv(tmp_path, "PWK512R", "PipeUtilization", calls=15)
    with pytest.raises(ValueError, match="15/16"):
        resume.read_report(tmp_path, "PipeUtilization", "PWK512R")


def test_retry_only_export_after_timeout(tmp_path, monkeypatch):
    make_plan(tmp_path)
    plan = resume.load_plan(tmp_path)
    directory = tmp_path / "offline"
    work = directory / "capture-test"
    (work / "PROF_test").mkdir(parents=True)
    (work / "capture.json").write_text("{}", encoding="utf-8")
    run = Mock(side_effect=RuntimeError("export timeout"))
    monkeypatch.setattr(resume, "run_logged", run)
    with pytest.raises(RuntimeError, match="export timeout"):
        resume.collect(plan, directory, "PipeUtilization", "PWK512R")
    assert run.call_count == 1 and run.call_args.args[0][0] == "msprof"


def test_worker_disables_online_analysis_only_in_scope(tmp_path, monkeypatch):
    commands = make_plan(tmp_path)
    handler = Mock()
    api = SimpleNamespace(tensorboard_trace_handler=handler)
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(profiler=api))

    def worker(args):
        api.tensorboard_trace_handler("test", analyse_flag=True)
        return resume.profiler.layout_profile_focus(tmp_path, "test", args.profile_metric, 16)

    monkeypatch.setattr(resume.bench, "bindoff_worker", worker)
    resume.capture_worker(commands[1][3:])
    handler.assert_called_once_with("test", analyse_flag=False)
    assert api.tensorboard_trace_handler is handler
    assert (tmp_path / "PipeUtilization" / "capture.json").is_file()
