# SPDX-License-Identifier: Apache-2.0
"""Native/V2 diagnostic contract, no torch or A3 required."""

import csv
import json
from unittest.mock import MagicMock, Mock

import numpy as np
import pytest

import benchmark_tqbmm_v2 as runner
import profile_tqbmm as profiling


@pytest.mark.parametrize("stale_replay", [None, "zero", "restored"])
def test_layout_graph_checks_both_replays_on_host_and_restores_input(stale_replay):
    torch = MagicMock()
    q = Mock(spec=["cpu", "zero_", "copy_"])
    golden = np.array([0, 7], dtype=np.float32)
    zeros = np.zeros_like(golden)
    ref, captured = (Mock(spec=["cpu"]) for _ in range(2))
    ref.cpu.return_value = golden
    captured.cpu.side_effect = [
        golden if stale_replay == "zero" else zeros,
        zeros if stale_replay == "restored" else golden,
    ]
    cases = {"composition": Mock(side_effect=[ref, None, captured])}  # reference, warmup, capture
    torch.zeros_like.side_effect = np.zeros_like

    def assert_exact(actual, expected, *, rtol, atol):
        assert rtol == atol == 0
        np.testing.assert_array_equal(actual, expected)

    torch.testing.assert_close = assert_exact
    original = np.array([1, 2], dtype=np.int8)
    q.cpu.return_value = original
    if stale_replay:
        with pytest.raises(AssertionError):
            runner.check_layout_graphs(torch, cases, q, original_cpu=original)
        q.cpu.assert_not_called()
    else:
        runner.check_layout_graphs(torch, cases, q)
        q.cpu.assert_called_once_with()
    q.zero_.assert_called_once_with()
    q.copy_.assert_called_once_with(original)
    assert torch.npu.NPUGraph.return_value.replay.call_count == (1 if stale_replay == "zero" else 2)


def test_layout_graph_rejects_zero_reference_before_capture():
    torch = MagicMock()
    ref = Mock(spec=["cpu"])
    ref.cpu.return_value = np.zeros(2, dtype=np.float32)
    with pytest.raises(ValueError, match="nonzero reference"):
        runner.check_layout_graphs(torch, {"composition": lambda: ref}, Mock())
    torch.npu.NPUGraph.assert_not_called()


def test_abcd_only_packs_once_and_passes_shared_views():
    q, w, sx, sw = [MagicMock() for _ in range(4)]
    w.shape = (1, 128, 64)
    w.is_contiguous.return_value = False
    w.stride.return_value = 1
    native, reference, prepare = Mock(), Mock(), Mock()
    cases, packed = runner.layout_cases(q, w, sx, sw, "bf16", "config", reference, native, prepare)
    assert tuple(cases) == runner.LAYOUT_CASES
    for _ in range(2):
        for function in cases.values():
            function()
    assert prepare.call_args_list[0].args == (q, w, sx, sw)
    assert prepare.call_args_list[1].args == (q, packed, sx, sw)
    assert prepare.call_args_list[0].kwargs == prepare.call_args_list[1].kwargs
    reference.assert_called_with(q, w, sx, sw, "bf16")
    native.assert_called_with(q[:, 0], packed[0], sw[0], pertoken_scale=sx[:, 0], output_dtype="bf16")
    native.return_value.unsqueeze.assert_called_with(1)
    w.contiguous.assert_called_once_with()
    w.shape = (2, 128, 64)
    with pytest.raises(ValueError, match="G=1"):
        runner.layout_cases(q, w, sx, sw, "bf16", "config", reference, native, prepare)


def test_profile_worker_preserves_cases_and_separation():
    base = ["--quant-model", ".", "--output", "unused"]
    for extra in ([], ["--layout-abcd"], ["--layout-abcd", "--timing-mode", "graph", "--check-only"]):
        with pytest.raises(SystemExit):
            runner.parse_args([*base, "--profile-metric", "MemoryAccess", *extra])
    args = runner.parse_args(
        [
            *base,
            "--layout-abcd",
            "--timing-mode",
            "graph",
            "--profile-metric",
            "MemoryAccess",
            "--profile-cases",
            "native_prepacked",
            "v2_prepacked",
            "--profile-replays",
            "3",
        ]
    )
    worker = runner.parse_args(runner.worker_command(args, 8192, 1)[3:])
    assert worker.layout_abcd and worker.profile_metric == "MemoryAccess" and worker.profile_replays == 3
    assert worker.profile_cases == ["native_prepacked", "v2_prepacked"]
    assert worker.tokens == [8192] and worker.seeds == [1]


def test_ratio_denominators_are_native_centered():
    ms = dict(zip(runner.LAYOUT_CASES, [2, 1, 8, 4]))
    report = {"T": 8192, "seed": 0, "layout_abcd": {}, "timings": {"graph": {"prequantized": {"median_ms": ms}}}}
    (row,) = runner.layout_comparisons(report)
    assert (row["A_over_B"], row["C_over_D"], row["D_over_B"], row["A_over_C"]) == (2, 2, 4, 0.25)
    packed = list(runner.timing_rows(report))[-1]
    assert packed["time_over_native_prepacked"] == 4 and "speedup_vs_v1" not in packed


def test_macro_is_opt_in_and_forwarded_to_worker():
    base = ["--quant-model", ".", "--output", "unused", "--timing-mode", "graph"]
    macro = ["--macro-tile", "128", "128"]
    profile = ["--profile-metric", "MemoryAccess", "--profile-cases", "v2_macro_prepacked"]
    for invalid in (macro, ["--layout-abcd", *profile], ["--layout-abcd", "--macro-tile", "256", "64"]):
        with pytest.raises(SystemExit):
            runner.parse_args([*base, *invalid])
    args = runner.parse_args([*base, "--layout-abcd", *macro, *profile])
    worker = runner.parse_args(runner.worker_command(args, 8192, 0)[3:])
    assert worker.macro_tile == [128, 128] and worker.profile_cases == ["v2_macro_prepacked"]
    ms = dict(zip(runner.LAYOUT_CASES + runner.MACRO_CASES, [2, 1, 8, 4, 2, 1]))
    report = {"T": 8192, "seed": 0, "layout_abcd": {}, "timings": {"graph": {"prequantized": {"median_ms": ms}}}}
    (row,) = runner.layout_comparisons(report)
    assert (row["A_over_E"], row["C_over_E"], row["D_over_F"], row["F_over_B"]) == (1, 4, 4, 1)


def test_macro_operand_byte_prediction():
    shape = (8192, 1, 4096, 1024)
    small = runner.tile_cost(*shape, 64, 64, 64)
    wide = runner.tile_cost(*shape, 128, 128, 64)
    assert small["input_bytes"] == 1024 * 2**20
    assert wide["x_bytes"] == wide["w_bytes"] == 256 * 2**20
    assert wide["logical_dots"] == 32768 and wide["acc_bytes_per_tile"] == 64 * 1024


@pytest.mark.parametrize("bk,dots", [(256, 4096), (512, 2048)])
def test_wide_direct_cases_and_source_cost(bk, dots):
    assert f"PWK{bk}" in runner.RAW_CASES
    assert f"WKN{bk}-on" in runner.STRUCTURE_CASES and f"WKN{bk}-on" not in runner.RAW_CASES
    cost = runner.tile_cost(8192, 1, 4096, 1024, 128, 256, bk)
    assert cost["tiles"] == 256 and cost["logical_dots"] == dots
    assert cost["x_bytes"] == 128 * 2**20 and cost["w_bytes"] == 256 * 2**20
    assert cost["acc_bytes_per_tile"] == 128 * 1024


def test_tile_major_is_opt_in_and_compares_against_same_macro():
    base = ["--quant-model", ".", "--output", "unused", "--layout-abcd", "--timing-mode", "graph"]
    macro = ["--macro-tile", "128", "128"]
    profile = ["--profile-metric", "PipeUtilization", "--profile-cases", runner.TILE_MAJOR_CASE]
    for extra in (["--tile-major-weight"], [*macro, *profile]):
        with pytest.raises(SystemExit):
            runner.parse_args([*base, *extra])
    args = runner.parse_args([*base, *macro, "--tile-major-weight", *profile])
    worker = runner.parse_args(runner.worker_command(args, 8192, 0)[3:])
    assert worker.tile_major_weight and worker.profile_cases == [runner.TILE_MAJOR_CASE]
    ms = dict(zip((*runner.LAYOUT_CASES, *runner.MACRO_CASES, runner.TILE_MAJOR_CASE), [8, 1, 9, 4, 6, 4, 2]))
    report = {"T": 8192, "seed": 0, "layout_abcd": {}, "timings": {"graph": {"prequantized": {"median_ms": ms}}}}
    (row,) = runner.layout_comparisons(report)
    assert (row["G_tile_major_ms"], row["F_over_G"], row["A_over_G"]) == (2, 2, 4)


def test_l0_panel_ab_cases_flags_and_ratios():
    base = ["--quant-model", ".", "--output", "unused", "--timing-mode", "graph"]
    mode = ["--l0-panel-ab"]
    profile = ["--profile-metric", "PipeUtilization", "--profile-cases", runner.TILE_MAJOR_CASE, runner.L0_PAIR_CASE]
    for invalid in (
        profile,
        [*mode, "--layout-abcd"],
        [*mode, "--num-stages", "1"],
        [*mode, "--block-shape", "64", "64", "128"],
        [*mode, "--profile-metric", "MemoryAccess", "--profile-cases", "v2"],
    ):
        with pytest.raises(SystemExit):
            runner.parse_args([*base, *invalid])
    args = runner.parse_args([*base, *mode, *profile])
    command = runner.worker_command(args, 8192, 0)
    assert "--block-shape" not in command and "--programs" not in command
    worker = runner.parse_args(command[3:])
    assert worker.l0_panel_ab and worker.layout_abcd and worker.tile_major_weight
    assert worker.profile_cases == [runner.TILE_MAJOR_CASE, runner.L0_PAIR_CASE]
    ms = dict(zip(runner.L0_AB_CASES, [4, 2, 8, 5]))
    report = {"T": 8192, "seed": 0, "layout_abcd": {}, "timings": {"graph": {"prequantized": {"median_ms": ms}}}}
    (row,) = runner.layout_comparisons(report)
    assert (row["G_over_H"], row["A_over_H"], row["H_over_B"]) == (8 / 5, 4 / 5, 5 / 2)
    assert "I_ms" not in row and "--l0-quad" not in command
    shape = (8192, 1, 4096, 1024)
    g, h = (runner.tile_cost(*shape, 128, 128, bk) for bk in (128, 512))
    assert g["tiles"] == h["tiles"] and g["logical_dots"] == h["logical_dots"] * 4
    assert g["input_bytes"] == h["input_bytes"]


def test_l0_quad_is_opt_in_for_workers_pmu_and_csv():
    base = ["--quant-model", ".", "--output", "unused", "--timing-mode", "graph"]
    profile = ["--profile-metric", "PipeUtilization", "--profile-cases", runner.L0_PAIR_CASE, runner.L0_QUAD_CASE]
    for invalid in (["--l0-quad"], ["--l0-panel-ab", *profile]):
        with pytest.raises(SystemExit):
            runner.parse_args([*base, *invalid])
    args = runner.parse_args([*base, "--l0-panel-ab", "--l0-quad", *profile])
    worker = runner.parse_args(runner.worker_command(args, 8192, 0)[3:])
    assert worker.l0_quad and worker.l0_panel_ab and worker.tile_major_weight
    assert worker.profile_cases == [runner.L0_PAIR_CASE, runner.L0_QUAD_CASE]
    ms = dict(zip((*runner.L0_AB_CASES, runner.L0_QUAD_CASE), [4, 2, 8, 5, 3]))
    report = {"T": 8192, "seed": 0, "layout_abcd": {}, "timings": {"graph": {"prequantized": {"median_ms": ms}}}}
    (row,) = runner.layout_comparisons(report)
    assert (row["I_ms"], row["H_over_I"], row["A_over_I"], row["I_over_B"]) == (3, 5 / 3, 4 / 3, 3 / 2)
    h, i = (runner.tile_cost(8192, 1, 4096, 1024, 128, 128, bk) for bk in (512, 1024))
    assert h["input_bytes"] == i["input_bytes"] and h["tiles"] == i["tiles"]
    assert h["logical_dots"] == 2 * i["logical_dots"] == 8 * h["tiles"]
    assert i["int8_operand_bytes_per_k_step"] == h["int8_operand_bytes_per_k_step"] * 2


def test_w_lookahead_requires_i_and_reports_paired_ratios():
    base = ["--quant-model", ".", "--output", "unused", "--timing-mode", "graph", "--l0-panel-ab"]
    with pytest.raises(SystemExit):
        runner.parse_args([*base, "--w-lookahead"])
    args = runner.parse_args([*base, "--l0-quad", "--w-lookahead", "--macro-bind-off"])
    parsed = runner.parse_args(runner.worker_command(args, 8192, 0)[3:])
    assert parsed.w_lookahead and parsed.macro_bind_off
    ms = dict(zip((*runner.L0_AB_CASES, runner.L0_QUAD_CASE, runner.W_LOOKAHEAD_CASE), [4, 2, 8, 5, 3, 2]))
    report = {"T": 8192, "seed": 0, "layout_abcd": {}, "timings": {"graph": {"prequantized": {"median_ms": ms}}}}
    (row,) = runner.layout_comparisons(report)
    assert (row["J_ms"], row["I_over_J"], row["A_over_J"], row["J_over_B"]) == (2, 1.5, 2, 1)


def test_bindoff_only_rewrites_macro_worker_invocations(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(runner.subprocess, "run", lambda cmd: seen.append(cmd))
    original = "--enable-auto-bind-sub-block=True"

    def fake_worker(args):
        for name in ("other", "_transpose_quant_batch_matmul_v2_kernel_macro"):
            ir = tmp_path / f"{name}.mlir"
            ir.write_text(name, encoding="utf-8")
            runner.subprocess.run(["bishengir-compile", str(ir), original])
        return {}

    monkeypatch.setattr(runner, "worker", fake_worker)
    args = runner.parse_args(["--quant-model", ".", "--output", str(tmp_path)])
    report = runner.bindoff_worker(args)
    assert seen[0][-1] == original and seen[1][-1] == "--enable-auto-bind-sub-block=False"
    assert report["macro_bindoff_compiles"] == seen[1:]


def test_r_sweep_expands_to_isolated_workers(tmp_path, capsys):
    common = ["--output", str(tmp_path / "out"), "--quant-model", ".", "--timing-mode", "graph"]
    runner.main([*common, "--r-sweep", "--dry-run"])
    commands = json.loads(capsys.readouterr().out)["commands"]
    workers = [runner.parse_args(command[3:]) for command in commands]
    assert len(workers) == 16
    assert [(w.structure_cases, w.seeds) for w in workers] == [
        ([name], [seed]) for name in runner.R_SWEEP for seed in (0, 1)
    ]
    assert all(w.tokens == [8192] and w.macro_bind_off and w.timing_mode == "graph" for w in workers)
    assert runner.parse_args(common).tokens == [1024, 8192]
    for options in (
        ["--r-sweep", "--tokens", "7680"],
        ["--r-sweep", "--structure-cases", "K"],
        ["--profile-targets", "WKN512RSU4-on", "--profile-metric", "MemoryAccess", "--tokens", "8448"],
    ):
        with pytest.raises(SystemExit):
            runner.parse_args([*common, *options])


def test_supply_sweep_isolated_workers_and_profile_targets(tmp_path, capsys):
    args = ["--output", str(tmp_path / "out"), "--quant-model", ".", "--r-supply", "--timing-mode", "graph"]
    runner.main([*args, "--dry-run"])
    workers = [runner.parse_args(c[3:]) for c in json.loads(capsys.readouterr().out)["commands"]]
    cases = ["WKN512R-on", "WKN512RW-on", "WKN512RWL-on", "WKN512RA-on", "WKN512RAW-on", "WKN512RA512-on"]
    assert [(w.structure_cases, w.tokens, w.seeds) for w in workers] == [
        ([name], [8192], [seed]) for name in cases for seed in (0, 1)
    ]
    assert all(w.worker and w.macro_bind_off and w.l0_panel_ab for w in workers)
    profile = runner.parse_args([*args, "--tokens", "7680", "8192", "--profile-metric", "PipeUtilization"])
    assert profile.structure_cases == ["B", "I", *cases] and profile.tokens == [7680, 8192]
    for extra in (["--r-sweep"], ["--r-lookahead"], ["--structure-cases", "K"], ["--profile-targets", "B"]):
        with pytest.raises(SystemExit):
            runner.parse_args([*args, *extra])


def test_r_lookahead_sweep(tmp_path, capsys):
    runner.main(["--output", str(tmp_path), "--quant-model", ".", "--r-lookahead", "--dry-run"])
    workers = [runner.parse_args(c[3:]) for c in json.loads(capsys.readouterr().out)["commands"]]
    cases = ("WKN512R-on", "WKN512RWL-MBoff-on", "WKN512RWL2-on", "WKN512RWL2-MBoff-on")
    assert [(w.structure_cases, w.tokens, w.seeds) for w in workers] == [
        ([name], [8192], [seed]) for name in cases for seed in (0, 1)
    ]
    assert all(w.worker and w.num_stages == 2 for w in workers)


def test_r_split_sweep_and_profile(tmp_path, capsys):
    args = ["--output", str(tmp_path), "--quant-model", ".", "--r-split", "--timing-mode", "graph"]
    runner.main([*args, "--dry-run"])
    workers = [runner.parse_args(c[3:]) for c in json.loads(capsys.readouterr().out)["commands"]]
    cases = [
        "WKN512R-on", "WKN512RA512-on", "WKN512RN64-on", "WKN512RAN64-on", "WKN512RK64-on", "WKN512RAK64-on",
    ]
    assert [(w.structure_cases, w.tokens, w.seeds) for w in workers] == [
        ([name], [8192], [seed]) for name in cases for seed in (0, 1)
    ]
    assert runner.parse_args([*args, "--profile-metric", "MemoryAccess"]).structure_cases == ["B", "I", *cases]
    with pytest.raises(SystemExit):
        runner.parse_args([*args, "--r-lookahead"])


def test_r_sync_isolated_workers_and_profile(tmp_path, capsys):
    base = ["--output", str(tmp_path), "--quant-model", ".", "--timing-mode", "graph", "--dump-sync-ir"]
    runner.main([*base, "--r-sync", "--dry-run"])
    workers = [runner.parse_args(c[3:]) for c in json.loads(capsys.readouterr().out)["commands"]]
    cases = ["WKN512R-on", "WKN512R-S1-on", "WKN512R-S2-on", "WKN512R-S3-on"]
    assert [(w.structure_cases, w.tokens, w.seeds) for w in workers] == [
        ([name], [8192], [seed]) for name in cases for seed in (0, 1)
    ]
    assert all(w.dump_sync_ir and w.macro_bind_off and w.num_stages == 2 for w in workers)
    args = runner.parse_args([*base, "--r-sync", "--profile-metric", "PipeUtilization"])
    assert args.structure_cases == ["B", "I", *cases]
    for case in args.structure_cases:
        worker = runner.parse_args(runner.worker_command(args, 8192, 0, case)[3:])
        assert worker.dump_sync_ir == (case in cases)
    for extra in ([], ["--structure-cases", "PK"], ["--r-sync", "--r-supply"], ["--r-sync", "--worker"]):
        with pytest.raises(SystemExit):
            runner.parse_args([*base, *extra])


@pytest.mark.parametrize("case,intra,cross", [
    ("WKN512R-on", "default", "default"),
    ("WKN512R-S1-on", "False", "True"),
    ("WKN512R-S2-on", "False", "False"),
    ("WKN512R-S3-on", "True", "False"),
])
def test_r_sync_real_command_and_event_capture(tmp_path, monkeypatch, case, intra, cross):
    args = runner.parse_args([
        "--output", str(tmp_path), "--quant-model", ".", "--structure-cases", case,
        "--worker", "--tokens", "8192", "--seeds", "0", "--dump-sync-ir",
    ])
    sync_pass = "hivm-inject-sync" if intra == "False" else "hivm-graph-sync-solver"
    dump = (
        f"// -----// IR Dump After Sync ({sync_pass}) //----- //\n"
        "func.func @test_mix_aic() {\n"
        "  %c = arith.constant -1 : i64\n"
        "  %c0 = arith.constant 0 : i64\n"
        "  %c1 = arith.constant 1 : i64\n"
        "  hivm.hir.mmadL1 sync_related_args(%a, %b, %f, %g, %k, %c0, %c1)\n"
        "  hivm.hir.mmadL1 sync_related_args(%a, %b, %f, %g, %k, %c, %c)\n}\n"
        "func.func @another() {\n"
        "  hivm.hir.mmadL1 sync_related_args(%a, %b, %f, %g, %k, %c, %c)\n}\n"
    )
    compile_run = Mock(return_value=runner.subprocess.CompletedProcess([], 0, stdout=b"", stderr=dump.encode()))
    monkeypatch.setattr(runner.subprocess, "run", compile_run)
    ir = tmp_path / "kernel.mlir"

    def fake_worker(args):
        for suffix in ("", "_probe_persistent"):
            ir.write_text("_transpose_quant_batch_matmul_v2_kernel_macro" + suffix, encoding="utf-8")
            runner.subprocess.run(args=["bishengir-compile", str(ir), "--enable-auto-bind-sub-block=True"])
        return {}

    monkeypatch.setattr(runner, "worker", fake_worker)
    report = runner.bindoff_worker(args)
    control, probe = report["structure_compiles"]
    assert control == ["bishengir-compile", str(ir), "--enable-auto-bind-sub-block=False"]
    assert probe == compile_run.call_args.kwargs["args"]
    assert "--enable-auto-bind-sub-block=True" in probe
    assert f"--bishengir-print-ir-after={sync_pass}" in probe
    assert [arg for arg in probe if arg.startswith(runner.R_SYNC_FLAGS)] == (
        [] if intra == "default" else [f"{runner.R_SYNC_FLAGS[1]}={cross}", f"{runner.R_SYNC_FLAGS[0]}={intra}"]
    )
    info, = report["sync_ir"]
    assert (info["intra_gss"], info["cross_gss"], info["observed_pass"]) == (intra, cross, sync_pass)
    assert info["event_pairs"] == "0/1;-1/-1;%c/%c" and info["mmad_sites"] == 3
    path = tmp_path / info["dump"]
    assert path.read_text(encoding="utf-8").strip() == dump.strip()
    assert json.loads(path.with_suffix(".json").read_text())["command"] == probe


def test_sync_solver_overrides_are_local_and_unambiguous():
    name = "_transpose_quant_batch_matmul_v2_kernel_macro_probe_persistent"
    flags = [f"{flag}=True" for flag in runner.R_SYNC_FLAGS]
    cmd = ["bishengir-compile", *flags, "--enable-auto-multi-buffer=True"]
    assert runner.r_sync_command(cmd, "WKN512R-on", name, False) == cmd
    result = runner.r_sync_command(cmd, "WKN512R-S2-on", name, False)
    assert not set(flags).intersection(result)
    assert all(result.count(f"{flag}=False") == 1 for flag in runner.R_SYNC_FLAGS)
    assert result[-1] == cmd[-1]
    with pytest.raises(RuntimeError, match="ambiguous"):
        runner.r_sync_command([*cmd, flags[0]], "WKN512R-S1-on", name, False)
    with pytest.raises(RuntimeError, match="persistent"):
        runner.r_sync_command(cmd, "WKN512R-S1-on", "unrelated", False)


def test_r_sync_summary_pairs_seed_and_mode_and_retains_missing_baseline(tmp_path, monkeypatch):
    out = tmp_path / "sweep"

    def run(command, *unused):
        args = runner.parse_args(command[3:])
        case, = args.structure_cases
        seed, = args.seeds
        if case == "WKN512R-on" and seed == 1:
            raise runner.WorkerFailure("failed baseline", "worker_error")
        timings = {}
        for mode, r in (("graph", 0.62), ("eager", 0.70)):
            times = {"composition": 0.67, "native_prepacked": 0.58, runner.L0_QUAD_CASE: 0.98}
            times[case] = r if case == "WKN512R-on" else 0.60
            timings[mode] = {"prequantized": {"median_ms": times}}
        return {
            "T": 8192, "seed": seed, "timings": timings,
            "layout_abcd": {"target": case, "probe": case, "probe_dtype": "bfloat16"},
            "sync_ir": [{"probe": case, "seed": seed, "event_pairs": "0/1"}],
        }

    monkeypatch.setattr(runner, "run_worker", run)
    with pytest.raises(SystemExit, match="Some structure probes failed"):
        runner.main(["--output", str(out), "--quant-model", ".", "--r-sync", "--dump-sync-ir"])
    with (out / "layout_comparison.csv").open(encoding="utf-8") as handle:
        rows = [row for row in csv.DictReader(handle) if row["probe"] == "WKN512R-S1-on"]
    assert len(rows) == 4
    for row in rows:
        if row["seed"] == "1":
            assert not row["R_ms"] and not row["R_over_probe"] and not row["probe_minus_R_us"]
        else:
            r = 0.62 if row["mode"] == "graph" else 0.70
            assert float(row["R_over_probe"]) == pytest.approx(r / 0.60)
            assert float(row["probe_minus_R_us"]) == pytest.approx((0.60 - r) * 1000)
    with (out / "sync_ir.csv").open(encoding="utf-8") as handle:
        assert len(list(csv.DictReader(handle))) == 7


@pytest.mark.parametrize("ak", [512, 1024])
@pytest.mark.parametrize("wn,wk", [(128, 512), (256, 256)])
def test_r_split_source_cost(ak, wn, wk):
    cost = runner.supply_cost(8192, 1, 4096, 1024, (128, 256, 512), {"AK": ak, "WN": wn, "WK": wk})
    assert cost["w_loads_per_tile"] == 16 and cost["w_panel_bytes"] == 64 * 1024
    assert cost["x_loads_per_tile"] == 4096 // ak
    assert cost["source_dot_shape"] == (128, wn, 512)
    assert cost["logical_dots"] == 256 * (16 if wn == 128 else 8)
    assert cost["input_bytes"] == 384 * 1024**2


@pytest.mark.parametrize("flags", [[], ["--enable-auto-multi-buffer=True"] * 2])
def test_r_lookahead_requires_unambiguous_compiler_flag(tmp_path, monkeypatch, flags):
    args = runner.parse_args(
        ["--output", str(tmp_path), "--quant-model", ".", "--structure-cases", "WKN512RWL-MBoff-on"]
    )
    ir = tmp_path / "kernel.mlir"
    ir.write_text("_transpose_quant_batch_matmul_v2_kernel_macro_probe_r_supply", encoding="utf-8")

    def fake_worker(args):
        runner.subprocess.run(["bishengir-compile", str(ir), *flags, "--enable-auto-bind-sub-block=True"])

    monkeypatch.setattr(runner, "worker", fake_worker)
    with pytest.raises(RuntimeError, match="exactly one auto-multi-buffer"):
        runner.bindoff_worker(args)


@pytest.mark.parametrize("ak,bk", [(512, 512), (1024, 256), (1024, 512)])
def test_supply_source_panel_counts(ak, bk):
    cost = runner.supply_cost(8192, 1, 4096, 1024, (128, 256, bk), {"AK": ak})
    assert cost["x_loads_per_tile"] == 4096 // ak and cost["w_loads_per_tile"] == 4096 // bk
    assert cost["dots_per_x_panel"] == ak // bk
    assert cost["x_panel_bytes"] * cost["x_loads_per_tile"] == 128 * 4096
    assert cost["w_panel_bytes"] * cost["w_loads_per_tile"] == 256 * 4096
    assert cost["input_bytes"] == 384 * 2**20


def test_supply_timeout_keeps_baseline_csv(tmp_path, monkeypatch):
    out = tmp_path / "supply"

    def run(command, *unused):
        case = command[command.index("--structure-cases") + 1]
        if case != "WKN512R-on":
            raise runner.WorkerFailure("supply timeout", "timeout")
        times = {"composition": 0.67, "native_prepacked": 0.58, runner.L0_QUAD_CASE: 0.98, case: 0.62}
        return {
            "T": 8192, "seed": 0, "timings": {"graph": {"prequantized": {"median_ms": times}}},
            "layout_abcd": {"target": case, "probe": case, "probe_dtype": "bfloat16"},
        }

    monkeypatch.setattr(runner, "run_worker", run)
    with pytest.raises(runner.WorkerFailure, match="supply timeout"):
        runner.main(["--quant-model", ".", "--output", str(out), "--r-supply", "--seeds", "0"])
    with (out / "layout_comparison.csv").open(encoding="utf-8") as handle:
        row, = csv.DictReader(handle)
    assert row["probe"] == "WKN512R-on" and float(row["probe_minus_B_us"]) == pytest.approx(40)


@pytest.mark.parametrize("case", runner.STRUCTURE_CASES)
def test_structure_isolates_auto_binding_and_raw_metrics(tmp_path, monkeypatch, case):
    args = runner.parse_args(["--output", str(tmp_path), "--quant-model", ".", "--structure-cases", "P1", "N-on"])
    worker = runner.parse_args(runner.worker_command(args, 8192, 0, case)[3:])
    assert worker.structure_cases == [case] and worker.macro_bind_off and worker.l0_panel_ab
    actual = []
    monkeypatch.setattr(runner.subprocess, "run", actual.append)

    def fake_worker(args):
        probe_suffix = "_probe_r_supply" if case in runner.R_LOOKAHEAD_CASES else "_probe"
        if case in runner.R_SYNC_CASES:
            probe_suffix = "_probe_persistent"
        for suffix in ([""] if case == "P0" else ["", probe_suffix]):
            ir = tmp_path / "kernel.mlir"
            ir.write_text("_transpose_quant_batch_matmul_v2_kernel_macro" + suffix, encoding="utf-8")
            runner.subprocess.run(["bishengir-compile", str(ir), "--enable-auto-multi-buffer=True",
                                   "--enable-auto-bind-sub-block=True"])
        return {}

    monkeypatch.setattr(runner, "worker", fake_worker)
    calls = runner.bindoff_worker(worker)["structure_compiles"]
    assert calls == actual
    assert calls[0][-2] == "--enable-auto-multi-buffer=True"
    assert calls[-1][-2] == f"--enable-auto-multi-buffer={'-MBoff-' not in case}"
    assert calls[0][-1].endswith("=False")
    assert calls[-1][-1].endswith("=True") == case.endswith("-on")
    raw = case in runner.RAW_CASES
    values = {"composition": 4, "native_prepacked": 2, runner.L0_QUAD_CASE: 6}
    domains = {"prequantized": {"median_ms": values}}
    if raw:
        domains["raw_int32"] = {"median_ms": {case: 3}}
    else:
        values[case] = 3
    report = {"T": 8192, "seed": 0, "timings": {"graph": domains},
              "layout_abcd": {"target": case, "probe": case, "probe_dtype": "int32" if raw else "bfloat16"}}
    row, = runner.layout_comparisons(report)
    assert row["I_over_probe"] == (None if raw else 2)
    assert row["probe_over_B"] == (None if raw else 1.5)
    assert row["probe_minus_B_us"] == (None if raw else 1000)
    assert list(runner.timing_rows(report))[-1]["speedup_vs_composition"] == (None if raw else 4 / 3)


def test_structure_keeps_successful_cases_if_compiler_fails(tmp_path, monkeypatch):
    out = tmp_path / "results"

    def run(command, *unused):
        case = command[command.index("--structure-cases") + 1]
        if case == "N-on":
            raise runner.WorkerFailure("compiler crashed", "worker_error")
        return {"T": 8192, "seed": 0, "timings": {}, "layout_abcd": {"probe": case}}

    monkeypatch.setattr(runner, "run_worker", run)
    with pytest.raises(SystemExit, match="Some structure probes failed"):
        runner.main(["--quant-model", str(tmp_path), "--output", str(out), "--tokens", "8192", "--seeds", "0",
                     "--structure-cases", "N-on", "K"])
    result = runner.json.loads((out / "results.json").read_text())
    assert result["run_status"] == "partial_failure"
    assert len(result["reports"]) == len(result["failures"]) == 1


def test_focus_prefers_observed_pmu_only_counts_one_export(tmp_path):
    kernel = "_transpose_quant_batch_matmul_v2_kernel"
    (tmp_path / "kernel_details.csv").write_text(f"Name,Duration(us),aic_icache_miss_rate\n{kernel},12,0.1\n")
    (tmp_path / "op_summary_1.csv").write_text(
        f"Op Name,Task Duration(us),aic_read_main_memory_datas(KB)\n{kernel},12,2048\n{kernel},14,N/A\n"
    )
    focus = profiling.layout_profile_focus(tmp_path, "v2_prepacked", "MemoryAccess", 2)
    assert focus["matched_matmul_tasks"] == focus["observed_tasks"] == 2
    assert focus["sum_device_task_us_per_logical_call"] == 13
    assert focus["operators"][0]["family"] == "triton_tqbmm"
    assert focus["requested_fields_on_matmul"] == ["aic_read_main_memory_datas(KB)"]
    (counter,) = focus["operators"][0]["counter_call_means"].values()
    assert counter == {"mean": 2048, "covered_calls": 1}
    assert profiling.layout_profile_focus(tmp_path, "v2_prepacked", "L2Cache", 2)["counter_status"] == "not_observed"


def test_exact_profile_targets_isolate_workers_and_allow_retries(tmp_path, capsys):
    base = ["--quant-model", ".", "--output", str(tmp_path / "unused"), "--tokens", "8192", "--seeds", "0"]
    targets = ["--profile-targets", "KN-on", "PK", "I", "I"]
    options = ["--timing-mode", "graph", "--profile-metric", "PipeUtilization"]
    for extra in ([], [*options, "--structure-cases", "P0"], [*options, "--worker"]):
        with pytest.raises(SystemExit):
            runner.parse_args([*base, *targets, *extra])
    runner.main([*base, *targets, *options, "--dry-run"])
    commands = runner.json.loads(capsys.readouterr().out)["commands"]
    workers = [runner.parse_args(command[3:]) for command in commands]
    assert [worker.structure_cases for worker in workers] == [["KN-on"], ["PK"], ["I"]]
    assert all(worker.worker and worker.macro_bind_off for worker in workers)
    assert not (tmp_path / "unused").exists()


@pytest.mark.parametrize("target", [*runner.PROFILE_CONTROLS, *runner.STRUCTURE_CASES])
def test_isolated_profile_needs_only_its_own_compile(tmp_path, monkeypatch, target):
    args = runner.parse_args([
        "--worker", "--quant-model", ".", "--output", str(tmp_path), "--tokens", "8192", "--seeds", "0",
        "--profile-targets", target, "--timing-mode", "graph", "--profile-metric", "MemoryAccess",
    ])
    monkeypatch.setattr(runner.subprocess, "run", lambda cmd: None)

    def fake_worker(args):
        if target not in ("B", "P0"):
            ir = tmp_path / "kernel.mlir"
            suffix = "" if target == "I" else "_probe"
            if target in ("PA", "PAK", "AN-on", "AKN-on"):
                suffix += "_asymmetric"
            elif target in (*runner.R_SUPPLY_CASES, *runner.R_LOOKAHEAD_CASES):
                suffix += "_r_supply"
            elif target in runner.R_SPLIT_CASES:
                suffix += "_r_split"
            elif target.startswith(("PWK512", "WKN512")) and target not in ("PWK512", "WKN512-on"):
                suffix += "_persistent"
            ir.write_text("_transpose_quant_batch_matmul_v2_kernel_macro" + suffix, encoding="utf-8")
            runner.subprocess.run(["bishengir-compile", str(ir), "--enable-auto-multi-buffer=True",
                                   "--enable-auto-bind-sub-block=True"])
        return {}

    monkeypatch.setattr(runner, "worker", fake_worker)
    calls = runner.bindoff_worker(args)["structure_compiles"]
    if target in ("B", "P0"):
        assert not calls
    else:
        assert len(calls) == 1 and calls[0][-1].endswith("=True") == target.endswith("-on")


def test_profile_timeout_retains_completed_csv_and_failing_target(tmp_path, monkeypatch):
    out = tmp_path / "pmu"

    def run(command, *unused):
        case = runner.parse_args(command[3:]).structure_cases[0]
        if case == "I":
            assert (out / "profile_summary.csv").is_file()
            raise runner.WorkerFailure("timed out", "timeout")
        assert case == "B"
        (tmp_path / "kernel_details.csv").write_text("Name,Duration(us),aic_mac_ratio\nQuantBatchMatmulV3,12,0.4\n")
        focus = profiling.layout_profile_focus(tmp_path, "native_prepacked", "PipeUtilization", 1)
        return {
            "T": 8192, "seed": 0, "timings": {}, "profiles": {"native_prepacked": focus},
            "layout_abcd": {"probe": "B", "target": "native_prepacked", "probe_dtype": "bfloat16"},
        }

    monkeypatch.setattr(runner, "run_worker", run)
    with pytest.raises(runner.WorkerFailure, match="timed out"):
        runner.main([
            "--quant-model", str(tmp_path), "--output", str(out), "--tokens", "8192", "--seeds", "0",
            "--structure-cases", "PK", "P0", "--profile-metric", "PipeUtilization", "--timing-mode", "graph",
        ])
    manifest = runner.json.loads((out / "results.json").read_text())
    assert len(manifest["commands"]) == 4 and manifest["run_status"] == "failed"
    assert manifest["failures"][0]["probe"] == "I"
    assert manifest["failures"][0]["kind"] == "timeout"
    assert len(manifest["reports"]) == 1
    with (out / "profile_summary.csv").open(newline="", encoding="utf-8") as handle:
        row, = csv.DictReader(handle)
    assert row["case"] == "B" and row["matmul_us"] == "12.0"


def test_pk_profile_summary_separates_controls_and_partial_counters(tmp_path, monkeypatch):
    out = tmp_path / "profile"
    target = "v2_probe_PK"

    def run(command, *unused):
        args = runner.parse_args(command[3:])
        probe, = args.structure_cases
        assert args.profile_metric == "PipeUtilization"
        assert args.profile_replays == 2 and args.graph_batch_size == 1
        case = {"B": "native_prepacked", "I": runner.L0_QUAD_CASE, "PK": target}[probe]
        directory = tmp_path / case
        directory.mkdir()
        name = "QuantBatchMatmulV3" if case == "native_prepacked" else "_transpose_quant_batch_matmul_v2_kernel"
        counter = "aic_mac_ratio" if case == "native_prepacked" else "aic_mte2_ratio"
        rows = f"{name},10,0.5\n"
        if case != runner.L0_QUAD_CASE:
            rows += f"{name},12,{'N/A' if case == target else '0.3'}\n"
        (directory / "kernel_details.csv").write_text(f"Name,Duration(us),{counter}\n{rows}")
        profiles = {case: profiling.layout_profile_focus(directory, case, args.profile_metric, 2)}
        return {
            "T": 8192, "seed": 0, "timings": {}, "profiles": profiles,
            "layout_abcd": {"probe": probe, "target": case, "probe_dtype": "int32" if probe == "PK" else "bfloat16"},
        }

    monkeypatch.setattr(runner, "run_worker", run)
    runner.main([
        "--quant-model", str(tmp_path), "--output", str(out), "--tokens", "8192", "--seeds", "0",
        "--structure-cases", "PK", "--timing-mode", "graph", "--profile-metric", "PipeUtilization",
        "--profile-replays", "2", "--graph-batch-size", "1",
    ])
    with (out / "profile_summary.csv").open(newline="", encoding="utf-8") as handle:
        b, i, pk = csv.DictReader(handle)
    assert [row["case"] for row in (b, i, pk)] == ["B", "I", "PK"]
    assert b["dtype"] == i["dtype"] == "bfloat16" and pk["dtype"] == "int32"
    assert b["status"] == "observed" and b["aic_mac_ratio"] == "0.4"
    assert i["status"] == "check_tasks" and not i["matmul_us"]
    assert pk["status"] == "partial_coverage" and not pk["aic_mte2_ratio"] and pk["matmul_us"] == "11.0"
    assert not (out / "layout_comparison.csv").exists()


def test_focus_empty_capture_fails(tmp_path):
    with pytest.raises(RuntimeError, match="No kernel_details"):
        profiling.layout_profile_focus(tmp_path, "composition", "PipeUtilization", 4)
