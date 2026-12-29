# SPDX-License-Identifier: Apache-2.0
"""A3 V2 compiler/device gates; no full-model service required."""

import pytest
import torch
import torch_npu

from benchmark_tqbmm_v2 import check_layout_graphs, layout_cases
from diagnose_wkn512r_eager import make_cases, validate
from tools.dsv4_a3_wo.benchmark_tqbmm import dynamic_qbmm_reference, qbmm_reference
from vllm_ascend.ops.triton import transpose_quant_batch_matmul_v2 as v2
from vllm_ascend.ops.triton.transpose_quant_batch_matmul_v2 import (
    WIDE_PERSISTENT,
    WIDE_R_EXPERIMENTS,
    WIDE_R_SPLIT,
    WIDE_R_SUPPLY,
    PreparedDynamicWoAV2,
    PreparedMacroTQBMMV2,
    PreparedTQBMMV2,
    PreparedWKN512R,
    V2Config,
    _pack_macro_weight,
    _pack_nk_panels,
)
from vllm_ascend.utils import AscendDeviceType, get_ascend_device_type

pytestmark = pytest.mark.skipif(
    not torch.npu.is_available() or get_ascend_device_type() != AscendDeviceType.A3,
    reason="Experimental V2 requires A3 and Triton-Ascend",
)


def test_wkn512r_service_dynamic_prefill():
    torch.manual_seed(0)
    weight = torch.randint(-127, 128, (1, 4096, 1024), dtype=torch.int8, device="npu")
    scale = torch.rand((1, 1024), dtype=torch.float32, device="npu")
    plan = PreparedWKN512R(weight, scale)
    for _ in range(2):
        x = torch.randn((8192, 1, 4096), device="npu", dtype=torch.bfloat16)
        expected = dynamic_qbmm_reference(x, weight, scale)
        torch.testing.assert_close(plan(x), expected, atol=0, rtol=0)


@torch.inference_mode()
def test_wkn512r_eager_cases_changed_input():
    torch.manual_seed(0)
    weight = torch.randint(-127, 128, (1, 1024, 4096), dtype=torch.int8, device="npu").transpose(1, 2)
    scale = torch.rand((1, 1024), dtype=torch.float32, device="npu")
    x = torch.randn(PreparedWKN512R.INPUT_SHAPE, device="npu", dtype=torch.bfloat16)
    functions, output = make_cases(v2, dynamic_qbmm_reference, x, weight, weight.contiguous(), scale)
    validate(torch, functions, output)
    x.neg_()
    validate(torch, functions, output)
    with pytest.raises(ValueError, match="one group"):
        dynamic_qbmm_reference(x.expand(-1, 2, -1), weight, scale, single_group_view=True)


def test_v2_native_layout_abcd_graph():
    torch.manual_seed(0)
    t, k, n = 65, 128, 64
    q = torch.randint(-8, 9, (t, 1, k), dtype=torch.int8, device="npu")
    w = torch.randint(-8, 9, (1, n, k), dtype=torch.int8, device="npu").transpose(1, 2)
    sx = torch.ones((t, 1), dtype=torch.float32, device="npu")
    sw = torch.ones((1, n), dtype=torch.float32, device="npu")
    config = V2Config((32, 32, 64), 64, True)
    cases, packed = layout_cases(
        q, w, sx, sw, torch.bfloat16, config, qbmm_reference, torch_npu.npu_quant_matmul, PreparedTQBMMV2
    )
    assert packed.is_contiguous() and w.data_ptr() != packed.data_ptr()
    expected = (q[:, 0].cpu().double() @ w[0].cpu().double()).bfloat16().unsqueeze(1)
    cases["tile_major"] = PreparedMacroTQBMMV2(
        q, packed, sx, sw, block_shape=(32, 32, 64), num_stages=2, tile_major_weight=True
    )
    for function in cases.values():
        torch.testing.assert_close(function().cpu(), expected, atol=0, rtol=0)
    check_layout_graphs(torch, cases, q)


@pytest.mark.parametrize("t,g,k,n", [(128, 1, 4096, 256), (129, 2, 1024, 133)])
def test_macro_l0_pair_exact_and_changed_replay(t, g, k, n):
    _check_macro_panel_replay(t, g, k, n, PreparedMacroTQBMMV2.bind_l0_pair)


@pytest.mark.parametrize("t,g,k,n", [(128, 1, 4096, 256), (129, 2, 1024, 133)])
def test_macro_l0_quad_exact_and_changed_replay(t, g, k, n):
    _check_macro_panel_replay(t, g, k, n, PreparedMacroTQBMMV2.bind_l0_quad)


@pytest.mark.parametrize("t,g,k,n", [(128, 1, 4096, 256), (129, 2, 1024, 133), (129, 1, 3072, 133)])
def test_macro_w_lookahead_exact_and_changed_replay(t, g, k, n):
    _check_macro_panel_replay(t, g, k, n, PreparedMacroTQBMMV2.bind_w_lookahead)


def test_macro_nk_panel_nd_storage():
    # Reproduce the 0731 TP8 binding without a model, a JIT or a graph.
    generator = torch.Generator().manual_seed(42)
    weight = torch.randint(-128, 128, (1, 4096, 1024), dtype=torch.int8, generator=generator, device="cpu")
    tile_major = _pack_macro_weight(weight.npu(), 128)
    nk = _pack_nk_panels(tile_major, 1024)
    assert torch_npu.get_npu_format(nk) in (0, 2)
    assert nk.is_contiguous() and nk.shape == (32, 128, 1024)
    expected = weight.reshape(1, 4, 1024, 8, 128).permute(0, 3, 1, 4, 2)
    torch.testing.assert_close(nk.cpu().reshape(expected.shape), expected, rtol=0, atol=0)


@pytest.mark.parametrize("variant", ["P1", "PK", "K", "N", "KN", "KNG", "KNS", "KNGS"])
@pytest.mark.parametrize("shape", [(128, 1, 4096, 256), (129, 2, 2048, 133)])
def test_macro_structure_exact_replay(variant, shape):
    _check_macro_panel_replay(*shape, lambda plan: plan.bind_structure_probe(variant), raw=variant in ("P1", "PK"))


@pytest.mark.parametrize("variant", ["PA", "PAK", "AN", "AKN"])
@pytest.mark.parametrize("shape", [(128, 1, 4096, 512), (129, 2, 1024, 259)])
def test_macro_asymmetric_exact_replay(variant, shape):
    _check_macro_panel_replay(*shape, lambda plan: plan.bind_structure_probe(variant), raw=variant.startswith("P"))


@pytest.mark.parametrize("variant", ["PWK256", "PWK512", "WKN256", "WKN512"])
@pytest.mark.parametrize("shape", [(128, 1, 4096, 512), (129, 2, 1024, 259)])
def test_macro_wide_direct_exact_replay(variant, shape):
    _check_macro_panel_replay(*shape, lambda plan: plan.bind_structure_probe(variant), raw=variant.startswith("P"))


@pytest.mark.parametrize("variant", WIDE_PERSISTENT)
def test_macro_persistent_wide_exact_replay(variant):
    # 13 x 4 tiles: one full pair per program plus a four-tile drain;
    # both the paired phase and the drain include a padded N panel.
    _check_macro_panel_replay(
        1537, 1, 1024, 771, lambda plan: plan.bind_structure_probe(variant), raw=variant.startswith("P")
    )


@pytest.mark.parametrize("variant", (*WIDE_R_EXPERIMENTS, *WIDE_R_SUPPLY, *WIDE_R_SPLIT))
@torch.inference_mode()
def test_r_experiment_exact_and_changed_replay(variant):
    torch.manual_seed(31)
    t, g, k = PreparedWKN512R.INPUT_SHAPE
    n = PreparedWKN512R.COLUMNS
    q = torch.randint(-127, 128, (t, g, k), dtype=torch.int8, device="npu")
    w = torch.randint(-127, 128, (g, k, n), dtype=torch.int8, device="npu")
    sx = torch.rand(t, g, dtype=torch.float32, device="npu")
    sw = torch.rand(g, n, dtype=torch.float32, device="npu")
    golden = qbmm_reference(q, w, sx, sw, torch.bfloat16).cpu()
    plan = PreparedMacroTQBMMV2(
        q, w, sx, sw, block_shape=(128, 128, 128), num_stages=2, tile_major_weight=True
    )
    run = plan.bind_structure_probe(variant)
    plan.output.fill_(float("nan"))
    torch.testing.assert_close(run().cpu(), golden, atol=0, rtol=0)
    check_layout_graphs(torch, {variant: run}, q, golden_cpu=golden)


@pytest.mark.parametrize("variant", (*WIDE_R_SUPPLY, *WIDE_R_SPLIT))
def test_r_supply_ragged_replay(variant):
    # 13 x 2 tiles, two programs handle a second tile with a partial final row.
    _check_macro_panel_replay(1537, 1, 2048, 259, lambda plan: plan.bind_structure_probe(variant))


@pytest.mark.parametrize("t", [512, 641])
def test_macro_grouped_replay_across_windows(t):
    _check_macro_panel_replay(t, 1, 4096, 133, lambda plan: plan.bind_structure_probe("KNGS"))


def _check_macro_panel_replay(t, g, k, n, bind, raw=False):
    gen = torch.Generator().manual_seed(31)
    x = torch.randint(-128, 128, (t, g, k), dtype=torch.int8, generator=gen)
    w = torch.randint(-128, 128, (g, n, k), dtype=torch.int8, generator=gen)
    sx, sw = torch.rand(t, g, generator=gen), torch.rand(g, n, generator=gen)
    acc = torch.bmm(x.transpose(0, 1).double(), w.transpose(1, 2).double()).transpose(0, 1)
    golden = ((acc.float() * sw[None]) * sx[:, :, None]).bfloat16()
    if raw:
        golden = acc.to(torch.int32)
    q = x.npu()
    plan = PreparedMacroTQBMMV2(
        q,
        w.npu().transpose(1, 2),
        sx.npu(),
        sw.npu(),
        block_shape=(128, 128, 128),
        num_stages=2,
        tile_major_weight=True,
    )
    run = bind(plan)
    torch.testing.assert_close(run().cpu(), golden, rtol=0, atol=0)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        out = run()
    q.zero_()
    graph.replay()
    torch.testing.assert_close(out.cpu(), torch.zeros_like(golden), rtol=0, atol=0)
    q.copy_(x)
    graph.replay()
    torch.testing.assert_close(out.cpu(), golden, rtol=0, atol=0)


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize(
    "shape,bk,tile_major",
    [
        ((128, 1, 4096, 128), 64, False),
        ((131, 2, 129, 133), 64, False),
        ((128, 1, 4096, 256), 128, True),
        ((131, 2, 129, 133), 128, True),
        ((1, 1, 32, 33), 128, True),
    ],
)
def test_macro_exact_bf16_with_offsets_and_tails(shape, packed, bk, tile_major):
    t, g, k, n = shape
    gen = torch.Generator().manual_seed(19)
    x = torch.randint(-128, 128, (t, g, k + 2), dtype=torch.int8, generator=gen)
    w = torch.randint(-128, 128, (g, n, k + 2), dtype=torch.int8, generator=gen)
    sx = torch.rand((t, g), generator=gen)
    sw = torch.rand((g, n), generator=gen)
    # Float64 represents these integer dot products exactly; scale order matches the kernel.
    acc = torch.bmm(x[:, :, 1:-1].transpose(0, 1).double(), w[:, :, 1:-1].transpose(1, 2).double())
    golden = ((acc.transpose(0, 1).float() * sw[None]) * sx[:, :, None]).bfloat16()
    weight = w.npu()[:, :, 1:-1].transpose(1, 2)
    if packed:
        weight = weight.contiguous()
    plan = PreparedMacroTQBMMV2(
        x.npu()[:, :, 1:-1],
        weight,
        sx.npu(),
        sw.npu(),
        block_shape=(128, 128, bk),
        num_stages=2,
        tile_major_weight=tile_major,
    )
    if tile_major:
        weight.zero_()  # The plan must read the independent snapshot, even for one N panel.
    torch.testing.assert_close(plan().cpu(), golden, rtol=0, atol=0)


def _run_plan_to_cpu_with_stages(plan):
    """Diagnostic barriers only; never use this helper for performance timing.

    A faulthandler stack at `plan().cpu()` cannot distinguish dispatch from
    device completion or D2H copy. Flush markers and isolate each boundary.
    Pre-launch synchronization also checks pending uploads independently.
    """
    print("[tqbmm-v2] input-sync.begin", flush=True)
    torch.npu.synchronize()
    print("[tqbmm-v2] input-sync.done", flush=True)
    print("[tqbmm-v2] launch.begin", flush=True)
    output = plan()
    print("[tqbmm-v2] launch.returned", flush=True)
    print("[tqbmm-v2] device-sync.begin", flush=True)
    torch.npu.synchronize()
    print("[tqbmm-v2] device-sync.done", flush=True)
    print("[tqbmm-v2] cpu-copy.begin", flush=True)
    actual = output.cpu()
    print("[tqbmm-v2] cpu-copy.done", flush=True)
    return actual


@pytest.mark.parametrize("prefetch", [False, True])
@pytest.mark.parametrize("panel_k", [64, 128, 256])
@pytest.mark.parametrize("transposed", [False, True])
@pytest.mark.parametrize("span", [(0, 32), (32, 97), (0, 4096), (0, 129), (32, 289)])
def test_v2_integer_golden_and_persistent_tails(prefetch, panel_k, transposed, span):
    _check_integer_golden(67, 65, span, transposed, V2Config((32, 32, 64), panel_k, prefetch, programs=3))


@pytest.mark.parametrize(
    "t,n,k,panel_k,prefetch,programs,stages,transposed",
    [
        # Same data as the reported failure, varying one scheduling axis.
        (67, 65, 4096, 128, False, 3, 2, False),
        (67, 65, 4096, 128, True, 3, 1, False),
        (67, 65, 4096, 128, True, 9, 2, False),  # one tile/program/group
        # Fully tiled wide loads: exercise both weight layouts, not just the boundary path.
        (64, 96, 4096, 128, True, 3, 2, False),
        (64, 96, 4096, 256, True, 3, 2, True),
        (64, 96, 384, 128, True, 3, 2, False),  # unpaired last full panel
        (64, 96, 384, 128, False, 3, 2, True),
    ],
)
def test_v2_schedule_controls(t, n, k, panel_k, prefetch, programs, stages, transposed):
    _check_integer_golden(t, n, (0, k), transposed, V2Config((32, 32, 64), panel_k, prefetch, programs, stages))


def _check_integer_golden(t, n, span, transposed, config):
    g, physical_k = 2, 4096
    torch.manual_seed(0)
    x_cpu = torch.randint(-8, 9, (t, g, physical_k), dtype=torch.int8, device="cpu")
    w_cpu = torch.randint(-8, 9, (g, n, physical_k), dtype=torch.int8, device="cpu")
    start, end = span
    expected = (
        torch.bmm(x_cpu[:, :, start:end].double().transpose(0, 1), w_cpu[:, :, start:end].double().transpose(1, 2))
        .transpose(0, 1)
        .float()
    )
    assert expected.device.type == "cpu"
    print(
        f"[tqbmm-v2] cpu-golden.done span={span} transposed={transposed} config={config}",
        flush=True,
    )
    x = x_cpu.npu()[:, :, start:end]
    weight = w_cpu.npu().transpose(1, 2)[:, start:end, :]
    if not transposed:
        weight = weight.contiguous()
    plan = PreparedTQBMMV2(
        x,
        weight,
        torch.ones(t, g, dtype=torch.float32, device="npu"),
        torch.ones(g, n, dtype=torch.float32, device="npu"),
        output_dtype=torch.float32,
        config=config,
    )
    # Test-only marker; avoid a false pass from a previous output in recycled memory.
    plan.output.fill_(float("nan"))
    actual = _run_plan_to_cpu_with_stages(plan)
    print("[tqbmm-v2] compare.begin", flush=True)
    bad = (actual != expected).nonzero()
    if bad.numel():
        bm, bn, _ = config.block_shape
        tiles = bad.clone()
        tiles[:, 0] //= bm
        tiles[:, 2] //= bn
        unique, counts = torch.unique(tiles, dim=0, return_counts=True)
        first = tuple(bad[0].tolist())
        print(
            f"[tqbmm-v2] first={first} actual={actual[first].item()} expected={expected[first].item()} "
            f"nan_after_write={actual.isnan().sum().item()} "
            f"bad_by_tile(m,g,n)={list(zip(unique.tolist(), counts.tolist()))}",
            flush=True,
        )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    print("[tqbmm-v2] compare.done", flush=True)


@pytest.mark.parametrize("prefetch", [False, True])
def test_v2_dynamic_graph_changed_input(prefetch):
    torch.manual_seed(2)
    x = torch.randn(129, 2, 4096, dtype=torch.bfloat16, device="npu")
    w = torch.randint(-8, 9, (2, 65, 4096), dtype=torch.int8, device="npu").transpose(1, 2)
    sw = torch.rand(2, 65, dtype=torch.float32, device="npu")
    plan = PreparedDynamicWoAV2(w, sw, config=V2Config(prefetch=prefetch))
    first, second = plan(x), plan(x)
    assert first.data_ptr() != second.data_ptr()
    expected = dynamic_qbmm_reference(x, w, sw)
    torch.testing.assert_close(first, expected, rtol=0, atol=0)
    torch.testing.assert_close(second, expected, rtol=0, atol=0)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        captured = plan(x)
    x.mul_(0.5)
    graph.replay()
    torch.npu.synchronize()
    torch.testing.assert_close(captured, dynamic_qbmm_reference(x, w, sw), rtol=0, atol=0)
