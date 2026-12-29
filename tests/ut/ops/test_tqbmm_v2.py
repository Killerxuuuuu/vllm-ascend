# SPDX-License-Identifier: Apache-2.0
"""CPU source interpreter/host contracts only; not an A3 compiler test."""

import ast
import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from diagnose_wkn512r_eager import bind_reuse_cases
from tests.ut.ops import test_tqbmm_prepared_host as host_stubs
from tests.ut.ops.test_tqbmm_indexing import Array, Language, Pointer

ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "vllm_ascend/ops/triton/transpose_quant_batch_matmul_v2.py"


@pytest.fixture
def host(monkeypatch):
    return host_stubs.host.__wrapped__(monkeypatch)


class V2Language(Language):
    int8 = np.int8

    @staticmethod
    def insert_slice(full, sub, offsets, sizes, strides):
        assert strides == (1, 1) and sub.shape == sizes
        result = full.copy()
        result[tuple(slice(start, start + size) for start, size in zip(offsets, sizes))] = sub
        return result

    @staticmethod
    def static_assert(condition):
        assert condition

    @staticmethod
    def cdiv(x, y):
        # Match tl.cdiv's tensor return, not Python integer division. A plain
        # int result here previously hid the device static_range compile bug.
        return np.asarray((x + y - 1) // y, dtype=np.int32).view(Array)

    @staticmethod
    def static_range(*bounds):
        if any(type(value) is not int for value in bounds):
            raise TypeError("static_range requires compile-time integers, not Tensor scalars")
        return range(*bounds)

    @staticmethod
    def extract_slice(array, offsets, sizes, strides):
        assert strides == (1, 1)
        return array[tuple(slice(start, start + size) for start, size in zip(offsets, sizes))]


def test_static_range_rejects_tensor_cdiv_result():
    language = V2Language(0, 0)
    with pytest.raises(TypeError, match="compile-time integers"):
        language.static_range(language.cdiv(32, 64))
    assert list(language.static_range((32 + 64 - 1) // 64)) == [0]


def test_v2_jit_has_no_chained_boolean_operators():
    """Python accepts three-way BoolOps; the A3 Triton AST-to-TTIR frontend rejects them."""
    tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
    violations = [
        (function.name, node.lineno, ast.unparse(node))
        for function in tree.body
        if isinstance(function, ast.FunctionDef)
        and any(ast.unparse(d) == "triton.jit" for d in function.decorator_list)
        for node in ast.walk(function)
        if isinstance(node, ast.BoolOp) and len(node.values) > 2
    ]
    assert not violations, violations


def test_shape_control_and_micro_loop_bound_are_explicit_constexpr():
    """NumPy cannot model Triton's unannotated-Assign conversion to tensors.

    Protect that compiler contract directly as well as executing arithmetic.
    AnnAssign constexpr values must be pure arithmetic, without JIT tl.cdiv.
    """
    tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
    functions = {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}
    for function_name, required in (
        ("_v2_accumulate_panel", {"micro_tiles", "issue_width"}),
        ("_transpose_quant_batch_matmul_v2_kernel", {"wide", "num_tiles", "step_k", "full_steps", "tail_k"}),
    ):
        function = functions[function_name]
        constants = {
            node.target.id: node
            for node in ast.walk(function)
            if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name)
        }
        assert required <= constants.keys()
        for name in required:
            node = constants[name]
            assert isinstance(node.annotation, ast.Attribute) and node.annotation.attr == "constexpr"
            assert isinstance(node.annotation.value, ast.Name) and node.annotation.value.id == "tl"
            assert not any(isinstance(value, ast.Call) for value in ast.walk(node.value))
    micro_loop = next(node for node in ast.walk(functions["_v2_accumulate_panel"]) if isinstance(node, ast.For))
    assert ast.unparse(micro_loop.iter) == "tl.static_range(micro_tiles // issue_width)"


def load_kernel_namespace(language):
    nodes = []
    for node in ast.parse(SOURCE.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.FunctionDef) and node.name.startswith(("_v2_", "_transpose_")):
            node.decorator_list = []
            for argument in node.args.args:
                argument.annotation = None
            nodes.append(node)
    namespace = {
        "tl": language, "GROUP_SIZE_M": 4, "extract_slice": language.extract_slice, "insert_slice": language.insert_slice,
    }
    exec(compile(ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[])), str(SOURCE), "exec"), namespace)
    return namespace


def load_kernels(language):
    return load_kernel_namespace(language)["_transpose_quant_batch_matmul_v2_kernel"]


@pytest.mark.parametrize(
    "shape,bk",
    [
        ((128, 1, 256, 256), 64),
        ((131, 2, 129, 133), 64),
        ((7, 1, 4096, 35), 64),
        ((131, 2, 1024, 133), 512),
        ((3, 2, 2048, 35), 1024),
    ],
)
@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("tile_major", [False, True])
def test_macro_addresses_traffic_and_integer_golden(shape, bk, packed, tile_major):
    _check_macro_kernel(shape, bk, packed, tile_major)


def test_w_lookahead_does_not_carry_cbuf_through_runtime_loop():
    kernel = next(n for n in ast.parse(SOURCE.read_text(encoding="utf-8")).body
                  if isinstance(n, ast.FunctionDef) and n.name == "_transpose_quant_batch_matmul_v2_kernel_macro")
    branch = next(n for n in kernel.body if isinstance(n, ast.If) and ast.unparse(n.test) == "W_LOOKAHEAD")
    loop, = (n for n in branch.body if isinstance(n, ast.For))
    assert ast.unparse(loop.iter) == "tl.static_range(K // BK - 1)"


@pytest.mark.parametrize("k", [1024, 2048, 3072, 4096])
def test_w_lookahead_loads_each_panel_once_and_drains(k):
    _check_macro_kernel((3, 2, k, 35), 1024, False, True, True)


@pytest.mark.parametrize("shape", [(128, 1, 4096, 128), (7, 2, 2048, 133)])
@pytest.mark.parametrize("probe", ["K", "N", "KN", "P1", "PK", "KNG", "KNS", "KNGS"])
def test_macro_structure_probe_exact_storage_and_traffic(shape, probe):
    _check_macro_kernel(shape, 1024, False, True, probe=probe)


@pytest.mark.parametrize("shape", [(128, 1, 4096, 256), (129, 2, 1024, 259)])
@pytest.mark.parametrize("probe", ["PA", "PAK", "AN", "AKN"])
def test_asymmetric_exact_dots_and_panel_traffic(shape, probe):
    _check_macro_kernel(shape, 256, False, True, probe=probe)


@pytest.mark.parametrize("shape", [(128, 1, 4096, 256), (129, 2, 1024, 259)])
@pytest.mark.parametrize("bk", [256, 512])
@pytest.mark.parametrize("prefix", ["PWK", "WKN"])
def test_wide_direct_dot_exact_storage_and_traffic(shape, bk, prefix):
    _check_macro_kernel(shape, bk, False, True, probe=f"{prefix}{bk}")


@pytest.mark.parametrize("probe", [
    "PWK512R", "PWK512R2", "PWK512F",
    "WKN512R", "WKN512R2", "WKN512F", "WKN512V", "WKN512FV",
])
@pytest.mark.parametrize("shape,programs", [((128, 1, 4096, 512), 1), ((257, 2, 1024, 515), 2)])
def test_persistent_wide_exact_drain_and_order(shape, programs, probe):
    _check_macro_kernel(shape, 512, False, True, probe=probe, programs=programs)


@pytest.mark.parametrize("shape,programs", [((3, 1, 1024, 35), 1), ((129, 1, 1024, 769), 3)])
def test_persistent_wide_short_and_partial_waves(shape, programs):
    _check_macro_kernel(shape, 512, False, True, probe="WKN512FV", programs=programs)


@pytest.mark.parametrize("t", [512, 641])
def test_grouped_macro_full_and_ragged_windows(t):
    _check_macro_kernel((t, 1, 1024, 133), 1024, False, True, probe="KNGS")


@pytest.mark.parametrize("specialize,unroll", [(False, u) for u in (2, 4, 8)] + [(True, u) for u in (1, 2, 4, 8)])
def test_r_unroll_panel_order_scale_reuse_and_tail(specialize, unroll):
    # Eight K steps with smaller panels. RS has a full wave and a half wave;
    # RU also has ragged M/N boundaries, nontrivial group strides and two groups.
    shape = (384, 1, 256, 512) if specialize else (257, 2, 256, 259)
    _check_macro_kernel(shape, 32, False, True, probe="WKN", programs=4, r_options=(unroll, specialize))


def test_rs_full_shape_grid_and_weight_panel_addresses():
    class GridLanguage(V2Language):
        @staticmethod
        def load(pointer):
            return pointer.offset

    language = GridLanguage(0, 0)
    kernels = load_kernel_namespace(language)
    visited = []

    def record(x, panel, sx, ws, y, row_tile, cols, *unused):
        np.testing.assert_array_equal(ws, cols * 3)
        assert panel.offset == int(cols[0]) * 4096
        visited.append(int(row_tile) * 4 + int(cols[0]) // 256)

    kernels["_v2_r_full_tile"] = record
    dummy = Pointer(np.zeros(1))
    for pid in range(24):
        language.pid = pid
        kernels["_transpose_quant_batch_matmul_v2_kernel_macro_probe_r_unroll"](
            dummy, dummy, dummy, dummy, dummy, 8192, 1, 4096, 1024,
            4096, 4096, 1, 1, 1, 3072, 3, 128, 256, 512, 24, 8, True,
        )
    assert visited == [tile for pid in range(24) for tile in range(pid, 256, 24)]


@pytest.mark.parametrize("mode,ak,bk,lookahead", [
    ("RW", 512, 512, False), ("RWL", 512, 512, True), ("RA", 1024, 256, False),
    ("RAW", 1024, 256, True), ("RA512", 1024, 512, False), ("RWL2", 512, 512, False),
])
@pytest.mark.parametrize("shape,programs", [((128, 1, 4096, 256), 1), ((129, 2, 2048, 259), 3)])
def test_r_supply_exact_panel_traffic_and_order(mode, ak, bk, lookahead, shape, programs):
    _check_macro_kernel(
        shape, bk, False, True, probe=f"WKN512{mode}", programs=programs, supply=(ak, lookahead)
    )


@pytest.mark.parametrize("k", (1024, 3072, 5120))
def test_rwl2_whole_pairs(k):
    _check_macro_kernel((13, 1, k, 19), 512, False, True, probe="WKN512RWL2", programs=1, supply=(512, False))


@pytest.mark.parametrize("mode,ak,wn,wk", [
    ("RN64", 512, 128, 512), ("RAN64", 1024, 128, 512),
    ("RK64", 512, 256, 256), ("RAK64", 1024, 256, 256),
])
@pytest.mark.parametrize("shape,programs", [
    ((128, 1, 4096, 256), 1), ((129, 2, 2048, 259), 3), ((9, 1, 1024, 391), 1),
])
def test_r_split_exact_addresses_and_traffic(mode, ak, wn, wk, shape, programs):
    _check_macro_kernel(shape, 512, False, True, probe=f"WKN512{mode}", programs=programs, split=(ak, wn, wk))


def _check_macro_kernel(
    shape, bk, packed, tile_major, w_lookahead=False, probe=None, programs=None, r_options=None, supply=None, split=None
):
    t, g, k, n = shape
    asymmetric = probe in ("PA", "PAK", "AN", "AKN")
    wide = (probe or "").startswith(("PWK", "WKN"))
    raw = (probe or "").startswith("P")
    bm, bn = 128, 256 if asymmetric or wide else 128
    ak_split, wn, wk = split or (bk, bn, bk)
    rng = np.random.default_rng(17)
    x_buf = rng.integers(-128, 128, (t, g, k + 2), dtype=np.int8)
    x = x_buf[:, :, 1:-1]
    w_buf = rng.integers(-128, 128, (g, n, k + 2), dtype=np.int8)
    w = w_buf[:, :, 1:-1].transpose(0, 2, 1)
    if packed:
        w_buf = w = w.copy(order="C")
    if tile_major:
        nt = Language.cdiv(n, bn)
        # Independent physical layout oracle, including N padding in the last panel.
        w_buf = np.pad(w, ((0, 0), (0, 0), (0, nt * bn - n))).reshape(g, k, nt, bn).swapaxes(1, 2).copy(order="C")
        if wide or probe in ("K", "KN", "PK", "KNG", "KNS", "KNGS", "PAK", "AKN"):
            w_buf = w_buf.reshape(g, nt, k // wk, wk, bn).swapaxes(-1, -2).copy(order="C")
    sx = rng.random((t, g), dtype=np.float32)
    sw = rng.random((g, n), dtype=np.float32)
    y = np.full((t, g, n), np.nan, dtype=np.float32)
    if raw:
        y = np.zeros((t, g, n), dtype=np.int32)
    reads = {"x": 0, "w": 0}
    writes = np.zeros(y.size, dtype=np.int32)
    events = []
    tile_origins = []

    class BlockLanguage(V2Language):
        @staticmethod
        def make_block_ptr(base, shape, strides, offsets, block_shape, order):
            assert order == (1, 0) and strides[1] == 1
            return SimpleNamespace(base=base, shape=shape, strides=strides, offsets=offsets, block=block_shape)

        @staticmethod
        def advance(pointer, offsets):
            return SimpleNamespace(
                **(vars(pointer) | {"offsets": tuple(a + b for a, b in zip(pointer.offsets, offsets))})
            )

        def load(self, pointer, mask=None, other=None, *, boundary_check=(), padding_option=None):
            if isinstance(pointer, Pointer):
                events.append("scale")
                if mask is None:
                    assert r_options and r_options[1]
                    return super().load(pointer, True, 0)
                return super().load(pointer, mask, other)
            if split:
                if np.shares_memory(pointer.base.storage, x_buf):
                    assert pointer.block == (bm, ak_split)
                    events.append(("x", pointer.offsets[1]))
                else:
                    assert pointer.block == (wn, wk) and wn * wk == 64 * 1024
                    events.append(("w", pointer.offsets[0] // wn))
            elif supply:
                if np.shares_memory(pointer.base.storage, x_buf):
                    assert pointer.block == (bm, supply[0])
                    events.append(("x", pointer.offsets[1] // supply[0]))
                else:
                    assert pointer.block == (bn, bk)
                    events.append(("w", pointer.offsets[0] // bn))
            elif asymmetric or wide:
                events.append(("load", pointer.block))
            else:
                events.append("panel")
            i, j = [offset + np.arange(size) for offset, size in zip(pointer.offsets, pointer.block)]
            valid = (i[:, None] < pointer.shape[0]) & (j[None, :] < pointer.shape[1])
            assert valid.all() or (boundary_check == (0, 1) and padding_option == "zero")
            reads["x" if np.shares_memory(pointer.base.storage, x_buf) else "w"] += valid.sum()
            addresses = pointer.base + i[:, None] * pointer.strides[0] + j[None, :] * pointer.strides[1]
            return super().load(addresses, valid, 0)

        def dot(self, a, b, acc, out_dtype):
            if asymmetric or wide:
                dot_k = bk if wide else 128
                assert a.shape == (128, dot_k) and b.shape == (dot_k, wn)
                events.append("dot")
            return super().dot(a, b, acc, out_dtype=out_dtype)

        @staticmethod
        def extract_slice(*args):
            if supply or split:
                ak = ak_split if split else supply[0]
                assert ak > bk and args[0].shape == (bm, ak)
                assert args[2] == (bm, bk)
            else:
                assert not wide, "wide direct dots must not slice the panels or the accumulator"
            return V2Language.extract_slice(*args)

        def store(self, pointer, value, mask=None):
            if mask is None:
                assert r_options and r_options[1]
                mask = np.ones_like(pointer.offset, dtype=bool)
            if programs:
                events.append("store")
            tile_origins.append(int(pointer.offset[0, 0]))
            np.add.at(writes, pointer.offset[mask], 1)
            super().store(pointer, value, mask)

    pointers = [
        Pointer(storage, 0 if tile_major and view is w else (view.ctypes.data - storage.ctypes.data) // view.itemsize)
        for view, storage in ((x, x_buf), (w, w_buf), (sx, sx), (sw, sw), (y, y))
    ]
    strides = tuple(s // v.itemsize for v in (x, w, sx, sw) for s in v.strides)
    mt, nt = Language.cdiv(t, bm), Language.cdiv(n, bn)
    for group in range(g):
        for pid in range(programs or mt * nt):
            kernels = load_kernel_namespace(BlockLanguage(pid, group))
            if split:
                events.clear()
                kernels["_transpose_quant_batch_matmul_v2_kernel_macro_probe_r_split"](
                    *pointers, t, g, k, n, *strides[:3], *strides[6:], bm, bn, bk, programs, ak_split, wn, wk,
                )
                order = []
                for j in range(k // bk):
                    if j * bk % ak_split == 0:
                        order.append(("x", j * bk))
                    order.append(("w", 2 * j))
                    if wn < bn:
                        order.append("dot")
                    order.extend([("w", 2 * j + 1), "dot"])
                order += ["scale", "scale", "store"] * (bn // wn)
                assert events == order * len(range(pid, mt * nt, programs))
            elif supply:
                events.clear()
                ak, lookahead = supply
                pair = probe == "WKN512RWL2"
                kernels["_transpose_quant_batch_matmul_v2_kernel_macro_probe_r_supply"](
                    *pointers, t, g, k, n, *strides[:3], *strides[6:], bm, bn, bk, programs, ak, lookahead, pair,
                )
                # Independent per-dot oracle: no duplicate W at a new X panel,
                # no read beyond the final panel, no state shared across tiles.
                order = [("w", 0)] if lookahead else []
                for j in range(k // bk):
                    if pair:
                        if j % 2 == 0:
                            order += [("w", j), ("x", j), ("w", j + 1), "dot", ("x", j + 1), "dot"]
                        continue
                    if not lookahead and ak == bk:
                        order.append(("w", j))
                    if j * bk % ak == 0:
                        order.append(("x", j * bk // ak))
                    if lookahead and j + 1 < k // bk:
                        order.append(("w", j + 1))
                    if not lookahead and ak != bk:
                        order.append(("w", j))
                    order.append("dot")
                order += ["scale", "scale", "store"]
                assert events == order * len(range(pid, mt * nt, programs))
            elif r_options:
                events.clear()
                unroll, specialize = r_options
                kernels["_transpose_quant_batch_matmul_v2_kernel_macro_probe_r_unroll"](
                    *pointers, t, g, k, n, *strides[:3], *strides[6:], bm, bn, bk, programs, unroll, specialize,
                )
                dots = [("load", (bm, bk)), ("load", (bn, bk)), "dot"] * (k // bk)
                count = len(range(pid, mt * nt, programs))
                if specialize:
                    assert events == ["scale"] + (["scale"] + dots + ["store"]) * count
                else:
                    assert events == (dots + ["scale", "scale", "store"]) * count
            elif programs:
                events.clear()
                paired = not probe.endswith("R")
                prefetch = probe.endswith(("F", "FV"))
                defer = probe.endswith("V")
                kernels["_transpose_quant_batch_matmul_v2_kernel_macro_probe_persistent"](
                    *pointers, t, g, k, n, *strides[:3], *strides[6:], bm, bn, bk, raw,
                    programs, paired, prefetch, defer,
                )
                # Assert exact source ordering across the boundary, not just
                # the total number of loads. Each panel is consumed once.
                loads = [("load", (bm, bk)), ("load", (bn, bk))]
                step = loads + ["dot"]
                store = ["store"] if raw else ["scale", "scale", "store"]
                middle = step * (k // bk - 1)
                boundary = loads + (loads if prefetch else []) + ["dot"]
                boundary += [] if defer else store
                boundary += ([] if prefetch else loads) + ["dot"]
                boundary += store if defer else []
                pairs = mt * nt // (2 * programs) if paired else 0
                count = len(range(pid, mt * nt, programs))
                assert events == (middle + boundary + middle + store) * pairs + (
                    middle + step + store
                ) * (count - 2 * pairs)
            elif asymmetric:
                events.clear()
                kernels["_transpose_quant_batch_matmul_v2_kernel_macro_probe_asymmetric"](
                    *pointers, t, g, k, n, *strides[:3], *strides[6:], bm, bn, 128, 1024, bk, "K" in probe, raw,
                )
                per_panel = [("load", (128, 1024))] + [("load", (256, 256)), "dot", "dot"] * 4
                assert events == per_panel * (k // 1024) + ([] if raw else ["scale", "scale"])
            elif probe:
                events.clear()
                kernels["_transpose_quant_batch_matmul_v2_kernel_macro_probe"](
                    *pointers, t, g, k, n, *strides[:3], *strides[6:], bm, bn, bk,
                    "K" in probe, raw, "N" in probe, 4 if "G" in probe else 1, "S" in probe,
                )
                if wide:
                    pair = [("load", (128, bk)), ("load", (256, bk)), "dot"]
                    assert events == pair * (k // bk) + ([] if raw else ["scale", "scale"])
                if probe in ("KNS", "KNGS"):
                    assert events == ["scale", "scale"] + ["panel"] * (2 * k // bk)
                if probe in ("KN", "KNG"):
                    assert events == ["panel"] * (2 * k // bk) + ["scale", "scale"]
            else:
                kernels["_transpose_quant_batch_matmul_v2_kernel_macro"](
                    *pointers, t, g, k, n, *strides, bm, bn, bk, tile_major, w_lookahead
                )
    golden = np.einsum("tgk,gkn->tgn", x.astype(np.int64), w.astype(np.int64))
    expected = golden if raw else (golden.astype(np.float32) * sw[None]) * sx[:, :, None]
    np.testing.assert_array_equal(y, expected)
    np.testing.assert_array_equal(writes, 1)
    if programs:
        assert tile_origins == [
            (tile // nt * bm * g + group) * n + tile % nt * bn + col
            for group in range(g)
            for pid in range(programs)
            for tile in range(pid, mt * nt, programs)
            for col in range(0, bn, wn)
        ]
    if probe in ("KNG", "KNGS"):
        assert tile_origins == [
            (row * bm * g + group) * n + col * bn
            for group in range(g)
            for start in range(0, mt, 4)
            for col in range(nt)
            for row in range(start, min(start + 4, mt))
        ]
    assert reads == {"x": x.size * nt, "w": (w_buf.size if tile_major else w.size) * mt}


@pytest.mark.parametrize("block_shape", [(16, 32, 32), (32, 32, 64), (64, 16, 128), (128, 64, 128)])
@pytest.mark.parametrize("panel_ratio", [1, 2, 4])
@pytest.mark.parametrize("transposed", [False, True])
@pytest.mark.parametrize("signed", [False, True])
def test_direct_loads_preserve_exact_int8_k_order(block_shape, panel_ratio, transposed, signed):
    """Execute the kernel's offset/shape selection, including quarter order.

    No compiler or device claim: these tests establish exact byte selection
    for all supported panel ratios, full-range INT8, and both W layouts.
    """
    bm, bn, dot_k = block_shape
    panel_k = dot_k * panel_ratio
    rng = np.random.default_rng(7)
    low = -128 if signed else 0
    a = rng.integers(low, 128, (bm, panel_k), dtype=np.int8).view(Array)
    if transposed:
        b = rng.integers(low, 128, (bn, panel_k), dtype=np.int8).T.view(Array)
    else:
        b = rng.integers(low, 128, (panel_k, bn), dtype=np.int8).view(Array)
    namespace = load_kernel_namespace(V2Language(0, 0))
    load = namespace["_v2_load_operands"]
    rows = np.arange(bm).view(Array)
    cols = np.arange(bn).view(Array)
    # Pointer takes physical storage, not a flattened copy of a transposed view.
    w_storage = b.T if transposed else b
    a_parts, b_parts = [], []
    for micro in range(panel_ratio):
        k_start = micro * dot_k
        actual_a, actual_b = load(
            Pointer(a),
            Pointer(w_storage),
            rows,
            cols,
            0,
            k_start,
            bm,
            panel_k,
            bn,
            panel_k,
            0,
            1,
            0,
            *b.strides,
            dot_k,
        )
        np.testing.assert_array_equal(actual_a, a[:, k_start : k_start + dot_k])
        np.testing.assert_array_equal(actual_b, b[k_start : k_start + dot_k, :])
        assert actual_a.dtype == actual_b.dtype == np.int8
        a_parts.append(actual_a)
        b_parts.append(actual_b)
    np.testing.assert_array_equal(np.concatenate(a_parts, axis=1), a)
    np.testing.assert_array_equal(np.concatenate(b_parts, axis=0), b)
    wide_result = namespace["_v2_dot_full_panel"](a, b, Language.zeros((bm, bn), np.int32), dot_k, panel_k)
    np.testing.assert_array_equal(wide_result, a.astype(np.int64) @ b.astype(np.int64))


def test_dot_operands_are_direct_loads():
    tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
    functions = {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}
    load = functions["_v2_load_operands"]
    ret = next(node for node in load.body if isinstance(node, ast.Return))
    assignments = {ast.unparse(node.targets[0]): node.value for node in load.body if isinstance(node, ast.Assign)}
    assert all(ast.unparse(assignments[name.id].func) == "tl.load" for name in ret.value.elts)
    # No slice/gather in the direct-load code; the aligned helper can slice.
    for fn in (load, functions["_v2_accumulate_panel"]):
        assert not any(
            isinstance(node, ast.Call)
            and ast.unparse(node.func) in {"extract_slice", "tl.gather", "tl.split", "tl.permute"}
            for node in ast.walk(fn)
        )


@pytest.mark.parametrize(
    "shape", [(1, 1, 1, 1), (67, 2, 32, 65), (67, 2, 131, 65), (129, 1, 257, 35), (17, 2, 4096, 33)]
)
@pytest.mark.parametrize("strided", [False, True])
@pytest.mark.parametrize("prefetch", [False, True])
@pytest.mark.parametrize("panel_ratio", [1, 2, 4])
@pytest.mark.parametrize("programs", [1, 3])
@pytest.mark.parametrize("block_shape", [(16, 32, 32), (32, 32, 64)])
def test_actual_v2_source_against_int64(shape, strided, prefetch, panel_ratio, programs, block_shape):
    t, g, k, n = shape
    rng = np.random.default_rng(5)
    x_storage = rng.integers(-128, 128, (t, g, k + 2), dtype=np.int8)
    x = x_storage[:, :, 1:-1]
    if strided:
        w_storage = rng.integers(-128, 128, (g, n, k + 2), dtype=np.int8)
        w = w_storage[:, :, 1:-1].transpose(0, 2, 1)
    else:
        w_storage = rng.integers(-128, 128, (g, k, n), dtype=np.int8)
        w = w_storage
    sx_storage = rng.random((g, t + 1), dtype=np.float32)
    sx = sx_storage[:, 1:].T
    sw_storage = rng.random((n + 1, g), dtype=np.float32)
    sw = sw_storage[1:].T
    actual = np.full((t, g, n), np.nan, dtype=np.float32)
    pointers = [
        Pointer(storage, (view.ctypes.data - storage.ctypes.data) // view.itemsize)
        for view, storage in ((x, x_storage), (w, w_storage), (sx, sx_storage), (sw, sw_storage))
    ]
    strides = tuple(stride // view.itemsize for view in (x, w, sx, sw) for stride in view.strides)
    bm, bn, dot_k = block_shape
    panel_k = dot_k * panel_ratio
    programs = min(programs, Language.cdiv(t, bm) * Language.cdiv(n, bn))
    for group in range(g):
        for pid in range(programs):
            kernel = load_kernels(V2Language(pid, group))
            kernel(*pointers, Pointer(actual), t, g, k, n, *strides, bm, bn, dot_k, panel_k, programs, prefetch)
    golden = np.einsum("tgk,gkn->tgn", x.astype(np.int64), w.astype(np.int64))
    expected = (golden.astype(np.float32) * sw[None]) * sx[:, :, None]
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("t,k,n", [(67, 4096, 65), (67, 32, 65), (64, 384, 96), (64, 257, 96), (64, 4096, 96)])
@pytest.mark.parametrize("prefetch", [False, True])
def test_exact_tile_ownership_and_load_width(t, k, n, prefetch):
    """Check both shape specializations, not just equality of final values."""
    bm, bn, dot_k, panel_k, groups, programs = 32, 32, 64, 128, 2, 3
    rng = np.random.default_rng(0)
    x = rng.integers(-8, 9, (t, groups, k), dtype=np.int8)
    w = rng.integers(-8, 9, (groups, k, n), dtype=np.int8)
    sx = np.ones((t, groups), dtype=np.float32)
    sw = np.ones((groups, n), dtype=np.float32)
    actual = np.full((t, groups, n), np.nan, dtype=np.float32)
    writes = np.zeros(actual.size, dtype=np.int32)
    widths = []

    class AuditLanguage(V2Language):
        def store(self, pointer, value, mask):
            offsets, valid = np.broadcast_arrays(pointer.offset, mask)
            np.add.at(writes, offsets[valid], 1)
            super().store(pointer, value, mask)

        def load(self, pointer, mask, other):
            if np.shares_memory(pointer.storage, w):
                widths.append(pointer.offset.shape[0])
            return super().load(pointer, mask, other)

    strides = tuple(s // v.itemsize for v in (x, w, sx, sw) for s in v.strides)
    for group in range(groups):
        for pid in reversed(range(programs)):
            load_kernels(AuditLanguage(pid, group))(
                *map(Pointer, (x, w, sx, sw, actual)),
                t,
                groups,
                k,
                n,
                *strides,
                bm,
                bn,
                dot_k,
                panel_k,
                programs,
                prefetch,
            )
    width = panel_k if t % bm == 0 and n % bn == 0 and k % panel_k == 0 else dot_k
    tiles = groups * Language.cdiv(t, bm) * Language.cdiv(n, bn)
    assert widths == [width] * (tiles * Language.cdiv(k, width))
    np.testing.assert_array_equal(writes, 1)
    golden = np.einsum("tgk,gkn->tgn", x.astype(np.int64), w.astype(np.int64))
    np.testing.assert_array_equal(actual, golden)


@pytest.mark.parametrize("inner", [1, 32, 64, 65, 128, 129, 192, 193, 256, 257, 513])
@pytest.mark.parametrize("prefetch", [False, True])
@pytest.mark.parametrize("panel_k,dot_k", [(64, 32), (128, 32), (64, 64), (128, 64), (256, 64)])
def test_panel_pairs_load_ahead_once_and_handle_single_odd_tails(inner, prefetch, panel_k, dot_k):
    """Audit source ordering/load count, not physical DMA or pipeline overlap."""
    x = np.ones((1, 1, inner), dtype=np.int8)
    w = np.ones((1, inner, 1), dtype=np.int8)
    sx = np.ones((1, 1), dtype=np.float32)
    sw = np.ones((1, 1), dtype=np.float32)
    actual = np.full((1, 1, 1), np.nan, dtype=np.float32)
    events = []
    load_widths = {"A": [], "B": []}

    class TraceLanguage(V2Language):
        def load(self, pointer, mask, other):
            if np.shares_memory(pointer.storage, x):
                events.append("load_A")
                load_widths["A"].append(pointer.offset.shape[1])
            elif np.shares_memory(pointer.storage, w):
                events.append("load_B")
                load_widths["B"].append(pointer.offset.shape[0])
            return super().load(pointer, mask, other)

        def dot(self, a, b, acc, out_dtype):
            events.append("dot")
            return super().dot(a, b, acc, out_dtype)

    strides = tuple(stride // value.itemsize for value in (x, w, sx, sw) for stride in value.strides)
    load_kernels(TraceLanguage(0, 0))(
        *map(Pointer, (x, w, sx, sw, actual)), 1, 1, inner, 1, *strides, 32, 32, dot_k, panel_k, 1, prefetch
    )
    dot_count = Language.cdiv(inner, dot_k)
    load_pair = ["load_A", "load_B"]
    if prefetch:
        expected_events = (load_pair * 2 + ["dot", "dot"]) * (dot_count // 2)
        if dot_count % 2:
            expected_events += load_pair + ["dot"]
    else:
        expected_events = (load_pair + ["dot"]) * dot_count
    assert events == expected_events
    expected_widths = [dot_k] * dot_count
    assert load_widths["A"] == load_widths["B"] == expected_widths
    assert events.count("dot") == Language.cdiv(inner, dot_k)
    assert actual[0, 0, 0] == inner


def v2_host(host):
    module, backend = host
    namespace = module.__dict__
    namespace.update(
        _transpose_quant_batch_matmul_v2_kernel=backend, _transpose_quant_batch_matmul_v2_kernel_macro=backend
    )
    tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
    nodes = [
        node
        for node in tree.body
        if isinstance(node, (ast.Assign, ast.ClassDef))
        or (
            isinstance(node, ast.FunctionDef)
            and node.name
            in (
                "validate_v2_options",
                "_v2_programs",
                "_launch_v2",
                "_pack_macro_weight",
                "_widen_macro_panels",
                "_pack_nk_panels",
                "wide_dot_tile",
                "wide_schedule",
                "transpose_quant_batch_matmul_v2",
            )
        )
    ]
    exec(compile(ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[])), str(SOURCE), "exec"), namespace)
    return module, backend


def test_macro_fixed_plan_grid_and_layout_guards(host):
    module, backend = v2_host(host)
    x, w, sx, sw = host_stubs.inputs(backend, tokens=129)
    options = {"block_shape": (128, 128, 64), "num_stages": 2}
    plan = module.PreparedMacroTQBMMV2(x, w, sx, sw, **options)
    assert plan() is plan.output
    assert backend.launches[-1][0] == (2, 2)
    assert backend.launches[-1][2] == dict(BM=128, BN=128, BK=64, TILE_MAJOR_W=False, num_stages=2)
    for x_stride, w_stride in [((260, 130, 2), w.stride()), (x.stride(), (5000, 2, 130))]:
        with pytest.raises(ValueError, match="Macro block IO"):
            module.PreparedMacroTQBMMV2(
                backend.tensor(x.shape, "i8", strides=x_stride),
                backend.tensor(w.shape, "i8", strides=w_stride),
                sx,
                sw,
                **options,
            )
    empty = host_stubs.inputs(backend, tokens=0)
    assert module.PreparedMacroTQBMMV2(*empty, **options)().shape == (0, 2, 33)
    assert len(backend.launches) == 1


def test_macro_weight_snapshot_only_at_binding(host, monkeypatch):
    module, backend = v2_host(host)
    x, w, sx, sw = host_stubs.inputs(backend)
    packed = backend.tensor((2, 2, 65, 32), "i8")
    copies = []

    def pack(source, bn):
        copies.append((source, bn))
        return packed

    monkeypatch.setattr(module, "_pack_macro_weight", pack)
    opts = dict(block_shape=(32, 32, 64), num_stages=2)
    with pytest.raises(TypeError, match="tile_major_weight"):
        module.PreparedMacroTQBMMV2(x, w, sx, sw, **opts, tile_major_weight=1)
    plan = module.PreparedMacroTQBMMV2(x, w, sx, sw, **opts, tile_major_weight=True)
    for _ in range(2):
        assert plan() is plan.output
        assert backend.launches[-1][1][1] is packed
        assert backend.launches[-1][2]["TILE_MAJOR_W"] is True
    assert copies == [(w, 32)]
    packed.fmt = 29
    with pytest.raises(ValueError, match="ND storage"):
        module.PreparedMacroTQBMMV2(x, w, sx, sw, **opts, tile_major_weight=True)


def test_l0_pair_shares_every_buffer_and_grid_but_changes_dot(host, monkeypatch):
    module, backend = v2_host(host)
    t, g, k, n = 129, 1, 1024, 128
    x = backend.tensor((t, g, k), "i8")
    w = backend.tensor((g, k, n), "i8")
    sx, sw = backend.tensor((t, g), "f32"), backend.tensor((g, n), "f32")
    packed = backend.tensor((g, 1, k, n), "i8")
    monkeypatch.setattr(module, "_pack_macro_weight", lambda *_: packed)
    opts = dict(block_shape=(128, 128, 128), num_stages=2)
    plan = module.PreparedMacroTQBMMV2(x, w, sx, sw, tile_major_weight=True, **opts)
    h = plan.bind_l0_pair()
    i = plan.bind_l0_quad()
    assert not backend.launches
    assert plan() is h() is i() is plan.output
    (grid_g, args_g, g_opts), (grid_h, args_h, h_opts), (grid_i, args_i, i_opts) = backend.launches
    assert grid_g == grid_h == grid_i and args_g == args_h == args_i and args_h[1] is packed
    assert g_opts["BK"] == 128 and h_opts == g_opts | {"BK": 512}
    assert i_opts == h_opts | {"BK": 1024}
    with pytest.raises(ValueError, match="tile-major"):
        module.PreparedMacroTQBMMV2(x, w, sx, sw, **opts).bind_l0_pair()
    with pytest.raises(ValueError, match="divisible"):
        module.PreparedMacroTQBMMV2(*host_stubs.inputs(backend), tile_major_weight=True, **opts).bind_l0_pair()

    k = 1536  # A valid H input must not be silently accepted by I.
    x, w = backend.tensor((t, g, k), "i8"), backend.tensor((g, k, n), "i8")
    packed = backend.tensor((g, 1, k, n), "i8")
    plan = module.PreparedMacroTQBMMV2(x, w, sx, sw, tile_major_weight=True, **opts)
    assert callable(plan.bind_l0_pair())
    with pytest.raises(ValueError, match="divisible by 1024"):
        plan.bind_l0_quad()


@pytest.mark.parametrize("n", [1, 32, 64, 69])
@pytest.mark.parametrize("transposed", [False, True])
def test_macro_pack_matches_physical_panels(host, n, transposed):
    module, _ = v2_host(host)

    class HostArray(np.ndarray):
        def new_empty(self, shape):
            return np.full(shape, -1, dtype=self.dtype).view(HostArray)

        def copy_(self, value):
            self[...] = value

        def zero_(self):
            self.fill(0)

    g, k, bn = 2, 65, 32
    rng = np.random.default_rng(0)
    w = rng.integers(-128, 128, (g, n, k + 2), dtype=np.int8)[:, :, 1:-1].swapaxes(1, 2)
    if not transposed:
        w = w.copy(order="C")
    packed = module._pack_macro_weight(w.view(HostArray), bn)
    wide = module._widen_macro_panels(packed)
    np.testing.assert_array_equal(wide, module._pack_macro_weight(w.view(HostArray), 2 * bn))
    assert wide.flags.c_contiguous and not np.shares_memory(wide, packed)
    assert packed.shape == (g, (n + bn - 1) // bn, k, bn)
    assert not np.shares_memory(packed, w) and packed.flags.c_contiguous
    for panel in range(packed.shape[1]):
        valid = min(bn, n - panel * bn)
        np.testing.assert_array_equal(packed[:, panel, :, :valid], w[:, :, panel * bn : panel * bn + valid])
        assert not packed[:, panel, :, valid:].any()


@pytest.mark.parametrize("groups,nt,k,bn,bk", [
    (2, 3, 128, 32, 64), (1, 8, 4096, 128, 1024), (1, 1, 1024, 128, 1024),
    (1, 4, 4096, 256, 256), (1, 4, 4096, 256, 512),
])
def test_pack_nk_panels(host, groups, nt, k, bn, bk):
    module, _ = v2_host(host)

    class HostArray(np.ndarray):
        def new_empty(self, shape):
            assert shape == (self.size,)
            return np.empty(shape, dtype=self.dtype).view(HostArray)

        def copy_(self, value):
            assert self.ndim == value.ndim == 3
            self[...] = value

    rng = np.random.default_rng(42)
    panels = rng.integers(-128, 128, (groups, nt, k, bn), dtype=np.int8).view(HostArray)
    with pytest.raises(ValueError, match="whole panels"):
        module._pack_nk_panels(panels, 33)
    packed = module._pack_nk_panels(panels, bk)
    assert packed.shape == (groups * nt * (k // bk), bn, bk) and packed.flags.c_contiguous
    assert not np.shares_memory(packed, panels)
    expected = panels.reshape(groups, nt, k // bk, bk, bn).swapaxes(-1, -2)
    assert packed.tobytes() == expected.tobytes()


@pytest.mark.parametrize("probe", ["PA", "PAK", "AN", "AKN", "PWK256", "PWK512", "WKN256", "WKN512"])
def test_wide_binding_reuses_panels_and_checks_grid(host, monkeypatch, probe):
    module, backend = v2_host(host)
    module.torch.int32 = "i32"
    module._transpose_quant_batch_matmul_v2_kernel_macro_probe = backend
    module._transpose_quant_batch_matmul_v2_kernel_macro_probe_asymmetric = backend
    x, w = backend.tensor((129, 2, 4096), "i8"), backend.tensor((2, 4096, 513), "i8")
    sx, sw = backend.tensor((129, 2), "f32"), backend.tensor((2, 513), "f32")
    narrow = backend.tensor((2, 5, 4096, 128), "i8")
    wide = backend.tensor((2, 3, 4096, 256), "i8")
    bk = 512 if probe.endswith("512") else 256
    nk = backend.tensor((2 * 3 * (4096 // bk), 256, bk), "i8")
    copies = []
    monkeypatch.setattr(module, "_pack_macro_weight", lambda *_: narrow)
    monkeypatch.setattr(module, "_widen_macro_panels", lambda source: copies.append(source) or wide)
    monkeypatch.setattr(module, "_pack_nk_panels", lambda source, bk: copies.append((source, bk)) or nk)
    plan = module.PreparedMacroTQBMMV2(
        x, w, sx, sw, block_shape=(128, 128, 128), num_stages=2, tile_major_weight=True
    )
    with pytest.raises(ValueError, match="Unknown macro"):
        plan.bind_structure_probe("WKN1024")
    run = plan.bind_structure_probe(probe)
    assert not backend.launches
    out = run()
    assert out is run()
    assert (out is plan.output) == (not probe.startswith("P"))
    assert copies == ([narrow, (wide, bk)] if "K" in probe else [narrow])
    for grid, args, options in backend.launches:
        assert grid == (6, 2) and args[1] is (nk if "K" in probe else wide) and args[4] is out
        expected = dict(BM=128, BN=256, BK=bk, PANEL_NK="K" in probe, RAW_INT=probe.startswith("P"), num_stages=2)
        if "W" in probe:
            expected.update(DIRECT=probe.startswith("WKN"), GROUP_M=1, EARLY_SCALES=False)
        else:
            expected.update(DOT_K=128, AK=1024)
        assert options == expected
    wide.fmt = 29
    with pytest.raises(ValueError, match="AN packed_weight format=29"):
        plan.bind_structure_probe("AN")


@pytest.mark.parametrize("prefix,mode", [
    ("PWK", "R"), ("PWK", "R2"), ("PWK", "F"),
    ("WKN", "R"), ("WKN", "R2"), ("WKN", "F"), ("WKN", "V"), ("WKN", "FV"),
    ("WKN", "RU2"), ("WKN", "RU4"), ("WKN", "RU8"), ("WKN", "RS"),
    ("WKN", "RSU2"), ("WKN", "RSU4"), ("WKN", "RSU8"),
    ("WKN", "RW"), ("WKN", "RWL"), ("WKN", "RWL2"), ("WKN", "RA"), ("WKN", "RAW"), ("WKN", "RA512"),
    ("WKN", "RN64"), ("WKN", "RAN64"), ("WKN", "RK64"), ("WKN", "RAK64"),
])
def test_persistent_wide_binds_once_and_preserves_baseline(host, monkeypatch, prefix, mode):
    module, backend = v2_host(host)
    module.torch.int32 = "i32"
    module._transpose_quant_batch_matmul_v2_kernel_macro_probe_persistent = backend
    module._transpose_quant_batch_matmul_v2_kernel_macro_probe_r_unroll = backend
    module._transpose_quant_batch_matmul_v2_kernel_macro_probe_r_supply = backend
    module._transpose_quant_batch_matmul_v2_kernel_macro_probe_r_split = backend
    module._transpose_quant_batch_matmul_v2_kernel_macro_probe = backend
    x, w = backend.tensor((8192, 1, 4096), "i8"), backend.tensor((1, 4096, 1024), "i8")
    sx, sw = backend.tensor((8192, 1), "f32"), backend.tensor((1, 1024), "f32")
    narrow = backend.tensor((1, 8, 4096, 128), "i8")
    wide = backend.tensor((1, 4, 4096, 256), "i8")
    bk = 256 if mode in ("RA", "RAW", "RK64", "RAK64") else 512
    nk = backend.tensor((4 * (4096 // bk), 256, bk), "i8")
    copies = []
    monkeypatch.setattr(module, "_pack_macro_weight", lambda *_: narrow)
    monkeypatch.setattr(module, "_widen_macro_panels", lambda src: copies.append(src) or wide)
    monkeypatch.setattr(module, "_pack_nk_panels", lambda src, bk: copies.append((src, bk)) or nk)
    plan = module.PreparedMacroTQBMMV2(
        x, w, sx, sw, block_shape=(128, 128, 128), num_stages=2, tile_major_weight=True
    )
    for invalid in ("PWK512V", "WKN256R", "WKN512VF", "WKN512RU3", "WKN512RSU16"):
        with pytest.raises(ValueError, match="Unknown macro"):
            plan.bind_structure_probe(invalid)
    variant = f"{prefix}512{mode}"
    assert module.wide_schedule(variant, 5)["PROGRAMS"] == 5
    run = plan.bind_structure_probe(variant)
    assert not backend.launches
    out = run()
    assert out is run() and (out is plan.output) == (prefix == "WKN")
    assert copies == [narrow, (wide, bk)]
    for grid, args, options in backend.launches:
        assert grid == (24, 1) and args[1] is nk and args[4] is out
        if mode.endswith("64"):
            assert variant in module.WIDE_R_SPLIT
            assert options == dict(
                BM=128, BN=256, BK=512, PROGRAMS=24, AK=1024 if mode.startswith("RA") else 512,
                WN=128 if mode.endswith("N64") else 256, WK=bk, num_stages=2,
            )
            continue
        if mode.startswith(("RW", "RA")):
            assert variant in module.WIDE_R_SUPPLY
            assert options == dict(
                BM=128, BN=256, BK=bk, PROGRAMS=24, AK=1024 if mode.startswith("RA") else 512,
                LOOKAHEAD=mode in ("RWL", "RAW"), PAIR_LOOKAHEAD=mode == "RWL2", num_stages=2,
            )
            continue
        if mode.startswith(("RS", "RU")):
            assert options == dict(
                BM=128, BN=256, BK=512, PROGRAMS=24, SPECIALIZE=mode.startswith("RS"),
                UNROLL=int(mode[-1]) if "U" in mode else 1, num_stages=2,
            )
            continue
        assert options == dict(
            BM=128, BN=256, BK=512, PROGRAMS=24, PAIR=mode != "R", PREFETCH="F" in mode,
            DEFER_STORE="V" in mode, RAW_INT=prefix == "PWK", num_stages=2,
        )
    plan.bind_structure_probe(f"{prefix}512")()
    assert backend.launches[-1][0] == (256, 1)


@pytest.mark.parametrize("t,g,k,n,variant", [
    (8191, 1, 4096, 1024, "WKN512RS"),
    (8192, 2, 4096, 1024, "WKN512RSU2"),
    (8192, 1, 2048, 1024, "WKN512RSU4"),
    (8192, 1, 4096, 1023, "WKN512RSU8"),
    (8192, 1, 3072, 1024, "WKN512RU4"),
    (8192, 1, 2048, 1024, "WKN512RU8"),
    (8192, 1, 5120, 1024, "WKN512RWL"),
    (8192, 1, 1536, 1024, "WKN512RWL2"),
    (8192, 1, 1536, 1024, "WKN512RAN64"),
    (8192, 1, 1536, 1024, "WKN512RAK64"),
    (8192, 1, 8192, 1024, "WKN512RAW"),
    (8192, 1, 1536, 1024, "WKN512RA512"),
])
def test_r_experiment_rejects_invalid_shape_before_repacking(host, monkeypatch, t, g, k, n, variant):
    module, backend = v2_host(host)
    monkeypatch.setattr(module, "_pack_macro_weight", lambda w, _: w)
    plan = module.PreparedMacroTQBMMV2(
        backend.tensor((t, g, k), "i8"), backend.tensor((g, k, n), "i8"),
        backend.tensor((t, g), "f32"), backend.tensor((g, n), "f32"),
        block_shape=(128, 128, 128), num_stages=2, tile_major_weight=True,
    )
    with pytest.raises(ValueError, match="RS requires|requires K divisible|W lookahead requires"):
        plan.bind_structure_probe(variant)
    assert not backend.launches


def test_pk_binds_nk_once_and_reuses_int32_output(host, monkeypatch):
    module, backend = v2_host(host)
    module.torch.int32 = "i32"
    module._transpose_quant_batch_matmul_v2_kernel_macro_probe = backend
    x, w = backend.tensor((128, 1, 4096), "i8"), backend.tensor((1, 4096, 1024), "i8")
    sx, sw = backend.tensor((128, 1), "f32"), backend.tensor((1, 1024), "f32")
    packed, nk = backend.tensor((1, 8, 4096, 128), "i8"), backend.tensor((32, 128, 1024), "i8")
    copies = []

    def pack(source, bk):
        copies.append((source, bk))
        return nk

    monkeypatch.setattr(module, "_pack_macro_weight", lambda *_: packed)
    monkeypatch.setattr(module, "_pack_nk_panels", pack)
    plan = module.PreparedMacroTQBMMV2(
        x, w, sx, sw, block_shape=(128, 128, 128), num_stages=2, tile_major_weight=True
    )
    run = plan.bind_structure_probe("PK")
    assert copies == [(packed, 1024)] and not backend.launches
    out = run()
    assert out is run() and out is not plan.output and out.dtype == "i32"
    assert copies == [(packed, 1024)]
    for grid, args, options in backend.launches:
        assert grid == (8, 1) and args[1] is nk and args[4] is out
        assert options["PANEL_NK"] and options["RAW_INT"] and not options["DIRECT"]


@pytest.mark.parametrize("invalid", ["packed_weight", "output"])
def test_structure_storage_guard_identifies_buffer(host, monkeypatch, invalid):
    module, backend = v2_host(host)
    x = backend.tensor((128, 1, 1024), "i8")
    w = backend.tensor((1, 1024, 128), "i8")
    sx, sw = backend.tensor((128, 1), "f32"), backend.tensor((1, 128), "f32")
    packed = backend.tensor((1, 1, 1024, 128), "i8")
    nk = backend.tensor((1, 128, 1024), "i8")
    monkeypatch.setattr(module, "_pack_macro_weight", lambda *_: packed)
    monkeypatch.setattr(module, "_pack_nk_panels", lambda *_: nk)
    plan = module.PreparedMacroTQBMMV2(
        x, w, sx, sw, block_shape=(128, 128, 128), num_stages=2, tile_major_weight=True
    )
    bad_buffer = nk if invalid == "packed_weight" else plan.output
    bad_buffer.fmt = 29
    with pytest.raises(ValueError, match=f"KN {invalid} format=29"):
        plan.bind_structure_probe("KN")
    assert not backend.launches


def test_fixed_and_dynamic_v2_contracts(host):
    module, backend = v2_host(host)
    x, w, sx, sw = host_stubs.inputs(backend, tokens=129)
    config = module.V2Config(programs=3)
    plan = module.PreparedTQBMMV2(x, w, sx, sw, config=config)
    assert plan() is plan.output
    assert backend.launches[-1][0] == (3, 2)
    assert backend.launches[-1][2]["PANEL_K"] == 128
    assert backend.launches[-1][2]["DOT_K"] == 64
    queries = len(backend.queries)
    assert plan() is plan.output
    assert len(backend.queries) == queries
    dynamic = module.PreparedDynamicWoAV2(w, sw, config=config)
    a = backend.tensor(x.shape, "bf16")
    first, second = dynamic(a), dynamic(a)
    assert first._storage is not second._storage
    assert backend.launches[-1][1][0] is backend.quantizations[-1][1]
    assert backend.launches[-1][1][2] is backend.quantizations[-1][2]
    assert len(backend.quantizations) == 2


def test_r_dynamic_service_launch_matches_persistent_probe(host, monkeypatch):
    module, backend = v2_host(host)
    monkeypatch.setattr(
        module, "_transpose_quant_batch_matmul_v2_kernel_macro_probe_persistent", backend, raising=False
    )
    weight = backend.tensor((1, 4096, 1024), "i8")
    scale = backend.tensor((1, 1024), "f32")
    packed = backend.tensor((32, 256, 512), "i8")
    monkeypatch.setattr(module, "_pack_macro_weight", lambda w, bn: (w.shape, bn))
    calls = []
    monkeypatch.setattr(module, "_pack_nk_panels", lambda source, bk: calls.append((source, bk)) or packed)
    plan = module.PreparedWKN512R(weight, scale)
    outputs = [plan(backend.tensor((8192, 1, 4096), "bf16")) for _ in range(2)]
    assert calls == [(((1, 4096, 1024), 256), 512)]
    assert outputs[0] is not outputs[1]
    assert len(backend.launches) == 2
    for i, (grid, args, opts) in enumerate(backend.launches):
        assert grid == (24, 1)
        assert args[0] is backend.quantizations[i][1] and args[2] is backend.quantizations[i][2]
        assert args[1] is packed and args[4] is outputs[i]
        assert args[5:] == (8192, 1, 4096, 1024, 4096, 4096, 1, 1, 1, 1024, 1)
        assert opts == dict(
            BM=128,
            BN=256,
            BK=512,
            RAW_INT=False,
            num_stages=2,
            PROGRAMS=24,
            PAIR=False,
            PREFETCH=False,
            DEFER_STORE=False,
        )
    with pytest.raises(ValueError, match="BF16"):
        plan(backend.tensor((8191, 1, 4096), "bf16"))


def test_r_eager_reuse_preserves_launch_and_requantizes(host, monkeypatch):
    module, backend = v2_host(host)
    monkeypatch.setattr(
        module, "_transpose_quant_batch_matmul_v2_kernel_macro_probe_persistent", backend, raising=False
    )
    monkeypatch.setattr(module, "_pack_macro_weight", lambda w, bn: w)
    monkeypatch.setattr(module, "_pack_nk_panels", lambda w, bk: backend.tensor((32, 256, 512), "i8"))
    plan = module.PreparedWKN512R(backend.tensor((1, 4096, 1024), "i8"), backend.tensor((1, 1024), "f32"))
    x = backend.tensor(plan.INPUT_SHAPE, "bf16")
    output = backend.tensor((8192, 1, 1024), "bf16")
    plan(x)
    grid, args, options = backend.launches[0]
    for case in bind_reuse_cases(module, plan, x, output):
        for _ in range(2):
            assert case() is output
            actual_grid, actual, actual_options = backend.launches[-1]
            _, q, sx = backend.quantizations[-1]
            assert (actual_grid, actual_options) == (grid, options)
            assert actual == (q, args[1], sx, args[3], output, *args[5:])
    assert len(backend.quantizations) == len(backend.launches) == 5
    output.fmt = 29
    with pytest.raises(ValueError, match="ND storage"):
        bind_reuse_cases(module, plan, x, output)


def test_v2_zero_tokens_and_invalid_activation(host):
    module, backend = v2_host(host)
    x, w, sx, sw = host_stubs.inputs(backend, tokens=0)
    config = module.V2Config(programs=2)
    assert module.PreparedTQBMMV2(x, w, sx, sw, config=config)().shape == (0, 2, 33)
    plan = module.PreparedDynamicWoAV2(w, sw, config=config)
    assert plan(backend.tensor((0, 2, 65), "bf16")).shape == (0, 2, 33)
    assert not backend.launches and not backend.quantizations
    with pytest.raises(ValueError, match="match"):
        plan(backend.tensor((1, 2, 64), "bf16"))
    with pytest.raises(ValueError, match="BF16"):
        plan(backend.tensor((1, 2, 65), "f32"))


def test_v2_checks_new_quantized_storage_each_call(host, monkeypatch):
    module, backend = v2_host(host)
    x, w, _, sw = host_stubs.inputs(backend)
    plan = module.PreparedDynamicWoAV2(w, sw, config=module.V2Config(programs=2))

    def nz_quant(tensor, **kwargs):
        quantized, scale = backend.dynamic_quant(tensor, **kwargs)
        quantized.fmt = 29
        return quantized, scale

    monkeypatch.setattr(module.torch_npu, "npu_dynamic_quant", nz_quant)
    with pytest.raises(ValueError, match="ND INT8/FP32"):
        plan(backend.tensor(x.shape, "bf16"))
    assert not backend.launches


@pytest.mark.parametrize("cores", [20, None, 0, True])
def test_v2_queries_aic_core_count_only_during_preparation(host, monkeypatch, cores):
    module, _ = v2_host(host)
    runtime = ModuleType("triton.runtime")
    runtime.driver = SimpleNamespace(
        active=SimpleNamespace(utils=SimpleNamespace(get_device_properties=lambda device: {"num_aicore": cores}))
    )
    monkeypatch.setitem(sys.modules, "triton", ModuleType("triton"))
    monkeypatch.setitem(sys.modules, "triton.runtime", runtime)
    if cores == 20:
        assert module._v2_programs(host_stubs.Device(), 0) == 20
    else:
        with pytest.raises(RuntimeError, match="num_aicore"):
            module._v2_programs(host_stubs.Device(), 0)
    assert module._v2_programs(host_stubs.Device(), 7) == 7


@pytest.mark.parametrize(
    "options",
    [
        {"panel_k": 48},
        {"block_shape": (16, 32, 16)},
        {"block_shape": (64, 33, 64)},
        {"prefetch": 1},
        {"programs": -1},
        {"num_stages": True},
        {"panel_k": 1024},
    ],
)
def test_bad_v2_configuration(host, options):
    module, _ = v2_host(host)
    with pytest.raises((ValueError, TypeError)):
        module.V2Config(**options)


def test_source_has_one_accumulator_and_immutable_gm_bases():
    tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
    kernel = next(
        node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name.startswith("_transpose_")
    )
    zeros = [
        node
        for node in ast.walk(kernel)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "zeros"
    ]
    assert len(zeros) == 1
    assert not any(isinstance(node, ast.AugAssign) for node in ast.walk(kernel))
    assert not any(
        isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "atomic_add"
        for node in ast.walk(tree)
    )


def test_prefetch_never_carries_panel_tensors_between_loop_iterations():
    """Regression guard for NZ initial memref vs ND yielded memref on A3.

    Each panel variable is born inside its consuming iteration/tail. There is
    no prologue panel or `current = next` recurrence for layout inference to
    turn into a panel-valued scf.for iter_arg. Device tests validate lowering.
    """
    tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
    kernel = next(
        node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name.startswith("_transpose_")
    )
    # Nested helper calls isolate operand lifetimes. The dynamic K loop
    # returns only the accumulator, never a panel as an scf.for iter_arg.
    tile_loop = next(node for node in kernel.body if isinstance(node, ast.For))
    k_loop = next(node for node in ast.walk(tile_loop) if isinstance(node, ast.For) and node is not tile_loop)
    assert len(k_loop.body) == 1
    update = k_loop.body[0]
    assert isinstance(update, ast.Assign) and ast.unparse(update.targets[0]) == "acc"
    assert ast.unparse(update.value.func) == "_v2_accumulate_panel"


@pytest.mark.parametrize("failure", [None, "input-sync", "launch", "device-sync", "cpu-copy"])
def test_device_stage_diagnostic_reports_the_blocking_boundary(failure, capsys):
    path = ROOT / "tests/e2e/pull_request/one_card/test_transpose_quant_batch_matmul_v2.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    function = next(
        node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "_run_plan_to_cpu_with_stages"
    )
    calls = []

    def record(stage):
        calls.append(stage)
        if stage == failure:
            raise RuntimeError(f"blocked at {stage}")

    def sync():
        record("device-sync" if "launch" in calls else "input-sync")

    def copy():
        record("cpu-copy")
        return "cpu-result"

    def plan():
        record("launch")
        return SimpleNamespace(cpu=copy)

    namespace = {"torch": SimpleNamespace(npu=SimpleNamespace(synchronize=sync))}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[function], type_ignores=[])), str(path), "exec"), namespace)
    diagnostic = namespace[function.name]
    if failure is not None:
        with pytest.raises(RuntimeError, match=failure):
            diagnostic(plan)
        assert capsys.readouterr().out.rstrip().endswith(f"{failure}.begin")
        assert calls[-1] == failure
    else:
        assert diagnostic(plan) == "cpu-result"
        assert calls == ["input-sync", "launch", "device-sync", "cpu-copy"]
        assert capsys.readouterr().out.rstrip().endswith("cpu-copy.done")


@pytest.fixture
def runner():
    spec = importlib.util.spec_from_file_location("benchmark_v2_cpu", ROOT / "benchmark_tqbmm_v2.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("raw", [b"enable", b"disable"])
def test_runner_verifies_internal_format_without_reading_write_only_config(runner, raw):
    writes = []

    class Config:
        allow_internal_format = property(fset=lambda self, value: writes.append(value))

    def get_option(name):
        assert name == "ALLOW_INTERNAL_FORMAT"
        assert writes == [True]
        return raw

    npu = SimpleNamespace(npu=SimpleNamespace(config=Config()), _C=SimpleNamespace(_npu_getOption=get_option))
    if raw == b"disable":
        with pytest.raises(RuntimeError, match="runtime reports it disabled"):
            runner.configure_internal_format(npu)
    else:
        assert runner.configure_internal_format(npu) is True


def test_runner_dry_run_and_command_forwarding(runner, tmp_path, capsys):
    options = [
        "--quant-model",
        "unused",
        "--output",
        str(tmp_path / "run"),
        "--tokens",
        "32",
        "8192",
        "--seeds",
        "0",
        "1",
        "--panel-k",
        "256",
        "--programs",
        "20",
        "--check-only",
        "--dry-run",
    ]
    runner.main(options)
    commands = json.loads(capsys.readouterr().out)["commands"]
    assert len(commands) == 4 and not (tmp_path / "run").exists()
    assert all("--check-only" in command for command in commands)
    assert all(command[command.index("--panel-k") + 1] == "256" for command in commands)
    assert all(command[command.index("--programs") + 1] == "20" for command in commands)


def test_runner_rotates_timing_and_computes_ratios(runner):
    args = runner.parse_args(["--quant-model", "unused", "--output", "unused", "--repeats", "3"])
    args.current_mode = "graph"
    calls = []

    def timer(function, *positional, **kwargs):
        calls.append(function)
        return {"composition": 2, "v1": 4, "v2": 1}[function]

    measurements = runner.measure({name: name for name in ("composition", "v1", "v2")}, args, timer)
    assert calls == ["composition", "v1", "v2", "v1", "v2", "composition", "v2", "composition", "v1"]
    report = {"T": 8192, "seed": 0, "timings": {"graph": {"prequantized": measurements}}}
    rows = list(runner.timing_rows(report))
    assert rows[-1]["speedup_vs_composition"] == 2
    assert rows[-1]["speedup_vs_v1"] == 4


def test_runner_preserves_failed_run_and_stops(runner, tmp_path, monkeypatch):
    calls = []

    def fail(*args):
        calls.append(args)
        raise RuntimeError("correctness gate failed")

    monkeypatch.setattr(runner, "run_worker", fail)
    output = tmp_path / "run"
    options = ["--quant-model", str(tmp_path), "--output", str(output), "--tokens", "32", "8192"]
    with pytest.raises(RuntimeError, match="gate failed"):
        runner.main(options)
    result = json.loads((output / "results.json").read_text())
    assert result["run_status"] == "failed" and not result["reports"]
    assert len(calls) == 1
    with pytest.raises(FileExistsError):
        runner.main(options)
