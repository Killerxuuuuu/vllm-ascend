# SPDX-License-Identifier: Apache-2.0
"""A3 structural experiment: persistent tiles, bounded K lookahead, one acc.

Fully tiled shapes use wide panels; boundary shapes load dot-width operands.
Physical L1/L0 placement and overlap must be verified in IR/profiling.
WKN512R has a separate opt-in serving binding; V1 defaults are unchanged.
"""

from dataclasses import dataclass

import torch
import torch_npu
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.transpose_quant_batch_matmul import PreparedDynamicWoA, PreparedTQBMM
from vllm_ascend.ops.triton.triton_utils import extract_slice, insert_slice

MAX_LOGICAL_ACCUMULATOR_BYTES = 64 * 1024
MAX_PANEL_K = 512
GROUP_SIZE_M = 4
# Experimental macro only. For a 128x128 INT8 output tile LocalMmad's
# 32-KiB half of each L0 operand buffer holds 256 K elements per row.
L0_PAIR_CONTROL_TILE = (128, 128, 128)
L0_PAIR_PANEL_K = 512
L0_QUAD_PANEL_K = 1024
# Opt-in probes only: 128 KiB per INT32 accumulator.
WIDE_MN = (128, 256)
WIDE_PROGRAMS = 24
WIDE_R_SUPPLY = ("WKN512RW", "WKN512RWL", "WKN512RWL2", "WKN512RA", "WKN512RAW", "WKN512RA512")
WIDE_R_SPLIT = ("WKN512RN64", "WKN512RAN64", "WKN512RK64", "WKN512RAK64")
MAX_SUPPLY_LOOKAHEAD_K = 4096  # At most 16 statically scheduled NK weight panels.
WIDE_R_EXPERIMENTS = (
    "WKN512RU2", "WKN512RU4", "WKN512RU8",
    "WKN512RS", "WKN512RSU2", "WKN512RSU4", "WKN512RSU8",
)
WIDE_PERSISTENT = (
    "PWK512R", "PWK512R2", "PWK512F",
    "WKN512R", "WKN512R2", "WKN512F", "WKN512V", "WKN512FV",
)
ASYM_TILE = (*WIDE_MN, 128)
ASYM_A_K = 1024
ASYM_B_K = 256
ASYM_PROBES = ("PA", "PAK", "AN", "AKN")


def wide_dot_tile(variant):
    """Output tile and dot K. N-split probes issue two half-width dots."""
    if variant in ("PWK256", "WKN256", "WKN512RA", "WKN512RAW"):
        return (*WIDE_MN, 256)
    if variant in ("PWK512", "WKN512", *WIDE_PERSISTENT, *WIDE_R_EXPERIMENTS, *WIDE_R_SUPPLY, *WIDE_R_SPLIT):
        return (*WIDE_MN, 512)
    return None


def wide_schedule(variant, tiles_per_group):
    """Static launch options shared by the binding and the benchmark report."""
    if variant in WIDE_R_SPLIT:
        _, bn, bk = wide_dot_tile(variant)
        split_n = variant.endswith("N64")
        return dict(
            PROGRAMS=min(WIDE_PROGRAMS, tiles_per_group),
            AK=ASYM_A_K if variant.startswith("WKN512RA") else bk,
            WN=bn // 2 if split_n else bn,
            WK=bk if split_n else bk // 2,
        )
    if variant in WIDE_R_SUPPLY:
        return dict(
            PROGRAMS=min(WIDE_PROGRAMS, tiles_per_group),
            AK=ASYM_A_K if variant.startswith("WKN512RA") else wide_dot_tile(variant)[2],
            LOOKAHEAD=variant in ("WKN512RWL", "WKN512RAW"),
            PAIR_LOOKAHEAD=variant == "WKN512RWL2",
        )
    if variant in WIDE_R_EXPERIMENTS:
        return dict(
            PROGRAMS=min(WIDE_PROGRAMS, tiles_per_group),
            UNROLL=int(variant[-1]) if "U" in variant else 1,
            SPECIALIZE=variant.startswith("WKN512RS"),
        )
    if variant not in WIDE_PERSISTENT:
        return None
    return dict(
        PROGRAMS=min(WIDE_PROGRAMS, tiles_per_group),
        PAIR=not variant.endswith("R"),
        PREFETCH=variant.endswith(("F", "FV")),
        DEFER_STORE=variant.endswith("V"),
    )


@triton.jit
def _v2_coordinates(
    tile,
    T: tl.constexpr,
    N: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    GROUP_M: tl.constexpr = GROUP_SIZE_M,
):
    num_m = tl.cdiv(T, BM)
    num_n = tl.cdiv(N, BN)
    window = GROUP_M * num_n
    first_m = (tile // window) * GROUP_M
    active_m = tl.minimum(num_m - first_m, GROUP_M)
    row_tile = first_m + (tile % window) % active_m
    col_tile = (tile % window) // active_m
    rows = (row_tile * BM + tl.arange(0, BM)).to(tl.int64)
    cols = (col_tile * BN + tl.arange(0, BN)).to(tl.int64)
    return rows, cols


@triton.jit
def _v2_load_operands(
    x_ptr,
    w_ptr,
    rows,
    cols,
    group,
    start_k,
    T: tl.constexpr,
    K: tl.constexpr,
    N: tl.constexpr,
    SXT: tl.constexpr,
    SXG: tl.constexpr,
    SXK: tl.constexpr,
    SWG: tl.constexpr,
    SWK: tl.constexpr,
    SWN: tl.constexpr,
    WIDTH_K: tl.constexpr,
):
    # Reconstruct every GM address from immutable bases and absolute K.
    k = start_k + tl.arange(0, WIDTH_K).to(tl.int64)
    x_address = x_ptr + rows[:, None] * SXT + group * SXG + k[None, :] * SXK
    w_address = w_ptr + group * SWG + k[:, None] * SWK + cols[None, :] * SWN
    a = tl.load(x_address, mask=(rows[:, None] < T) & (k[None, :] < K), other=0)
    b = tl.load(w_address, mask=(k[:, None] < K) & (cols[None, :] < N), other=0)
    return a, b


@triton.jit
def _v2_dot_full_panel(a_panel, b_panel, acc, DOT_K: tl.constexpr, PANEL_K: tl.constexpr):
    if PANEL_K == DOT_K:
        return tl.dot(a_panel, b_panel, acc, out_dtype=tl.int32)
    else:
        for micro in tl.static_range(PANEL_K // DOT_K):
            a = extract_slice(a_panel, (0, micro * DOT_K), (a_panel.shape[0], DOT_K), (1, 1))
            b = extract_slice(b_panel, (micro * DOT_K, 0), (DOT_K, b_panel.shape[1]), (1, 1))
            acc = tl.dot(a, b, acc, out_dtype=tl.int32)
        return acc


@triton.jit
def _v2_accumulate_panel(
    x_ptr,
    w_ptr,
    rows,
    cols,
    group,
    start_k,
    acc,
    T: tl.constexpr,
    K: tl.constexpr,
    N: tl.constexpr,
    SXT: tl.constexpr,
    SXG: tl.constexpr,
    SXK: tl.constexpr,
    SWG: tl.constexpr,
    SWK: tl.constexpr,
    SWN: tl.constexpr,
    DOT_K: tl.constexpr,
    PANEL_K: tl.constexpr,
    ACTIVE_K: tl.constexpr,
    PREFETCH: tl.constexpr,
    WIDE: tl.constexpr,
):
    if WIDE:
        # Preserve the original bulk loads and full-panel lookahead on the
        # aligned path, including the single unpaired full panel at the end.
        a_panel, b_panel = _v2_load_operands(
            x_ptr, w_ptr, rows, cols, group, start_k, T, K, N, SXT, SXG, SXK, SWG, SWK, SWN, PANEL_K
        )
        if ACTIVE_K == 2 * PANEL_K:
            a_next_panel, b_next_panel = _v2_load_operands(
                x_ptr, w_ptr, rows, cols, group, start_k + PANEL_K, T, K, N, SXT, SXG, SXK, SWG, SWK, SWN, PANEL_K
            )
        acc = _v2_dot_full_panel(a_panel, b_panel, acc, DOT_K, PANEL_K)
        if ACTIVE_K == 2 * PANEL_K:
            acc = _v2_dot_full_panel(a_next_panel, b_next_panel, acc, DOT_K, PANEL_K)
    else:
        # Never slice a wider loaded tensor or carry operand buffers around the K
        # loop. Each dot sees its native A[BM,DOT_K], B[DOT_K,BN] directly from GM.
        micro_tiles: tl.constexpr = (ACTIVE_K + DOT_K - 1) // DOT_K
        issue_width: tl.constexpr = 2 if PREFETCH else 1
        for part in tl.static_range(micro_tiles // issue_width):
            k0 = start_k + part * issue_width * DOT_K
            a, b = _v2_load_operands(x_ptr, w_ptr, rows, cols, group, k0, T, K, N, SXT, SXG, SXK, SWG, SWK, SWN, DOT_K)
            if PREFETCH:
                a_next, b_next = _v2_load_operands(
                    x_ptr, w_ptr, rows, cols, group, k0 + DOT_K, T, K, N, SXT, SXG, SXK, SWG, SWK, SWN, DOT_K
                )
            acc = tl.dot(a, b, acc, out_dtype=tl.int32)
            if PREFETCH:
                acc = tl.dot(a_next, b_next, acc, out_dtype=tl.int32)
        if PREFETCH and micro_tiles % 2:
            a_last, b_last = _v2_load_operands(
                x_ptr,
                w_ptr,
                rows,
                cols,
                group,
                start_k + (micro_tiles - 1) * DOT_K,
                T,
                K,
                N,
                SXT,
                SXG,
                SXK,
                SWG,
                SWK,
                SWN,
                DOT_K,
            )
            acc = tl.dot(a_last, b_last, acc, out_dtype=tl.int32)
    return acc


@triton.jit
def _transpose_quant_batch_matmul_v2_kernel(
    x_ptr,
    w_ptr,
    sx_ptr,
    sw_ptr,
    y_ptr,
    T: tl.constexpr,
    G: tl.constexpr,
    K: tl.constexpr,
    N: tl.constexpr,
    SXT: tl.constexpr,
    SXG: tl.constexpr,
    SXK: tl.constexpr,
    SWG: tl.constexpr,
    SWK: tl.constexpr,
    SWN: tl.constexpr,
    SSXT: tl.constexpr,
    SSXG: tl.constexpr,
    SSWG: tl.constexpr,
    SSWN: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    DOT_K: tl.constexpr,
    PANEL_K: tl.constexpr,
    PROGRAMS: tl.constexpr,
    PREFETCH: tl.constexpr,
):
    pid = tl.program_id(0)
    group = tl.program_id(1).to(tl.int64)
    num_tiles: tl.constexpr = ((T + BM - 1) // BM) * ((N + BN - 1) // BN)
    # Shape specialization, not a runtime branch per tile. With ragged M/N
    # even a full K panel contains masked rows/columns in the persistent loop.
    # Combine constexpr booleans with binary operators: the A3 frontend
    # rejects a single Python BoolOp with three operands before TTIR exists.
    wide: tl.constexpr = (T % BM == 0) & (N % BN == 0) & (K % PANEL_K == 0)
    step_k: tl.constexpr = 2 * PANEL_K if PREFETCH else PANEL_K
    full_steps: tl.constexpr = K // step_k
    tail_k: tl.constexpr = K % step_k
    for tile in range(pid, num_tiles, PROGRAMS):
        rows, cols = _v2_coordinates(tile, T, N, BM, BN)
        acc = tl.zeros((BM, BN), dtype=tl.int32)
        if full_steps:
            for step in range(full_steps):
                acc = _v2_accumulate_panel(
                    x_ptr,
                    w_ptr,
                    rows,
                    cols,
                    group,
                    step * step_k,
                    acc,
                    T,
                    K,
                    N,
                    SXT,
                    SXG,
                    SXK,
                    SWG,
                    SWK,
                    SWN,
                    DOT_K,
                    PANEL_K,
                    step_k,
                    PREFETCH,
                    wide,
                )
        if tail_k:
            acc = _v2_accumulate_panel(
                x_ptr,
                w_ptr,
                rows,
                cols,
                group,
                full_steps * step_k,
                acc,
                T,
                K,
                N,
                SXT,
                SXG,
                SXK,
                SWG,
                SWK,
                SWN,
                DOT_K,
                PANEL_K,
                tail_k,
                PREFETCH,
                wide,
            )
        sx = tl.load(sx_ptr + rows * SSXT + group * SSXG, mask=rows < T, other=0)
        sw = tl.load(sw_ptr + group * SSWG + cols * SSWN, mask=cols < N, other=0)
        result = (acc.to(tl.float32) * sw[None, :]) * sx[:, None]
        address = y_ptr + (rows[:, None] * G + group) * N + cols[None, :]
        tl.store(address, result.to(y_ptr.dtype.element_ty), mask=(rows[:, None] < T) & (cols[None, :] < N))


def validate_v2_options(block_shape, panel_k, prefetch, programs):
    if len(block_shape) != 3 or any(type(v) is not int or v < 16 or v > 128 or v & (v - 1) for v in block_shape):
        raise ValueError("V2 dot tiles must be powers of two in [16,128]")
    bm, bn, dot_k = block_shape
    if dot_k < 32:
        raise ValueError("V2 INT8 dot K must be >=32")
    if type(panel_k) is not int or panel_k > MAX_PANEL_K or panel_k not in (dot_k, 2 * dot_k, 4 * dot_k):
        raise ValueError("V2 panel K must be 1/2/4 times dot K and <=512")
    if bm * bn * 4 > MAX_LOGICAL_ACCUMULATOR_BYTES:
        raise ValueError("V2 logical accumulator exceeds the 64 KiB experimental budget")
    if type(prefetch) is not bool:
        raise TypeError("V2 prefetch must be bool")
    if type(programs) is not int or programs < 0:
        raise ValueError("V2 programs must be 0 (query AIC cores) or a positive integer")


def _v2_programs(device, requested):
    if requested:
        return requested
    # Same A2/A3 property used by Triton-Ascend's persistent-matmul tutorial.
    from triton.runtime import driver

    properties = driver.active.utils.get_device_properties(device.index)
    cores = properties.get("num_aicore")
    if type(cores) is not int or cores <= 0:
        raise RuntimeError("Cannot query num_aicore; pass an explicit --programs value")
    return cores


@dataclass(frozen=True)
class V2Config:
    block_shape: tuple = (64, 64, 64)
    panel_k: int = 128
    prefetch: bool = True
    programs: int = 0
    num_stages: int = 2

    def __post_init__(self):
        object.__setattr__(self, "block_shape", tuple(self.block_shape))
        validate_v2_options(self.block_shape, self.panel_k, self.prefetch, self.programs)
        if type(self.num_stages) is not int or self.num_stages not in (1, 2):
            raise ValueError("V2 num_stages must be 1 or 2")


def _launch_v2(arguments, config, cores):
    tokens, groups, _, columns = arguments[5:9]
    if not tokens:
        return
    bm, bn, dot_k = config.block_shape
    programs = min(cores, triton.cdiv(tokens, bm) * triton.cdiv(columns, bn))
    _transpose_quant_batch_matmul_v2_kernel[(programs, groups)](
        *arguments,
        BM=bm,
        BN=bn,
        DOT_K=dot_k,
        PANEL_K=config.panel_k,
        PROGRAMS=programs,
        PREFETCH=config.prefetch,
        num_stages=config.num_stages,
    )


@triton.jit
def _transpose_quant_batch_matmul_v2_kernel_macro(
    x_ptr,
    w_ptr,
    sx_ptr,
    sw_ptr,
    y_ptr,
    T: tl.constexpr,
    G: tl.constexpr,
    K: tl.constexpr,
    N: tl.constexpr,
    SXT: tl.constexpr,
    SXG: tl.constexpr,
    SXK: tl.constexpr,
    SWG: tl.constexpr,
    SWK: tl.constexpr,
    SWN: tl.constexpr,
    SSXT: tl.constexpr,
    SSXG: tl.constexpr,
    SSWG: tl.constexpr,
    SSWN: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    TILE_MAJOR_W: tl.constexpr = False,
    W_LOOKAHEAD: tl.constexpr = False,
):
    # One program owns one output rectangle. Subblocks of this wider dot
    # consume common A rows/B columns, rather than reloading them per small tile.
    pid = tl.program_id(0)
    group = tl.program_id(1).to(tl.int64)
    ntiles: tl.constexpr = (N + BN - 1) // BN
    m0 = (pid // ntiles) * BM
    n0 = (pid % ntiles) * BN
    a0 = tl.make_block_ptr(x_ptr + group * SXG, (T, K), (SXT, SXK), (m0, 0), (BM, BK), (1, 0))
    kn_layout: tl.constexpr = TILE_MAJOR_W | (SWN == 1)
    if TILE_MAJOR_W:
        # Physical [G, ceil(N/BN), K, BN]. A single K step now spans
        # BK contiguous rows of BN bytes; the last N tile is zero padded.
        panel = w_ptr + (group * ntiles + pid % ntiles) * K * BN
        b0 = tl.make_block_ptr(panel, (K, BN), (BN, 1), (0, 0), (BK, BN), (1, 0))
    elif SWN == 1:
        b0 = tl.make_block_ptr(w_ptr + group * SWG, (K, N), (SWK, SWN), (0, n0), (BK, BN), (1, 0))
    else:
        # Physical [N,K] view: the contiguous dimension is last on both input DMAs.
        b0 = tl.make_block_ptr(w_ptr + group * SWG, (N, K), (SWN, SWK), (n0, 0), (BN, BK), (1, 0))
    acc = tl.zeros((BM, BN), dtype=tl.int32)
    if W_LOOKAHEAD:
        # J: tile-major W is padded in N and K is a multiple of BK. Prime
        # one W panel, request its successor before consuming it, then drain.
        # The backend owns physical scheduling; this requests, not forces, overlap.
        w_current = tl.load(b0)
        # Do not carry a CBUF tile through scf.for: BiSheng lowers the
        # incoming and yielded W to different memref ranks. For Wo_a this
        # expands three lookahead steps (K=4096, BK=1024), then the drain.
        for step in tl.static_range(K // BK - 1):
            ap = tl.advance(a0, (0, step * BK))
            if T % BM == 0:
                a = tl.load(ap)
            else:
                a = tl.load(ap, boundary_check=(0, 1), padding_option="zero")
            w_next = tl.load(tl.advance(b0, ((step + 1) * BK, 0)))
            acc = tl.dot(a, w_current, acc, out_dtype=tl.int32)
            w_current = w_next
        ap = tl.advance(a0, (0, K - BK))
        if T % BM == 0:
            a = tl.load(ap)
        else:
            a = tl.load(ap, boundary_check=(0, 1), padding_option="zero")
        acc = tl.dot(a, w_current, acc, out_dtype=tl.int32)
    else:
        for step in range((K + BK - 1) // BK):
            k0 = step * BK
            # Absolute advances; do not carry a block pointer or an NZ panel through the loop.
            ap = tl.advance(a0, (0, k0))
            if (T % BM == 0) & (K % BK == 0):
                a = tl.load(ap)
            else:
                a = tl.load(ap, boundary_check=(0, 1), padding_option="zero")
            if kn_layout:
                bp = tl.advance(b0, (k0, 0))
            else:
                bp = tl.advance(b0, (0, k0))
            if (N % BN == 0) & (K % BK == 0):
                b = tl.load(bp)
            else:
                b = tl.load(bp, boundary_check=(0, 1), padding_option="zero")
            if not kn_layout:
                b = tl.trans(b)
            acc = tl.dot(a, b, acc, out_dtype=tl.int32)

    cols = n0.to(tl.int64) + tl.arange(0, BN)
    sw = tl.load(sw_ptr + group * SSWG + cols * SSWN, mask=cols < N, other=0)
    # Like the Ascend Triton matmul tutorial, convert/write row slices rather
    # than materializing a second full macro tile of FP32 epilogue values.
    half_m: tl.constexpr = BM // 2
    for part in tl.static_range(2):
        rows = m0.to(tl.int64) + part * half_m + tl.arange(0, half_m)
        sx = tl.load(sx_ptr + rows * SSXT + group * SSXG, mask=rows < T, other=0)
        sub = extract_slice(acc, (part * half_m, 0), (half_m, BN), (1, 1))
        result = (sub.to(tl.float32) * sw[None, :]) * sx[:, None]
        address = y_ptr + (rows[:, None] * G + group) * N + cols[None, :]
        tl.store(address, result.to(y_ptr.dtype.element_ty), mask=(rows[:, None] < T) & (cols[None, :] < N))


@triton.jit
def _transpose_quant_batch_matmul_v2_kernel_macro_probe(
    x_ptr, w_ptr, sx_ptr, sw_ptr, y_ptr,
    T: tl.constexpr, G: tl.constexpr, K: tl.constexpr, N: tl.constexpr,
    SXT: tl.constexpr, SXG: tl.constexpr, SXK: tl.constexpr,
    SSXT: tl.constexpr, SSXG: tl.constexpr, SSWG: tl.constexpr, SSWN: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    PANEL_NK: tl.constexpr, RAW_INT: tl.constexpr, DIRECT: tl.constexpr,
    GROUP_M: tl.constexpr = 1, EARLY_SCALES: tl.constexpr = False,
):
    # One source dot per pair of panels. The backend chooses physical MMADs.
    pid = tl.program_id(0)
    group = tl.program_id(1).to(tl.int64)
    nt: tl.constexpr = (N + BN - 1) // BN
    if GROUP_M > 1:
        # Nearby programs reuse the same W panel across GROUP_M row tiles.
        # The last window can have fewer rows; never wrap into the next group.
        mt: tl.constexpr = (T + BM - 1) // BM
        window: tl.constexpr = GROUP_M * nt
        start_m = (pid // window) * GROUP_M
        if mt % GROUP_M == 0:
            tile_m = start_m + (pid % GROUP_M)
            tile_n = (pid % window) // GROUP_M
        else:
            active_m = tl.minimum(mt - start_m, GROUP_M)
            tile_m = start_m + (pid % window) % active_m
            tile_n = (pid % window) // active_m
    else:
        tile_m = pid // nt
        tile_n = pid % nt
    m0 = tile_m * BM
    n0 = tile_n * BN
    if EARLY_SCALES:
        # Only two vectors, never a full FP32 scale tile. Keep the same
        # multiplication order; scheduling their DMA is up to the backend.
        scale_rows = m0.to(tl.int64) + tl.arange(0, BM)
        scale_cols = n0.to(tl.int64) + tl.arange(0, BN)
        early_sx = tl.load(sx_ptr + scale_rows * SSXT + group * SSXG, mask=scale_rows < T, other=0)
        early_sw = tl.load(sw_ptr + group * SSWG + scale_cols * SSWN, mask=scale_cols < N, other=0)
    a0 = tl.make_block_ptr(x_ptr + group * SXG, (T, K), (SXT, SXK), (m0, 0), (BM, BK), (1, 0))
    panel = w_ptr + (group * nt + tile_n) * K * BN
    if PANEL_NK:
        # Flatten [K/BK, BN, BK] into rows, with BK consecutive bytes per row.
        b0 = tl.make_block_ptr(panel, (K // BK * BN, BK), (BK, 1), (0, 0), (BN, BK), (1, 0))
    else:
        b0 = tl.make_block_ptr(panel, (K, BN), (BN, 1), (0, 0), (BK, BN), (1, 0))
    acc = tl.zeros((BM, BN), dtype=tl.int32)
    for step in range(K // BK):
        ap = tl.advance(a0, (0, step * BK))
        if T % BM == 0:
            a = tl.load(ap)
        else:
            a = tl.load(ap, boundary_check=(0, 1), padding_option="zero")
        # K is divisible by BK, and W was zero-padded in N before packing.
        if PANEL_NK:
            b = tl.trans(tl.load(tl.advance(b0, (step * BN, 0))))
        else:
            b = tl.load(tl.advance(b0, (step * BK, 0)))
        acc = tl.dot(a, b, acc, out_dtype=tl.int32)

    cols = n0.to(tl.int64) + tl.arange(0, BN)
    if RAW_INT:
        rows = m0.to(tl.int64) + tl.arange(0, BM)
        out = y_ptr + (rows[:, None] * G + group) * N + cols[None, :]
        tl.store(out, acc, mask=(rows[:, None] < T) & (cols[None, :] < N))
    else:
        if EARLY_SCALES:
            sw = early_sw
        else:
            sw = tl.load(sw_ptr + group * SSWG + cols * SSWN, mask=cols < N, other=0)
        if DIRECT:
            rows = m0.to(tl.int64) + tl.arange(0, BM)
            if EARLY_SCALES:
                sx = early_sx
            else:
                sx = tl.load(sx_ptr + rows * SSXT + group * SSXG, mask=rows < T, other=0)
            result = (acc.to(tl.float32) * sw[None, :]) * sx[:, None]
            out = y_ptr + (rows[:, None] * G + group) * N + cols[None, :]
            tl.store(out, result.to(y_ptr.dtype.element_ty), mask=(rows[:, None] < T) & (cols[None, :] < N))
        else:
            half_m: tl.constexpr = BM // 2
            for part in tl.static_range(2):
                rows = m0.to(tl.int64) + part * half_m + tl.arange(0, half_m)
                sx = tl.load(sx_ptr + rows * SSXT + group * SSXG, mask=rows < T, other=0)
                sub = extract_slice(acc, (part * half_m, 0), (half_m, BN), (1, 1))
                result = (sub.to(tl.float32) * sw[None, :]) * sx[:, None]
                out = y_ptr + (rows[:, None] * G + group) * N + cols[None, :]
                tl.store(out, result.to(y_ptr.dtype.element_ty), mask=(rows[:, None] < T) & (cols[None, :] < N))


@triton.jit
def _v2_wide_load(
    x, w, tile, step, T: tl.constexpr, K: tl.constexpr, NT: tl.constexpr,
    SXT: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    # X is unit-stride along K; packed W is [Nt, K/BK, BN, BK] per group.
    ap = tl.make_block_ptr(x, (T, K), (SXT, 1), (tile // NT * BM, step * BK), (BM, BK), (1, 0))
    panel = w + (tile % NT).to(tl.int64) * K * BN
    bp = tl.make_block_ptr(panel, (K // BK * BN, BK), (BK, 1), (step * BN, 0), (BN, BK), (1, 0))
    if T % BM == 0:
        a = tl.load(ap)
    else:
        a = tl.load(ap, boundary_check=(0, 1), padding_option="zero")
    return a, tl.load(bp)


@triton.jit
def _v2_wide_reduce(
    x, w, tile, acc, BEGIN: tl.constexpr, END: tl.constexpr,
    T: tl.constexpr, K: tl.constexpr, NT: tl.constexpr, SXT: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    for step in range(BEGIN, END):
        a, b = _v2_wide_load(x, w, tile, step, T, K, NT, SXT, BM, BN, BK)
        acc = tl.dot(a, tl.trans(b), acc, out_dtype=tl.int32)
    return acc


@triton.jit
def _v2_wide_store(
    sx, sw, y, tile, acc, T: tl.constexpr, G: tl.constexpr, N: tl.constexpr, NT: tl.constexpr,
    SSXT: tl.constexpr, SSWN: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, RAW_INT: tl.constexpr,
):
    rows = (tile // NT * BM).to(tl.int64) + tl.arange(0, BM)
    cols = (tile % NT * BN).to(tl.int64) + tl.arange(0, BN)
    out = y + rows[:, None] * G * N + cols[None, :]
    valid = (rows[:, None] < T) & (cols[None, :] < N)
    if RAW_INT:
        tl.store(out, acc, mask=valid)
    else:
        ws = tl.load(sw + cols * SSWN, mask=cols < N, other=0)
        xs = tl.load(sx + rows * SSXT, mask=rows < T, other=0)
        result = (acc.to(tl.float32) * ws[None, :]) * xs[:, None]
        tl.store(out, result.to(y.dtype.element_ty), mask=valid)


@triton.jit
def _transpose_quant_batch_matmul_v2_kernel_macro_probe_persistent(
    x_ptr, w_ptr, sx_ptr, sw_ptr, y_ptr,
    T: tl.constexpr, G: tl.constexpr, K: tl.constexpr, N: tl.constexpr,
    SXT: tl.constexpr, SXG: tl.constexpr, SXK: tl.constexpr,
    SSXT: tl.constexpr, SSXG: tl.constexpr, SSWG: tl.constexpr, SSWN: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, RAW_INT: tl.constexpr,
    PROGRAMS: tl.constexpr, PAIR: tl.constexpr, PREFETCH: tl.constexpr, DEFER_STORE: tl.constexpr,
):
    pid = tl.program_id(0)
    group = tl.program_id(1).to(tl.int64)
    nt: tl.constexpr = (N + BN - 1) // BN
    tiles: tl.constexpr = ((T + BM - 1) // BM) * nt
    steps: tl.constexpr = K // BK
    pair_end: tl.constexpr = tiles // (2 * PROGRAMS) * (2 * PROGRAMS) if PAIR else 0
    x = x_ptr + group * SXG
    w = w_ptr + group * nt * K * BN
    sx = sx_ptr + group * SSXG
    sw = sw_ptr + group * SSWG
    y = y_ptr + group * N

    # Only pair complete waves. No panel, pending store or accumulator crosses
    # an outer loop backedge, and there is no speculative load past the grid.
    if pair_end:
        for wave in range(0, pair_end, 2 * PROGRAMS):
            tile = pid + wave
            nxt = tile + PROGRAMS
            acc = tl.zeros((BM, BN), dtype=tl.int32)
            acc = _v2_wide_reduce(x, w, tile, acc, 0, steps - 1, T, K, nt, SXT, BM, BN, BK)
            a, b = _v2_wide_load(x, w, tile, steps - 1, T, K, nt, SXT, BM, BN, BK)
            if PREFETCH:
                next_a, next_b = _v2_wide_load(x, w, nxt, 0, T, K, nt, SXT, BM, BN, BK)
            acc = tl.dot(a, tl.trans(b), acc, out_dtype=tl.int32)
            if DEFER_STORE:
                # Let the previous tile leave INT32 before starting the next
                # reduction. Only the scale and store are delayed, not K sums.
                pending = acc.to(tl.float32)
            else:
                _v2_wide_store(sx, sw, y, tile, acc, T, G, N, nt, SSXT, SSWN, BM, BN, RAW_INT)
            if not PREFETCH:
                next_a, next_b = _v2_wide_load(x, w, nxt, 0, T, K, nt, SXT, BM, BN, BK)
            other = tl.zeros((BM, BN), dtype=tl.int32)
            other = tl.dot(next_a, tl.trans(next_b), other, out_dtype=tl.int32)
            if DEFER_STORE:
                _v2_wide_store(sx, sw, y, tile, pending, T, G, N, nt, SSXT, SSWN, BM, BN, RAW_INT)
            other = _v2_wide_reduce(x, w, nxt, other, 1, steps, T, K, nt, SXT, BM, BN, BK)
            _v2_wide_store(sx, sw, y, nxt, other, T, G, N, nt, SSXT, SSWN, BM, BN, RAW_INT)

    # R runs this loop alone. R2/F/V/FV drain up to two unpaired waves here.
    if pair_end < tiles:
        for offset in range(pair_end, tiles - pid, PROGRAMS):
            tail = pid + offset
            last = tl.zeros((BM, BN), dtype=tl.int32)
            last = _v2_wide_reduce(x, w, tail, last, 0, steps, T, K, nt, SXT, BM, BN, BK)
            _v2_wide_store(sx, sw, y, tail, last, T, G, N, nt, SSXT, SSWN, BM, BN, RAW_INT)


@triton.jit
def _v2_supply_x(a0, step, T: tl.constexpr, BM: tl.constexpr, AK: tl.constexpr):
    ap = tl.advance(a0, (0, step * AK))
    if T % BM == 0:
        return tl.load(ap)
    else:
        return tl.load(ap, boundary_check=(0, 1), padding_option="zero")


@triton.jit
def _v2_supply_dot(a, w, acc, PART: tl.constexpr, BM: tl.constexpr, AK: tl.constexpr, BK: tl.constexpr):
    # NK weight panels are already dot-sized. Only the larger X panel is sliced.
    if AK == BK:
        lhs = a
    else:
        lhs = extract_slice(a, (0, PART * BK), (BM, BK), (1, 1))
    return tl.dot(lhs, tl.trans(w), acc, out_dtype=tl.int32)


@triton.jit
def _transpose_quant_batch_matmul_v2_kernel_macro_probe_r_split(
    x_ptr, w_ptr, sx_ptr, sw_ptr, y_ptr,
    T: tl.constexpr, G: tl.constexpr, K: tl.constexpr, N: tl.constexpr,
    SXT: tl.constexpr, SXG: tl.constexpr, SXK: tl.constexpr,
    SSXT: tl.constexpr, SSXG: tl.constexpr, SSWG: tl.constexpr, SSWN: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    PROGRAMS: tl.constexpr, AK: tl.constexpr, WN: tl.constexpr, WK: tl.constexpr,
):
    # One persistent tile still covers BN columns. Each BK step reads two
    # contiguous 64 KiB panels from [K/WK, BN, WK], prepared outside capture.
    tl.static_assert(2 * WN * WK == BN * BK)
    tl.static_assert(K % AK == 0)
    tl.static_assert(AK % BK == 0)
    pid = tl.program_id(0)
    group = tl.program_id(1).to(tl.int64)
    nt: tl.constexpr = (N + BN - 1) // BN
    tiles: tl.constexpr = ((T + BM - 1) // BM) * nt
    parts: tl.constexpr = AK // BK
    x = x_ptr + group * SXG
    sx = sx_ptr + group * SSXG
    sw = sw_ptr + group * SSWG
    y = y_ptr + group * N
    for offset in range(0, tiles - pid, PROGRAMS):
        tile = pid + offset
        panel = w_ptr + (group * nt + tile % nt) * K * BN
        a0 = tl.make_block_ptr(x, (T, K), (SXT, SXK), (tile // nt * BM, 0), (BM, AK), (1, 0))
        b0 = tl.make_block_ptr(panel, (K // WK * BN, WK), (WK, 1), (0, 0), (WN, WK), (1, 0))
        acc = tl.zeros((BM, WN), dtype=tl.int32)
        if WN < BN:
            right = tl.zeros((BM, WN), dtype=tl.int32)
        for step in range(K // AK):
            a = _v2_supply_x(a0, step, T, BM, AK)
            for part in tl.static_range(parts):
                row = (step * parts + part) * (2 * WN)
                first = tl.load(tl.advance(b0, (row, 0)))
                if WN < BN:
                    # Independent column accumulators share the same X slice.
                    if AK == BK:
                        lhs = a
                    else:
                        lhs = extract_slice(a, (0, part * BK), (BM, BK), (1, 1))
                    acc = tl.dot(lhs, tl.trans(first), acc, out_dtype=tl.int32)
                    second = tl.load(tl.advance(b0, (row + WN, 0)))
                    right = tl.dot(lhs, tl.trans(second), right, out_dtype=tl.int32)
                else:
                    # Diagnostic: keep the full dot shape. insert_slice may
                    # introduce additional copies; this is not a zero-copy view.
                    second = tl.load(tl.advance(b0, (row + WN, 0)))
                    w = tl.zeros((BN, BK), dtype=tl.int8)
                    w = insert_slice(w, first, (0, 0), (BN, WK), (1, 1))
                    w = insert_slice(w, second, (0, WK), (BN, WK), (1, 1))
                    acc = _v2_supply_dot(a, w, acc, part, BM, AK, BK)
        if WN < BN:
            # Keep the padded tile pitch even when the last right half is empty.
            _v2_wide_store(sx, sw, y, tile * 2, acc, T, G, N, nt * 2, SSXT, SSWN, BM, WN, False)
            _v2_wide_store(sx, sw, y, tile * 2 + 1, right, T, G, N, nt * 2, SSXT, SSWN, BM, WN, False)
        else:
            _v2_wide_store(sx, sw, y, tile, acc, T, G, N, nt, SSXT, SSWN, BM, BN, False)


@triton.jit
def _transpose_quant_batch_matmul_v2_kernel_macro_probe_r_supply(
    x_ptr, w_ptr, sx_ptr, sw_ptr, y_ptr,
    T: tl.constexpr, G: tl.constexpr, K: tl.constexpr, N: tl.constexpr,
    SXT: tl.constexpr, SXG: tl.constexpr, SXK: tl.constexpr,
    SSXT: tl.constexpr, SSXG: tl.constexpr, SSWG: tl.constexpr, SSWN: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    PROGRAMS: tl.constexpr, AK: tl.constexpr, LOOKAHEAD: tl.constexpr, PAIR_LOOKAHEAD: tl.constexpr,
):
    pid = tl.program_id(0)
    group = tl.program_id(1).to(tl.int64)
    nt: tl.constexpr = (N + BN - 1) // BN
    tiles: tl.constexpr = ((T + BM - 1) // BM) * nt
    parts: tl.constexpr = AK // BK
    x = x_ptr + group * SXG
    sx = sx_ptr + group * SSXG
    sw = sw_ptr + group * SSWG
    y = y_ptr + group * N
    for offset in range(0, tiles - pid, PROGRAMS):
        tile = pid + offset
        panel = w_ptr + (group * nt + tile % nt) * K * BN
        a0 = tl.make_block_ptr(x, (T, K), (SXT, SXK), (tile // nt * BM, 0), (BM, AK), (1, 0))
        b0 = tl.make_block_ptr(panel, (K // BK * BN, BK), (BK, 1), (0, 0), (BN, BK), (1, 0))
        acc = tl.zeros((BM, BN), dtype=tl.int32)
        if PAIR_LOOKAHEAD:
            # RWL2: only the accumulator crosses the loop backedge. Issue W1
            # before dot0, then consume W1 before starting the next pair.
            tl.static_assert(AK == BK)
            tl.static_assert(K % (2 * BK) == 0)
            for base in range(0, K // BK, 2):
                w_first = tl.load(tl.advance(b0, (base * BN, 0)))
                x_first = _v2_supply_x(a0, base, T, BM, AK)
                w_second = tl.load(tl.advance(b0, ((base + 1) * BN, 0)))
                acc = _v2_supply_dot(x_first, w_first, acc, 0, BM, AK, BK)
                x_second = _v2_supply_x(a0, base + 1, T, BM, AK)
                acc = _v2_supply_dot(x_second, w_second, acc, 0, BM, AK, BK)
        elif LOOKAHEAD:
            # As in J, never carry a CBUF tensor through a dynamic loop backedge.
            # Prime once per output tile, including across X panel boundaries,
            # and consume the last W without issuing an out-of-range load.
            pending = tl.load(b0)
            for step in tl.static_range(K // AK):
                a = _v2_supply_x(a0, step, T, BM, AK)
                for part in tl.static_range(parts):
                    current = pending
                    if step * parts + part + 1 < K // BK:
                        pending = tl.load(tl.advance(b0, ((step * parts + part + 1) * BN, 0)))
                    acc = _v2_supply_dot(a, current, acc, part, BM, AK, BK)
        elif AK == BK:
            # RW: request the current W before X; no speculative load.
            for step in range(K // BK):
                w = tl.load(tl.advance(b0, (step * BN, 0)))
                a = _v2_supply_x(a0, step, T, BM, AK)
                acc = _v2_supply_dot(a, w, acc, 0, BM, AK, BK)
        else:
            # RA/RA512: one X panel feeds four/two whole NK panels.
            for step in range(K // AK):
                a = _v2_supply_x(a0, step, T, BM, AK)
                for part in tl.static_range(parts):
                    w = tl.load(tl.advance(b0, ((step * parts + part) * BN, 0)))
                    acc = _v2_supply_dot(a, w, acc, part, BM, AK, BK)
        _v2_wide_store(sx, sw, y, tile, acc, T, G, N, nt, SSXT, SSWN, BM, BN, False)


@triton.jit
def _v2_r_reduce(
    x, w, tile, T: tl.constexpr, K: tl.constexpr, NT: tl.constexpr, SXT: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, UNROLL: tl.constexpr,
):
    # Unroll consecutive panels, keeping a single ordered INT32 accumulation.
    steps: tl.constexpr = K // BK
    acc = tl.zeros((BM, BN), dtype=tl.int32)
    if UNROLL == 1:
        acc = _v2_wide_reduce(x, w, tile, acc, 0, steps, T, K, NT, SXT, BM, BN, BK)
    elif steps == UNROLL:
        for step in tl.static_range(UNROLL):
            a, b = _v2_wide_load(x, w, tile, step, T, K, NT, SXT, BM, BN, BK)
            acc = tl.dot(a, tl.trans(b), acc, out_dtype=tl.int32)
    else:
        for base in range(0, steps, UNROLL):
            for lane in tl.static_range(UNROLL):
                a, b = _v2_wide_load(x, w, tile, base + lane, T, K, NT, SXT, BM, BN, BK)
                acc = tl.dot(a, tl.trans(b), acc, out_dtype=tl.int32)
    return acc


@triton.jit
def _v2_r_full_tile(
    x, panel, sx, ws, y, row_tile, cols,
    T: tl.constexpr, K: tl.constexpr, N: tl.constexpr, SXT: tl.constexpr, SSXT: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, UNROLL: tl.constexpr,
):
    rows = row_tile * BM + tl.arange(0, BM)
    xs = tl.load(sx + rows.to(tl.int64) * SSXT)
    # The panel already points to this program's sole N tile (NT=1).
    acc = _v2_r_reduce(x, panel, row_tile, T, K, 1, SXT, BM, BN, BK, UNROLL)
    result = (acc.to(tl.float32) * ws[None, :]) * xs[:, None]
    tl.store(y + rows[:, None] * N + cols[None, :], result.to(y.dtype.element_ty))


@triton.jit
def _transpose_quant_batch_matmul_v2_kernel_macro_probe_r_unroll(
    x_ptr, w_ptr, sx_ptr, sw_ptr, y_ptr,
    T: tl.constexpr, G: tl.constexpr, K: tl.constexpr, N: tl.constexpr,
    SXT: tl.constexpr, SXG: tl.constexpr, SXK: tl.constexpr,
    SSXT: tl.constexpr, SSXG: tl.constexpr, SSWG: tl.constexpr, SSWN: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    PROGRAMS: tl.constexpr, UNROLL: tl.constexpr, SPECIALIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    nt: tl.constexpr = (N + BN - 1) // BN
    tiles: tl.constexpr = ((T + BM - 1) // BM) * nt
    if SPECIALIZE:
        # 24 programs advance by six rows of four N tiles. Keep W's address
        # and scale invariant across ten full waves and the 16-tile drain.
        waves: tl.constexpr = tiles // PROGRAMS
        row_step: tl.constexpr = PROGRAMS // nt
        first_row = pid // nt
        col = pid % nt
        cols = col * BN + tl.arange(0, BN)
        panel = w_ptr + col * K * BN
        ws = tl.load(sw_ptr + cols.to(tl.int64) * SSWN)
        for wave in range(waves):
            _v2_r_full_tile(
                x_ptr, panel, sx_ptr, ws, y_ptr, first_row + wave * row_step, cols,
                T, K, N, SXT, SSXT, BM, BN, BK, UNROLL,
            )
        if pid < tiles % PROGRAMS:
            _v2_r_full_tile(
                x_ptr, panel, sx_ptr, ws, y_ptr, first_row + waves * row_step, cols,
                T, K, N, SXT, SSXT, BM, BN, BK, UNROLL,
            )
    else:
        group = tl.program_id(1).to(tl.int64)
        x = x_ptr + group * SXG
        w = w_ptr + group * nt * K * BN
        sx = sx_ptr + group * SSXG
        sw = sw_ptr + group * SSWG
        y = y_ptr + group * N
        for offset in range(0, tiles - pid, PROGRAMS):
            tile = pid + offset
            acc = _v2_r_reduce(x, w, tile, T, K, nt, SXT, BM, BN, BK, UNROLL)
            _v2_wide_store(sx, sw, y, tile, acc, T, G, N, nt, SSXT, SSWN, BM, BN, False)


@triton.jit
def _transpose_quant_batch_matmul_v2_kernel_macro_probe_asymmetric(
    x_ptr, w_ptr, sx_ptr, sw_ptr, y_ptr,
    T: tl.constexpr, G: tl.constexpr, K: tl.constexpr, N: tl.constexpr,
    SXT: tl.constexpr, SXG: tl.constexpr, SXK: tl.constexpr,
    SSXT: tl.constexpr, SSXG: tl.constexpr, SSWG: tl.constexpr, SSWN: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, DOT_K: tl.constexpr,
    AK: tl.constexpr, BK: tl.constexpr, PANEL_NK: tl.constexpr, RAW_INT: tl.constexpr,
):
    # A single program owns all K reductions for a 128x256 output. The static
    # slices express reuse, not a promise of a particular MTE1 instruction.
    pid = tl.program_id(0)
    group = tl.program_id(1).to(tl.int64)
    nt: tl.constexpr = (N + BN - 1) // BN
    m0 = (pid // nt) * BM
    n0 = (pid % nt) * BN
    a0 = tl.make_block_ptr(x_ptr + group * SXG, (T, K), (SXT, SXK), (m0, 0), (BM, AK), (1, 0))
    panel = w_ptr + (group * nt + pid % nt) * K * BN
    if PANEL_NK:
        b0 = tl.make_block_ptr(panel, (K // BK * BN, BK), (BK, 1), (0, 0), (BN, BK), (1, 0))
    else:
        b0 = tl.make_block_ptr(panel, (K, BN), (BN, 1), (0, 0), (BK, BN), (1, 0))
    acc = tl.zeros((BM, BN), dtype=tl.int32)
    for step in range(K // AK):
        ap = tl.advance(a0, (0, step * AK))
        if T % BM == 0:
            a = tl.load(ap)
        else:
            a = tl.load(ap, boundary_check=(0, 1), padding_option="zero")
        for part in tl.static_range(AK // BK):
            if PANEL_NK:
                b = tl.load(tl.advance(b0, ((step * (AK // BK) + part) * BN, 0)))
            else:
                b = tl.load(tl.advance(b0, (step * AK + part * BK, 0)))
            for micro in tl.static_range(BK // DOT_K):
                lhs = extract_slice(a, (0, part * BK + micro * DOT_K), (BM, DOT_K), (1, 1))
                if PANEL_NK:
                    rhs = tl.trans(extract_slice(b, (0, micro * DOT_K), (BN, DOT_K), (1, 1)))
                else:
                    rhs = extract_slice(b, (micro * DOT_K, 0), (DOT_K, BN), (1, 1))
                acc = tl.dot(lhs, rhs, acc, out_dtype=tl.int32)

    rows = m0.to(tl.int64) + tl.arange(0, BM)
    cols = n0.to(tl.int64) + tl.arange(0, BN)
    out = y_ptr + (rows[:, None] * G + group) * N + cols[None, :]
    valid = (rows[:, None] < T) & (cols[None, :] < N)
    if RAW_INT:
        tl.store(out, acc, mask=valid)
    else:
        sw = tl.load(sw_ptr + group * SSWG + cols * SSWN, mask=cols < N, other=0)
        sx = tl.load(sx_ptr + rows * SSXT + group * SSXG, mask=rows < T, other=0)
        result = (acc.to(tl.float32) * sw[None, :]) * sx[:, None]
        tl.store(out, result.to(y_ptr.dtype.element_ty), mask=valid)


def _widen_macro_panels(packed):
    """Join adjacent 128-column snapshots once, preserving their zero-padded tails."""
    groups, panels, inner, width = packed.shape
    wide = (panels + 1) // 2
    result = packed.new_empty((groups * wide * inner * 2 * width,)).reshape(groups, wide, inner, 2 * width)
    result[..., :width].copy_(packed[:, ::2])
    if panels > 1:
        result[:, : panels // 2, :, width:].copy_(packed[:, 1::2])
    if panels % 2:
        result[:, -1, :, width:].zero_()
    return result


def _pack_nk_panels(packed, bk):
    """Pack padded [G, Nt, K, BN] as [G * Nt * (K/BK), BN, BK] outside capture."""
    groups, nt, inner, bn = packed.shape
    if inner % bk:
        raise ValueError("K must contain whole panels")
    # A 5-D contiguous allocation can select a different NPU storage format.
    # Fold the panel indices in kernel order and allocate flat base storage,
    # just as in _pack_macro_weight. Only this one-time copy swaps the axes.
    count = groups * nt * (inner // bk)
    source = packed.reshape(count, bk, bn).swapaxes(1, 2)
    panels = packed.new_empty((count * bn * bk,)).reshape(count, bn, bk)
    panels.copy_(source)
    return panels


def _pack_macro_weight(weight, bn):
    """Snapshot logical INT8 W[G,K,N] as contiguous [G,ceil(N/BN),K,BN] panels."""
    groups, inner, columns = weight.shape
    full, tail = divmod(columns, bn)
    panels = full + int(tail != 0)
    # Allocate base format, including for a transposed/sliced source. Even a
    # single panel must own its storage: later source updates cannot change it.
    packed = weight.new_empty((groups * panels * inner * bn,)).reshape(groups, panels, inner, bn)
    if full:
        source = weight[:, :, : full * bn].reshape(groups, inner, full, bn).swapaxes(1, 2)
        packed[:, :full].copy_(source)
    if tail:
        packed[:, full, :, :tail].copy_(weight[:, :, full * bn :])
        packed[:, full, :, tail:].zero_()
    return packed


class PreparedMacroTQBMMV2(PreparedTQBMM):
    """Fixed-buffer macro plan. tile_major_weight snapshots W once, outside launch/capture.

    Rebuild that opt-in plan when weights change. X and scales still refer to live buffers.
    """

    def __init__(
        self,
        x,
        weight,
        sx,
        sw,
        *,
        block_shape,
        num_stages,
        output_dtype=torch.bfloat16,
        out=None,
        tile_major_weight=False,
    ):
        if type(tile_major_weight) is not bool:
            raise TypeError("tile_major_weight must be bool")
        if len(block_shape) != 3:
            raise ValueError("Macro kernel requires (BM,BN,BK)")
        validate_v2_options(block_shape, block_shape[2], False, 0)
        super().__init__(
            x, weight, sx, sw, block_shape=block_shape, num_stages=num_stages, output_dtype=output_dtype, out=out
        )
        if x.stride()[-1] != 1 or min(weight.stride()[1:]) != 1:
            raise ValueError("Macro block IO requires X contiguous along K and W contiguous along K or N")
        # make_block_ptr offsets are signed i32; the backing addresses and strides are not.
        if max(x.shape[0], x.shape[2], weight.shape[2], self._grid[0]) > (1 << 31) - max(block_shape):
            raise ValueError("Macro tile indices exceed the signed 32-bit block pointer offset range")
        object.__setattr__(self, "_tile_major_weight", tile_major_weight)
        if tile_major_weight:
            packed = _pack_macro_weight(weight, block_shape[1])
            if torch_npu.get_npu_format(packed) not in (0, 2):
                raise ValueError("Macro weight panels require ND storage")
            x_arg, _, *rest = self._arguments
            object.__setattr__(self, "_arguments", (x_arg, packed, *rest))

    def bind_l0_pair(self):
        """H: wider L1 dot (two nominal L0 fragments), same buffers as G.

        Bind once, outside capture/timing. G and H overwrite the same output;
        serialize calls and consume/snapshot it before launching either again.
        Physical overlap is determined by the installed backend, not by Triton.
        """
        return self._bind_l0_panel(L0_PAIR_PANEL_K)

    def bind_l0_quad(self):
        """I: same plan/output as H, one K=1024 source dot; no fallback or extra packing."""
        return self._bind_l0_panel(L0_QUAD_PANEL_K)

    def bind_w_lookahead(self):
        """J: I's buffers and dot size, one panel of W lookahead."""
        return self._bind_l0_panel(L0_QUAD_PANEL_K, w_lookahead=True)

    def bind_structure_probe(self, variant):
        """P: INT32. A: asymmetric. W: wide direct dot. K: NK. N: direct store. G/S: grouping/early scales."""
        asymmetric = variant in ASYM_PROBES
        wide = wide_dot_tile(variant)
        if not asymmetric and not wide and variant not in ("P1", "PK", "K", "N", "KN", "KNG", "KNS", "KNGS"):
            raise ValueError("Unknown macro structure probe")
        self.bind_l0_quad()  # Same layout, block-size and divisibility guards as I.
        x, packed, sx, sw, output, t, g, k, n, *strides = self._arguments
        bk = L0_QUAD_PANEL_K
        bm, bn, _ = self._block_shape
        if not k or not t:
            raise ValueError("Structure probes require nonempty T and K")
        grid = self._grid
        schedule = None
        if asymmetric or wide:
            bm, bn, dot_k = wide or ASYM_TILE
            if n > (1 << 31) - bn:
                raise ValueError("Wide column tile exceeds the signed 32-bit offset range")
            bk = ASYM_B_K if asymmetric else dot_k
            grid = (triton.cdiv(t, bm) * triton.cdiv(n, bn), g)
            schedule = wide_schedule(variant, grid[0])
            if variant in WIDE_R_SUPPLY and schedule["LOOKAHEAD"] and k > MAX_SUPPLY_LOOKAHEAD_K:
                raise ValueError(f"W lookahead requires K <= {MAX_SUPPLY_LOOKAHEAD_K}")
            if variant in WIDE_R_EXPERIMENTS:
                if schedule["SPECIALIZE"] and (
                    (t, g, k, n) != (*PreparedWKN512R.INPUT_SHAPE, PreparedWKN512R.COLUMNS)
                    or schedule["PROGRAMS"] % (n // bn)
                ):
                    raise ValueError("RS requires [T,G,K,N]=[8192,1,4096,1024] and whole N rows per wave")
                group_k = bk * schedule["UNROLL"]
                if k % group_k:
                    raise ValueError(f"{variant} requires K divisible by {group_k}")
            packed = _widen_macro_panels(packed)
        panel_nk = "K" in variant
        if panel_nk:
            packed = _pack_nk_panels(packed, schedule["WK"] if variant in WIDE_R_SPLIT else bk)
        raw = variant.startswith("P")
        if raw:
            output = torch.empty((t, g, n), device=x.device, dtype=torch.int32)
        for name, buf in (("packed_weight", packed), ("output", output)):
            storage_format = torch_npu.get_npu_format(buf)
            if storage_format not in (0, 2):
                raise ValueError(
                    f"Structure probes require ND storage: {variant} {name} "
                    f"format={storage_format}, shape={tuple(buf.shape)}, stride={buf.stride()}"
                )
        # Drop logical W strides; only the static packed layout is addressed.
        arguments = (x, packed, sx, sw, output, t, g, k, n, *strides[:3], *strides[6:])
        if schedule:
            persistent_grid = (schedule["PROGRAMS"], g)
            if variant in WIDE_R_SPLIT:

                def run_split():
                    _transpose_quant_batch_matmul_v2_kernel_macro_probe_r_split[persistent_grid](
                        *arguments, BM=bm, BN=bn, BK=bk, num_stages=self._num_stages, **schedule
                    )
                    return output

                return run_split

            if variant in WIDE_R_SUPPLY:

                def run_supply():
                    _transpose_quant_batch_matmul_v2_kernel_macro_probe_r_supply[persistent_grid](
                        *arguments, BM=bm, BN=bn, BK=bk, num_stages=self._num_stages, **schedule
                    )
                    return output

                return run_supply

            if variant in WIDE_R_EXPERIMENTS:

                def run_r_experiment():
                    _transpose_quant_batch_matmul_v2_kernel_macro_probe_r_unroll[persistent_grid](
                        *arguments, BM=bm, BN=bn, BK=bk, num_stages=self._num_stages, **schedule
                    )
                    return output

                return run_r_experiment

            def run_persistent():
                _transpose_quant_batch_matmul_v2_kernel_macro_probe_persistent[persistent_grid](
                    *arguments, BM=bm, BN=bn, BK=bk, RAW_INT=raw, num_stages=self._num_stages, **schedule
                )
                return output

            return run_persistent

        if asymmetric:

            def run_asymmetric():
                _transpose_quant_batch_matmul_v2_kernel_macro_probe_asymmetric[grid](
                    *arguments, BM=bm, BN=bn, DOT_K=dot_k, AK=ASYM_A_K, BK=bk,
                    PANEL_NK=panel_nk, RAW_INT=raw, num_stages=self._num_stages,
                )
                return output

            return run_asymmetric

        direct = "N" in variant
        group_m = GROUP_SIZE_M if "G" in variant else 1
        early_scales = "S" in variant

        def run():
            _transpose_quant_batch_matmul_v2_kernel_macro_probe[grid](
                *arguments, BM=bm, BN=bn, BK=bk, PANEL_NK=panel_nk, RAW_INT=raw, DIRECT=direct,
                GROUP_M=group_m, EARLY_SCALES=early_scales, num_stages=self._num_stages,
            )
            return output

        return run

    def _bind_l0_panel(self, panel_k, w_lookahead=False):
        if not self._tile_major_weight or self._block_shape != L0_PAIR_CONTROL_TILE or self._num_stages != 2:
            raise ValueError("L0 panel requires the tile-major 128x128x128, stages=2 control")
        inner = self._arguments[0].shape[-1]
        if inner % panel_k:
            raise ValueError(f"L0 panel requires K divisible by {panel_k}")
        if w_lookahead and inner < panel_k:
            raise ValueError("W lookahead requires at least one full K panel")
        return lambda: self._run_macro(panel_k, w_lookahead)

    def __call__(self):
        return self._run_macro(self._block_shape[2])

    def _run_macro(self, bk, w_lookahead=False):
        if not self._empty:
            bm, bn, _ = self._block_shape
            launch = _transpose_quant_batch_matmul_v2_kernel_macro[self._grid]
            if w_lookahead:
                launch(*self._arguments, BM=bm, BN=bn, BK=bk, TILE_MAJOR_W=True, W_LOOKAHEAD=True,
                       num_stages=self._num_stages)
            else:
                launch(*self._arguments, BM=bm, BN=bn, BK=bk, TILE_MAJOR_W=self._tile_major_weight,
                       num_stages=self._num_stages)
        return self.output


@dataclass(frozen=True, init=False, eq=False)
class PreparedTQBMMV2:
    _binding: PreparedTQBMM
    _config: V2Config
    _cores: int

    def __init__(self, x, weight, sx, sw, *, config=None, output_dtype=torch.bfloat16, out=None):
        config = config if config is not None else V2Config()
        binding = PreparedTQBMM(
            x,
            weight,
            sx,
            sw,
            block_shape=config.block_shape,
            num_stages=config.num_stages,
            output_dtype=output_dtype,
            out=out,
        )
        object.__setattr__(self, "_binding", binding)
        object.__setattr__(self, "_config", config)
        object.__setattr__(self, "_cores", _v2_programs(x.device, config.programs) if x.shape[0] else 1)

    @property
    def output(self):
        return self._binding.output

    def __call__(self):
        _launch_v2(self._binding._arguments, self._config, self._cores)
        return self.output


@dataclass(frozen=True, init=False, eq=False)
class PreparedDynamicWoAV2:
    _static: PreparedDynamicWoA
    _config: V2Config
    _cores: int

    def __init__(self, weight, sw, *, config=None):
        config = config if config is not None else V2Config()
        # Reuse V1's static-weight validation, FP32 scale normalization and
        # detached lifetime contract; its kernel is never launched here.
        static = PreparedDynamicWoA(weight, sw, block_shape=config.block_shape, num_stages=config.num_stages)
        object.__setattr__(self, "_static", static)
        object.__setattr__(self, "_config", config)
        object.__setattr__(self, "_cores", _v2_programs(weight.device, config.programs))

    def __call__(self, activations):
        groups, inner, columns = self._static._dimensions
        if activations.ndim != 3 or activations.shape[1:] != (groups, inner):
            raise ValueError("V2 activation must match [T,G,K]")
        if (
            activations.dtype not in (torch.bfloat16, torch.float16)
            or activations.device != self._static._weight.device
        ):
            raise ValueError("V2 activation must be BF16/FP16 on the weight device")
        tokens = activations.shape[0]
        output = torch.empty((tokens, groups, columns), dtype=activations.dtype, device=activations.device)
        if not tokens:
            return output
        q, sx = self.quantize(activations)
        arguments = (
            q,
            self._static._weight,
            sx,
            self._static._scale,
            output,
            tokens,
            groups,
            inner,
            columns,
            groups * inner,
            inner,
            1,
            *self._static._weight_strides,
            groups,
            1,
            *self._static._scale_strides,
        )
        _launch_v2(arguments, self._config, self._cores)
        return output

    @staticmethod
    def quantize(activations):
        """Quantize live tokens, validating the new CANN buffers on each call."""
        tokens, groups, inner = activations.shape
        q, sx = torch_npu.npu_dynamic_quant(activations.contiguous().view(tokens * groups, inner), dst_type=torch.int8)
        if (
            q.dtype != torch.int8
            or q.shape != (tokens * groups, inner)
            or not q.is_contiguous()
            or sx.dtype != torch.float32
            or sx.numel() != tokens * groups
            or not sx.is_contiguous()
            or q.device != activations.device
            or sx.device != activations.device
            or any(torch_npu.get_npu_format(v) not in (0, 2) for v in (q, sx))
        ):
            raise ValueError("V2 requires contiguous ND INT8/FP32 dynamic quant outputs")
        return q, sx


class PreparedWKN512R:
    """Single-shape A3 service experiment. Snapshot only immutable layer data."""

    INPUT_SHAPE = (8192, 1, 4096)
    COLUMNS = 1024
    STAGES = 2

    def __init__(self, weight, sw):
        tokens, groups, inner = self.INPUT_SHAPE
        if weight.shape != (groups, inner, self.COLUMNS):
            raise ValueError("WKN512R requires a [1,4096,1024] weight")
        bm, bn, bk = wide_dot_tile("WKN512R")
        static = PreparedDynamicWoA(weight, sw, block_shape=(bm, bn, bk), num_stages=self.STAGES)
        self._scale = static._scale
        self._packed = _pack_nk_panels(_pack_macro_weight(static._weight, bn), bk)
        if torch_npu.get_npu_format(self._packed) not in (0, 2):
            raise ValueError("WKN512R requires ND weight panels")
        tiles = triton.cdiv(tokens, bm) * triton.cdiv(self.COLUMNS, bn)
        schedule = wide_schedule("WKN512R", tiles)
        self._grid = (schedule["PROGRAMS"], groups)
        self._options = dict(BM=bm, BN=bn, BK=bk, RAW_INT=False, num_stages=self.STAGES, **schedule)

    def __call__(self, activations):
        if (
            activations.shape != self.INPUT_SHAPE
            or activations.dtype != torch.bfloat16
            or activations.device != self._packed.device
        ):
            raise ValueError("WKN512R requires BF16 [8192,1,4096] on the weight device")
        tokens, groups, inner = self.INPUT_SHAPE
        q, sx = PreparedDynamicWoAV2.quantize(activations)
        output = torch.empty((tokens, groups, self.COLUMNS), dtype=activations.dtype, device=activations.device)
        if torch_npu.get_npu_format(output) not in (0, 2):
            raise ValueError("WKN512R requires ND output")
        _transpose_quant_batch_matmul_v2_kernel_macro_probe_persistent[self._grid](
            q,
            self._packed,
            sx,
            self._scale,
            output,
            tokens,
            groups,
            inner,
            self.COLUMNS,
            groups * inner,
            inner,
            1,
            groups,
            1,
            *self._scale.stride(),
            **self._options,
        )
        return output


def transpose_quant_batch_matmul_v2(x, weight, sx, sw, *, config=None, output_dtype=torch.bfloat16, out=None):
    """Safe standalone V2 entry; fixed-output lifetime follows PreparedTQBMM."""
    return PreparedTQBMMV2(x, weight, sx, sw, config=config, output_dtype=output_dtype, out=out)()
