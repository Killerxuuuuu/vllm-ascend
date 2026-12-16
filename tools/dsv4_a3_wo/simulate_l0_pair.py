# SPDX-License-Identifier: Apache-2.0
"""One isolated macro launch with the production probe shape, for msprof op simulator."""

import argparse


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=("G", "H", "I", "J"))
    parser.add_argument("--device", default="npu:0")
    args = parser.parse_args()

    # Parse --help without initializing an NPU. Under msprof, match only the
    # macro kernel, not the tensor setup ops; there is no warmup or graph here.
    import torch
    import torch_npu

    from benchmark_tqbmm_v2 import configure_internal_format
    from vllm_ascend.ops.triton.transpose_quant_batch_matmul_v2 import (
        L0_PAIR_CONTROL_TILE,
        L0_PAIR_PANEL_K,
        L0_QUAD_PANEL_K,
        PreparedMacroTQBMMV2,
    )

    torch.npu.set_device(args.device)
    configure_internal_format(torch_npu)
    t, g, k, n = 8192, 1, 4096, 1024
    with torch.inference_mode():
        q = torch.ones((t, g, k), dtype=torch.int8, device=args.device)
        w = torch.ones((g, k, n), dtype=torch.int8, device=args.device)
        sx = torch.ones((t, g), dtype=torch.float32, device=args.device)
        sw = torch.ones((g, n), dtype=torch.float32, device=args.device)
        plan = PreparedMacroTQBMMV2(
            q, w, sx, sw, block_shape=L0_PAIR_CONTROL_TILE, num_stages=2, tile_major_weight=True
        )
        if args.case == "J":
            run, dot_k = plan.bind_w_lookahead(), L0_QUAD_PANEL_K
        elif args.case == "I":
            run, dot_k = plan.bind_l0_quad(), L0_QUAD_PANEL_K
        elif args.case == "H":
            run, dot_k = plan.bind_l0_pair(), L0_PAIR_PANEL_K
        else:
            run, dot_k = plan, L0_PAIR_CONTROL_TILE[2]
        print(f"case={args.case} shape={(t, g, k, n)} dot_k={dot_k}", flush=True)
        torch.npu.synchronize()
        run()
        torch.npu.synchronize()


if __name__ == "__main__":
    main()
