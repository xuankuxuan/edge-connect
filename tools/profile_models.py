"""测量生成器的参数量与计算量，用于论文对比表。

用法:
    python tools/profile_models.py --size 256

不依赖数据集，也不训练，秒级出结果。
"""

import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

from src.networks import EdgeGenerator, InpaintGenerator  # noqa: E402


def count_params(m):
    return sum(p.numel() for p in m.parameters()) / 1e6


def count_flops(module, example_input):
    """返回 GMACs。计算机视觉论文中的 FLOPs 惯例是 MACs，thop 默认亦为此，
    便于复现：任何人重跑 thop 都得到同一数字。"""
    try:
        import thop
    except ImportError:
        return None
    macs, _ = thop.profile(module, inputs=(example_input, None), verbose=False)
    return macs / 1e9


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--size', type=int, default=256)
    args = ap.parse_args()
    s = args.size

    rows = []
    for use_scconv in (False, True):
        edge = EdgeGenerator(use_scconv=use_scconv).eval()
        inp = InpaintGenerator(use_scconv=use_scconv).eval()
        pe, pi = count_params(edge), count_params(inp)
        fe = count_flops(edge, torch.randn(1, 3, s, s))
        fi = count_flops(inp, torch.randn(1, 5 if use_scconv else 4, s, s))
        rows.append((use_scconv, pe, pi, fe, fi))

    base_p = rows[0][1] + rows[0][2]
    base_f = (rows[0][3] or 0) + (rows[0][4] or 0)

    print(f"\n输入尺寸 {s}x{s}")
    print("-" * 78)
    print(f"{'模型':<12}{'Params(M)':>12}{'ΔParams':>12}"
          f"{'FLOPs(G)':>12}{'ΔFLOPs':>12}")
    print("-" * 78)
    for use, pe, pi, fe, fi in rows:
        p = pe + pi
        f = (fe or 0) + (fi or 0)
        name = 'SCConv' if use else 'Baseline'
        print(f"{name:<12}{p:>12.3f}{((p - base_p) / base_p * 100):>11.1f}%"
              f"{f:>12.2f}{((f - base_f) / base_f * 100 if base_f else 0):>11.1f}%")
    print("-" * 78)
    print("两生成器合计；判别器不计入推理开销，未统计。")


if __name__ == '__main__':
    main()