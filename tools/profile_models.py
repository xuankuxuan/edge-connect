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


def count_flops(module, *example_inputs):
    """返回 GMACs。计算机视觉论文中的 FLOPs 惯例是 MACs，thop 默认亦为此，
    便于复现：任何人重跑 thop 都得到同一数字。"""
    try:
        import thop
    except ImportError:
        return None
    macs, _ = thop.profile(module, inputs=example_inputs, verbose=False)
    return macs / 1e9


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--size', type=int, default=256)
    args = ap.parse_args()
    s = args.size

    # (use_scconv, use_sfe)：A 基线 / B +SCConv / D 完整（+SCConv+SFE）。
    # FFL 是损失函数，不进入生成器，故不改变参数量与 FLOPs。
    combos = [(False, False), (True, False), (True, True)]
    rows = []
    for sc, sf in combos:
        edge = EdgeGenerator(use_scconv=sc).eval()
        inp = InpaintGenerator(use_scconv=sc, use_sfe=sf).eval()
        pe, pi = count_params(edge), count_params(inp)
        fe = count_flops(edge, torch.randn(1, 3, s, s))
        inp_x = torch.randn(1, 5 if sc else 4, s, s)
        inp_edge = torch.randn(1, 1, s, s) if sf else None
        fi = count_flops(inp, inp_x, None, inp_edge)
        rows.append((sc, sf, pe, pi, fe, fi))

    base_p = rows[0][2] + rows[0][3]
    base_f = (rows[0][4] or 0) + (rows[0][5] or 0)

    print(f"\n输入尺寸 {s}x{s}")
    print("-" * 86)
    print(f"{'配置':<22}{'Params(M)':>12}{'ΔParams':>12}"
          f"{'FLOPs(G)':>12}{'ΔFLOPs':>12}")
    print("-" * 86)
    for sc, sf, pe, pi, fe, fi in rows:
        p = pe + pi
        f = (fe or 0) + (fi or 0)
        name = 'Baseline' if not sc else ('SCConv' if not sf else 'SCConv+SFE')
        print(f"{name:<22}{p:>12.3f}{((p - base_p) / base_p * 100):>11.1f}%"
              f"{f:>12.2f}{((f - base_f) / base_f * 100 if base_f else 0):>11.1f}%")
    print("-" * 86)
    print("两生成器合计；判别器不计入推理开销，未统计。FFL 仅损失函数，不占参数量/FLOPs。")


if __name__ == '__main__':
    main()