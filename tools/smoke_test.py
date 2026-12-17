"""A/B/C/D 四分支前向+反向冒烟测试。

在 AutoDL 上跑（torch 已装；首次会下载 VGG19 权重，约 500MB）：
    python tools/smoke_test.py

检查项：
  1. 四分支 EdgeGenerator / InpaintGenerator 前向输出尺寸正确、反向梯度存在
  2. ZeroRA 增益初始恒为 0（SFE 分支刚起步不干扰主干）
  3. FFL：输入完全相同 → 损失≈0；梯度存在
  4. InpaintingModel 完整 process() 一步训练可跑通，logs 包含 l_ffl
  5. 打印各分支参数量（论文表1 量级参考）
"""
import os
import sys
import torch
from types import SimpleNamespace

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

from src.networks import EdgeGenerator, InpaintGenerator  # noqa: E402
from src.loss import FocalFrequencyLoss                   # noqa: E402
from src.models import InpaintingModel                    # noqa: E402


def count_params(m):
    return sum(p.numel() for p in m.parameters()) / 1e6


def make_cfg(**kw):
    base = dict(
        PATH='./checkpoints/smoke', GPU=[0], MODE=1,
        USE_SCCONV=False, USE_SFE=False, USE_FFL=False,
        FFL_ALPHA=1.0, FFL_LOSS_WEIGHT=1.0,
        GAN_LOSS='nsgan', LR=1e-4, BETA1=0.0, BETA2=0.9, D2G_LR=0.1,
        INPAINT_ADV_LOSS_WEIGHT=0.01, L1_LOSS_WEIGHT=1,
        CONTENT_LOSS_WEIGHT=1, STYLE_LOSS_WEIGHT=1,
    )
    base.update(kw)
    return SimpleNamespace(**base)


def check_grad(module, name, extra_grad_params=()):
    missing = [n for n, p in module.named_parameters() if p.requires_grad and p.grad is None]
    assert not missing, f'[{name}] 无梯度: {missing}'
    for n, p in extra_grad_params:
        assert p.grad is not None, f'[{name}] 额外参数无梯度: {n}'


def test_generators(device):
    print('=' * 60)
    print('1) 生成器前向 / 反向')
    combos = [  # (use_scconv, use_sfe)
        (False, False),   # A 基线
        (True, False),    # B +SCConv
        (True, True),     # D 完整（SFE 只在修复生成器）
    ]
    s = 256
    for sc, sf in combos:
        x = torch.randn(2, 3, s, s, device=device)
        mask = (torch.rand(2, 1, s, s, device=device) > 0.7).float()
        edge = (torch.rand(2, 1, s, s, device=device) > 0.5).float()
        name = f'edge  sc={int(sc)}'

        eg = EdgeGenerator(use_scconv=sc).to(device)
        out_e = eg(x, mask)
        assert out_e.shape == (2, 1, s, s), (name, out_e.shape)
        out_e.mean().backward()
        check_grad(eg, name)

        ic = 5 if sc else 4
        inp_x = torch.randn(2, ic, s, s, device=device)
        ig = InpaintGenerator(use_scconv=sc, use_sfe=sf).to(device)
        if sf:
            out_i = ig(inp_x, mask, edge)
            gains = [float(ra.gain.item()) for ra in ig.zero_ras]
            assert all(g == 0.0 for g in gains), f'ZeroRA 增益未零初始化: {gains}'
        else:
            out_i = ig(inp_x, mask)
        assert out_i.shape == (2, 3, s, s), (f'inp sc={int(sc)} sf={int(sf)}', out_i.shape)
        out_i.mean().backward()
        check_grad(ig, f'inp  sc={int(sc)} sf={int(sf)}')
        p = count_params(eg) + count_params(ig)
        print(f'  OK  edge+inp  sc={int(sc)} sf={int(sf)}  Params={p:.3f}M')


def test_ffl(device):
    print('=' * 60)
    print('2) 焦点频率损失 FocalFrequencyLoss')
    criterion = FocalFrequencyLoss(alpha=1.0)
    x = torch.rand(2, 3, 256, 256, device=device)
    same = criterion(x, x.clone())
    assert abs(same.item()) < 1e-4, f'FFL(相同输入) 应≈0，实际 {same.item()}'
    y = torch.rand_like(x)
    diff = criterion(x, y)
    assert diff.item() > 0, 'FFL(不同输入) 应>0'
    x.requires_grad_(True)
    criterion(x, y).backward()
    assert x.grad is not None and x.grad.abs().sum() > 0, 'FFL 无梯度'
    print(f'  OK  FFL(相同)={same.item():.2e}  FFL(随机)={diff.item():.4f}  梯度正常')


def test_inpainting_model(device):
    print('=' * 60)
    print('3) InpaintingModel 完整 process()（含 FFL 接入与 l2 全链路）')
    for use_ffl in (False, True):
        cfg = make_cfg(USE_SCCONV=True, USE_SFE=True, USE_FFL=use_ffl)
        model = InpaintingModel(cfg).to(device)
        images = torch.rand(2, 3, 256, 256, device=device)
        edges = (torch.rand(2, 1, 256, 256, device=device) > 0.5).float()
        masks = (torch.rand(2, 1, 256, 256, device=device) > 0.6).float()
        out, gen_loss, dis_loss, logs = model.process(images, edges, masks)
        gen_loss.backward()
        check_grad(model.generator, f'InpaintingModel gen use_ffl={int(use_ffl)}',
                   [(n, p) for n, p in model.generator.zero_ras.named_parameters()] if use_ffl else ())
        d = dict(logs)
        assert 'l_ffl' in d, f'logs 缺 l_ffl: {logs}'
        assert out.shape == images.shape
        print(f'  OK  use_ffl={int(use_ffl)}  out={tuple(out.shape)}  '
              f'l_l1={d["l_l1"]:.4f}  l_ffl={d["l_ffl"]:.4e}  gen_params={count_params(model.generator):.3f}M')


if __name__ == '__main__':
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.manual_seed(0)
    print(f'设备: {device}')
    test_generators(device)
    test_ffl(device)
    test_inpainting_model(device)
    print('=' * 60)
    print('全部通过 ✓')