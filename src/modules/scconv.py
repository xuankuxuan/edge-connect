"""空间与通道重构卷积 (Spatial and Channel Reconstruction Convolution)。

结构对齐 CVPR 2023 原文及官方实现 (https://github.com/cheng-haha/SCConv)，
在此基础上做了一处面向图像修复任务的改造：
原版 SRU 用 GroupNorm 的仿射权重推断各通道的重要性，特征图本身不含
"哪里是孔洞"的信息；修复任务的输入有 30%~60% 像素是无效掩膜，SRU 会
把孔洞内的响应一并当作有效特征参与重构。这里把掩膜先验显式引入 SRU 的
门控，使其只重构已知区域，抑制孔洞内的无效响应。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class GroupBatchnorm2d(nn.Module):
    def __init__(self, c_num: int, group_num: int = 16, eps: float = 1e-10):
        super(GroupBatchnorm2d, self).__init__()
        assert c_num >= group_num
        self.group_num = group_num
        self.weight = nn.Parameter(torch.randn(c_num, 1, 1))
        self.bias = nn.Parameter(torch.zeros(c_num, 1, 1))
        self.eps = eps

    def forward(self, x):
        N, C, H, W = x.size()
        x = x.view(N, self.group_num, -1)
        mean = x.mean(dim=2, keepdim=True)
        std = x.std(dim=2, keepdim=True)
        x = (x - mean) / (std + self.eps)
        x = x.view(N, C, H, W)
        return x * self.weight + self.bias


class SRU(nn.Module):
    """空间重构单元。

    mask 为 None 时退化为原版 SRU；提供 mask 时（1 表示孔洞），门控在孔洞内
    被清零，这部分响应不参与空间重构，而是按掩膜外推保留原值。
    """

    def __init__(self, oup_channels: int, group_num: int = 16,
                 gate_treshold: float = 0.5, torch_gn: bool = True):
        super().__init__()
        if torch_gn:
            self.gn = nn.GroupNorm(num_channels=oup_channels, num_groups=group_num)
        else:
            self.gn = GroupBatchnorm2d(c_num=oup_channels, group_num=group_num)
        self.gate_treshold = gate_treshold
        self.sigomid = nn.Sigmoid()

    def forward(self, x, mask=None):
        gn_x = self.gn(x)
        w_gamma = self.gn.weight / sum(self.gn.weight)
        w_gamma = w_gamma.view(1, -1, 1, 1)
        reweigts = self.sigomid(gn_x * w_gamma)

        if mask is not None:
            # 孔洞内不参与门控判断：把这些位置压到门限以下，
            # 使其走"保留原值"分支，避免用无效像素的响应决定重构方式
            keep = 1.0 - mask
            reweigts = reweigts * keep

        w1 = torch.where(reweigts > self.gate_treshold, torch.ones_like(reweigts), reweigts)
        w2 = torch.where(reweigts > self.gate_treshold, torch.zeros_like(reweigts), reweigts)
        x_1 = w1 * x
        x_2 = w2 * x

        if mask is not None:
            # 掩膜内保持输入本身，重构结果只作用于已知区域
            y = self.reconstruct(x_1, x_2)
            return y * keep + x * mask

        return self.reconstruct(x_1, x_2)

    def reconstruct(self, x_1, x_2):
        x_11, x_12 = torch.split(x_1, x_1.size(1) // 2, dim=1)
        x_21, x_22 = torch.split(x_2, x_2.size(1) // 2, dim=1)
        return torch.cat([x_11 + x_22, x_12 + x_21], dim=1)


class CRU(nn.Module):
    """通道重构单元。alpha 需满足 0 < alpha < 1。"""

    def __init__(self, op_channel: int, alpha: float = 1 / 2,
                 squeeze_radio: int = 2, group_size: int = 2,
                 group_kernel_size: int = 3):
        super().__init__()
        self.up_channel = up_channel = int(alpha * op_channel)
        self.low_channel = low_channel = op_channel - up_channel
        self.squeeze1 = nn.Conv2d(up_channel, up_channel // squeeze_radio, kernel_size=1, bias=False)
        self.squeeze2 = nn.Conv2d(low_channel, low_channel // squeeze_radio, kernel_size=1, bias=False)
        self.GWC = nn.Conv2d(up_channel // squeeze_radio, op_channel, kernel_size=group_kernel_size,
                             stride=1, padding=group_kernel_size // 2, groups=group_size)
        self.PWC1 = nn.Conv2d(up_channel // squeeze_radio, op_channel, kernel_size=1, bias=False)
        self.PWC2 = nn.Conv2d(low_channel // squeeze_radio, op_channel - low_channel // squeeze_radio,
                              kernel_size=1, bias=False)
        self.advavg = nn.AdaptiveAvgPool2d(1)

    def forward(self, x):
        up, low = torch.split(x, [self.up_channel, self.low_channel], dim=1)
        up, low = self.squeeze1(up), self.squeeze2(low)
        Y1 = self.GWC(up) + self.PWC1(up)
        Y2 = torch.cat([self.PWC2(low), low], dim=1)
        out = torch.cat([Y1, Y2], dim=1)
        out = F.softmax(self.advavg(out), dim=1) * out
        out1, out2 = torch.split(out, out.size(1) // 2, dim=1)
        return out1 + out2


class ScConv(nn.Module):
    def __init__(self, op_channel: int, group_num: int = 16, gate_treshold: float = 0.5,
                 alpha: float = 1 / 2, squeeze_radio: int = 2, group_size: int = 2,
                 group_kernel_size: int = 3):
        super().__init__()
        self.SRU = SRU(op_channel, group_num=group_num, gate_treshold=gate_treshold)
        self.CRU = CRU(op_channel, alpha=alpha, squeeze_radio=squeeze_radio,
                       group_size=group_size, group_kernel_size=group_kernel_size)

    def forward(self, x, mask=None):
        x = self.SRU(x, mask)
        x = self.CRU(x)
        return x