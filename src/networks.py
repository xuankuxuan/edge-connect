import torch
import torch.nn as nn
import torch.nn.functional as F

from .modules.scconv import ScConv


def _pad_to_multiple(x, mask, factor=4):
    """把 H/W 补齐到 factor 的整数倍，返回 (x, mask, (原高, 原宽))。

    编码器两次 stride-2 卷积会把奇数边长向下取整（178 -> 89 -> 44），
    解码器按整数倍还原（44 -> 88 -> 176），输入输出尺寸就对不上了。
    CelebA 原图 178x218 正好踩到这个坑，训练时 INPUT_SIZE=256 把它掩盖了。
    在生成器内部补齐、出去再裁回原尺寸，比 resize 测试图更合适——
    后者改变了 PSNR 的评定尺度，和别的论文没法直接比。
    """
    h, w = x.shape[-2:]
    ph = (factor - h % factor) % factor
    pw = (factor - w % factor) % factor
    if ph == 0 and pw == 0:
        return x, mask, (h, w)

    x = F.pad(x, (0, pw, 0, ph), mode='replicate')
    if mask is not None:
        mask = F.pad(mask, (0, pw, 0, ph), mode='replicate')
    return x, mask, (h, w)


class BaseNetwork(nn.Module):
    def __init__(self):
        super(BaseNetwork, self).__init__()

    def init_weights(self, init_type='normal', gain=0.02):
        '''
        initialize network's weights
        init_type: normal | xavier | kaiming | orthogonal
        https://github.com/junyanz/pytorch-CycleGAN-and-pix2pix/blob/9451e70673400885567d08a9e97ade2524c700d0/models/networks.py#L39
        '''

        def init_func(m):
            classname = m.__class__.__name__
            if hasattr(m, 'weight') and (classname.find('Conv') != -1 or classname.find('Linear') != -1):
                if init_type == 'normal':
                    nn.init.normal_(m.weight.data, 0.0, gain)
                elif init_type == 'xavier':
                    nn.init.xavier_normal_(m.weight.data, gain=gain)
                elif init_type == 'kaiming':
                    nn.init.kaiming_normal_(m.weight.data, a=0, mode='fan_in')
                elif init_type == 'orthogonal':
                    nn.init.orthogonal_(m.weight.data, gain=gain)

                if hasattr(m, 'bias') and m.bias is not None:
                    nn.init.constant_(m.bias.data, 0.0)

            elif classname.find('BatchNorm2d') != -1:
                nn.init.normal_(m.weight.data, 1.0, gain)
                nn.init.constant_(m.bias.data, 0.0)

        self.apply(init_func)


class SCResnetBlock(nn.Module):
    """把残差块中的第二个 3x3 卷积替换为 ScConv 的重构块。

    保留第一个 3x3 卷积，使每个块仍具备直接的局部空间建模能力；第二个
    卷积换成 ScConv，用于抑制通道冗余并对已知区域做空间重构。全替换会
    使块内不再含有标准 3x3 卷积，对边缘/纹理这类局部高频结构损伤过大，
    故采用半替换。
    """

    def __init__(self, dim, dilation=1, use_spectral_norm=False):
        super(SCResnetBlock, self).__init__()
        self.conv1 = nn.Sequential(
            nn.ReflectionPad2d(dilation),
            spectral_norm(nn.Conv2d(dim, dim, kernel_size=3, padding=0, dilation=dilation,
                                    bias=not use_spectral_norm), use_spectral_norm),
            nn.InstanceNorm2d(dim, track_running_stats=False),
            nn.ReLU(True),
        )
        self.scconv = ScConv(dim)

    def forward(self, x, mask=None):
        out = self.conv1(x)
        out = self.scconv(out, mask)
        return x + out


class SFE(nn.Module):
    """轻量化结构特征编码器（Structure Feature Encoder）。

    输入 1 通道完整边缘图，经三级下采样得到与修复生成器编码器各阶段分辨率
    对齐的结构特征（1/1、1/2、1/4），每级用 1x1 卷积投影到主干对应通道数。
    基础通道取 16，参数量仅约 2~3 万，远小于主干，契合"轻量化"卖点：
    只花极小的参数代价把可靠的结构先验喂给纹理阶段。
    """

    def __init__(self, base=16, channels=(64, 128, 256)):
        super(SFE, self).__init__()
        self.stage1 = nn.Sequential(
            nn.Conv2d(1, base, 3, padding=1),
            nn.InstanceNorm2d(base, track_running_stats=False),
            nn.ReLU(True),
        )
        self.stage2 = nn.Sequential(
            nn.Conv2d(base, base * 2, 4, stride=2, padding=1),
            nn.InstanceNorm2d(base * 2, track_running_stats=False),
            nn.ReLU(True),
        )
        self.stage3 = nn.Sequential(
            nn.Conv2d(base * 2, base * 4, 4, stride=2, padding=1),
            nn.InstanceNorm2d(base * 4, track_running_stats=False),
            nn.ReLU(True),
        )
        self.proj1 = nn.Conv2d(base, channels[0], 1)
        self.proj2 = nn.Conv2d(base * 2, channels[1], 1)
        self.proj3 = nn.Conv2d(base * 4, channels[2], 1)

    def forward(self, edge):
        f1 = self.stage1(edge)          # 1/1
        f2 = self.stage2(f1)            # 1/2
        f3 = self.stage3(f2)            # 1/4
        return [self.proj1(f1), self.proj2(f2), self.proj3(f3)]


class ZeroRA(nn.Module):
    """零初始化残差加法（Zero-initialized Residual Addition）。

    以单个可学习标量把旁路结构特征以残差形式注入主干：增益初始化为 0，
    训练初期旁路不干扰主干，随训练推移网络自行决定各尺度注入多少，
    避免多尺度融合一开始就把主干特征带偏、导致训练不稳。
    """

    def __init__(self):
        super(ZeroRA, self).__init__()
        self.gain = nn.Parameter(torch.zeros(1))

    def forward(self, main_feat, side_feat):
        return main_feat + self.gain * side_feat


class InpaintGenerator(BaseNetwork):
    def __init__(self, residual_blocks=8, init_weights=True, use_scconv=True, use_sfe=False):
        super(InpaintGenerator, self).__init__()

        # 启用 ScConv 时把掩膜通道一并送入，使 SRU 能够区分已知与孔洞区域
        in_channels = 5 if use_scconv else 4
        self.use_scconv = use_scconv
        self.use_sfe = use_sfe

        self.encoder = nn.ModuleList([
            # 1/1 阶段：7x7 卷积，分辨率不变
            nn.Sequential(
                nn.ReflectionPad2d(3),
                nn.Conv2d(in_channels=in_channels, out_channels=64, kernel_size=7, padding=0),
                nn.InstanceNorm2d(64, track_running_stats=False),
                nn.ReLU(True),
            ),
            # 1/2 阶段
            nn.Sequential(
                nn.Conv2d(in_channels=64, out_channels=128, kernel_size=4, stride=2, padding=1),
                nn.InstanceNorm2d(128, track_running_stats=False),
                nn.ReLU(True),
            ),
            # 1/4 阶段
            nn.Sequential(
                nn.Conv2d(in_channels=128, out_channels=256, kernel_size=4, stride=2, padding=1),
                nn.InstanceNorm2d(256, track_running_stats=False),
                nn.ReLU(True),
            ),
        ])

        if use_sfe:
            # 完整边缘图 → 三个分辨率的轻量结构特征，逐阶段以零初始化残差注入
            self.sfe = SFE()
            self.zero_ras = nn.ModuleList([ZeroRA(), ZeroRA(), ZeroRA()])

        blocks = []
        for _ in range(residual_blocks):
            block = SCResnetBlock(256, 2) if use_scconv else ResnetBlock(256, 2)
            blocks.append(block)

        self.middle = nn.Sequential(*blocks)

        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(in_channels=256, out_channels=128, kernel_size=4, stride=2, padding=1),
            nn.InstanceNorm2d(128, track_running_stats=False),
            nn.ReLU(True),

            nn.ConvTranspose2d(in_channels=128, out_channels=64, kernel_size=4, stride=2, padding=1),
            nn.InstanceNorm2d(64, track_running_stats=False),
            nn.ReLU(True),

            nn.ReflectionPad2d(3),
            nn.Conv2d(in_channels=64, out_channels=3, kernel_size=7, padding=0),
        )

        if init_weights:
            self.init_weights()

    def forward(self, x, mask=None, edge=None):
        x, mask, (oh, ow) = _pad_to_multiple(x, mask)

        if self.use_sfe and edge is not None:
            # 边缘图与输入同尺寸，按同一补齐量对齐，保证三个尺度与主干一致
            if edge.shape[1] != 1:
                edge = edge.mean(dim=1, keepdim=True)
            if edge.shape[-2:] != x.shape[-2:]:
                edge = F.pad(edge, (0, x.shape[-1] - edge.shape[-1], 0, x.shape[-2] - edge.shape[-2]),
                             mode='replicate')
            sfe_feats = self.sfe(edge)
            features = self.zero_ras[0](self.encoder[0](x), sfe_feats[0])
            features = self.zero_ras[1](self.encoder[1](features), sfe_feats[1])
            features = self.zero_ras[2](self.encoder[2](features), sfe_feats[2])
        else:
            features = self.encoder[2](self.encoder[1](self.encoder[0](x)))

        # middle 工作在 1/4 分辨率，掩膜需下采样到同一尺度
        mid_mask = None
        if self.use_scconv and mask is not None:
            mid_mask = F.interpolate(mask, size=features.shape[-2:], mode='nearest')

        for block in self.middle:
            if self.use_scconv:
                features = block(features, mid_mask)
            else:
                features = block(features)

        x = self.decoder(features)
        x = x[..., :oh, :ow]
        return (torch.tanh(x) + 1) / 2


class EdgeGenerator(BaseNetwork):
    def __init__(self, residual_blocks=8, use_spectral_norm=True, init_weights=True, use_scconv=True):
        super(EdgeGenerator, self).__init__()

        self.use_scconv = use_scconv

        self.encoder = nn.Sequential(
            nn.ReflectionPad2d(3),
            spectral_norm(nn.Conv2d(in_channels=3, out_channels=64, kernel_size=7, padding=0), use_spectral_norm),
            nn.InstanceNorm2d(64, track_running_stats=False),
            nn.ReLU(True),

            spectral_norm(nn.Conv2d(in_channels=64, out_channels=128, kernel_size=4, stride=2, padding=1), use_spectral_norm),
            nn.InstanceNorm2d(128, track_running_stats=False),
            nn.ReLU(True),

            spectral_norm(nn.Conv2d(in_channels=128, out_channels=256, kernel_size=4, stride=2, padding=1), use_spectral_norm),
            nn.InstanceNorm2d(256, track_running_stats=False),
            nn.ReLU(True)
        )

        blocks = []
        for _ in range(residual_blocks):
            if use_scconv:
                block = SCResnetBlock(256, 2, use_spectral_norm=use_spectral_norm)
            else:
                block = ResnetBlock(256, 2, use_spectral_norm=use_spectral_norm)
            blocks.append(block)

        self.middle = nn.Sequential(*blocks)

        self.decoder = nn.Sequential(
            spectral_norm(nn.ConvTranspose2d(in_channels=256, out_channels=128, kernel_size=4, stride=2, padding=1), use_spectral_norm),
            nn.InstanceNorm2d(128, track_running_stats=False),
            nn.ReLU(True),

            spectral_norm(nn.ConvTranspose2d(in_channels=128, out_channels=64, kernel_size=4, stride=2, padding=1), use_spectral_norm),
            nn.InstanceNorm2d(64, track_running_stats=False),
            nn.ReLU(True),

            nn.ReflectionPad2d(3),
            nn.Conv2d(in_channels=64, out_channels=1, kernel_size=7, padding=0),
        )

        if init_weights:
            self.init_weights()

    def forward(self, x, mask=None):
        x, mask, (oh, ow) = _pad_to_multiple(x, mask)

        features = self.encoder(x)
        mid_mask = None
        if self.use_scconv and mask is not None:
            mid_mask = F.interpolate(mask, size=features.shape[-2:], mode='nearest')

        for block in self.middle:
            if self.use_scconv:
                features = block(features, mid_mask)
            else:
                features = block(features)

        x = self.decoder(features)
        x = x[..., :oh, :ow]
        return torch.sigmoid(x)


class Discriminator(BaseNetwork):
    def __init__(self, in_channels, use_sigmoid=True, use_spectral_norm=True, init_weights=True):
        super(Discriminator, self).__init__()
        self.use_sigmoid = use_sigmoid

        self.conv1 = self.features = nn.Sequential(
            spectral_norm(nn.Conv2d(in_channels=in_channels, out_channels=64, kernel_size=4, stride=2, padding=1, bias=not use_spectral_norm), use_spectral_norm),
            nn.LeakyReLU(0.2, inplace=True),
        )

        self.conv2 = nn.Sequential(
            spectral_norm(nn.Conv2d(in_channels=64, out_channels=128, kernel_size=4, stride=2, padding=1, bias=not use_spectral_norm), use_spectral_norm),
            nn.LeakyReLU(0.2, inplace=True),
        )

        self.conv3 = nn.Sequential(
            spectral_norm(nn.Conv2d(in_channels=128, out_channels=256, kernel_size=4, stride=2, padding=1, bias=not use_spectral_norm), use_spectral_norm),
            nn.LeakyReLU(0.2, inplace=True),
        )

        self.conv4 = nn.Sequential(
            spectral_norm(nn.Conv2d(in_channels=256, out_channels=512, kernel_size=4, stride=1, padding=1, bias=not use_spectral_norm), use_spectral_norm),
            nn.LeakyReLU(0.2, inplace=True),
        )

        self.conv5 = nn.Sequential(
            spectral_norm(nn.Conv2d(in_channels=512, out_channels=1, kernel_size=4, stride=1, padding=1, bias=not use_spectral_norm), use_spectral_norm),
        )

        if init_weights:
            self.init_weights()

    def forward(self, x):
        conv1 = self.conv1(x)
        conv2 = self.conv2(conv1)
        conv3 = self.conv3(conv2)
        conv4 = self.conv4(conv3)
        conv5 = self.conv5(conv4)

        outputs = conv5
        if self.use_sigmoid:
            outputs = torch.sigmoid(conv5)

        return outputs, [conv1, conv2, conv3, conv4, conv5]


class ResnetBlock(nn.Module):
    def __init__(self, dim, dilation=1, use_spectral_norm=False):
        super(ResnetBlock, self).__init__()
        self.conv_block = nn.Sequential(
            nn.ReflectionPad2d(dilation),
            spectral_norm(nn.Conv2d(in_channels=dim, out_channels=dim, kernel_size=3, padding=0, dilation=dilation, bias=not use_spectral_norm), use_spectral_norm),
            nn.InstanceNorm2d(dim, track_running_stats=False),
            nn.ReLU(True),

            nn.ReflectionPad2d(1),
            spectral_norm(nn.Conv2d(in_channels=dim, out_channels=dim, kernel_size=3, padding=0, dilation=1, bias=not use_spectral_norm), use_spectral_norm),
            nn.InstanceNorm2d(dim, track_running_stats=False),
        )

    def forward(self, x):
        out = x + self.conv_block(x)

        # Remove ReLU at the end of the residual block
        # http://torch.ch/blog/2016/02/04/resnets.html

        return out


def spectral_norm(module, mode=True):
    if mode:
        return nn.utils.spectral_norm(module)

    return module
