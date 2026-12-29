import torch
import torch.nn as nn
import warnings
from ptflops import get_model_complexity_info

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)


class RDBM(nn.Module):
    """高频增强模块 - 只接受in_channels和out_channels作为参数"""

    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels

        # 基础通道数设为32
        base_channels = 32
        num_blocks = 4  # 残差块数量固定为4

        # 初始特征提取
        self.initial_conv = nn.Sequential(
            nn.Conv2d(in_channels, base_channels, 3, padding=1),
            nn.LeakyReLU(0.1)
        )

        # 多尺度特征金字塔
        self.down1 = nn.Conv2d(base_channels, base_channels * 2, 3, stride=2, padding=1)
        self.down2 = nn.Conv2d(base_channels * 2, base_channels * 4, 3, stride=2, padding=1)

        # 残差增强块
        self.res_blocks = self._make_residual_blocks(base_channels, num_blocks)
        self.res_blocks_d1 = self._make_residual_blocks(base_channels * 2, num_blocks)
        self.res_blocks_d2 = self._make_residual_blocks(base_channels * 4, num_blocks)

        # 上采样与特征融合
        self.up2 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),
            nn.Conv2d(base_channels * 4, base_channels * 2, 3, padding=1)
        )
        self.up1 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),
            nn.Conv2d(base_channels * 2, base_channels, 3, padding=1)
        )

        # 额外的上采样层用于x2_up到原始尺寸
        self.up2_to_original = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),
            nn.Conv2d(base_channels*2, base_channels, 3, padding=1),
            nn.LeakyReLU(0.1)
        )

        # 噪声门控
        self.noise_gate = nn.Sequential(
            nn.Conv2d(base_channels * 3, base_channels, 3, padding=1),
            nn.Sigmoid()
        )

        # 最终增强输出
        self.final_conv = nn.Conv2d(base_channels, out_channels, 3, padding=1)

        # 自适应增强系数
        self.enhance_factor = nn.Parameter(torch.tensor(1.0))

    def _make_residual_blocks(self, channels, num_blocks):
        """创建残差增强块序列"""
        blocks = []
        for _ in range(num_blocks):
            blocks.append(ResBlock(channels))
        return nn.Sequential(*blocks)

    def forward(self, x):
        # 初始特征提取
        x0 = self.initial_conv(x)

        # 多尺度处理
        x1 = self.down1(x0)
        x2 = self.down2(x1)

        # 残差增强
        x0 = self.res_blocks(x0)
        x1 = self.res_blocks_d1(x1)
        x2 = self.res_blocks_d2(x2)

        # 特征融合
        x2_up = self.up2(x2)
        x1 = x1 + x2_up
        x1_up = self.up1(x1)
        x0 = x0 + x1_up

        # 将x2_up上采样到原始尺寸
        x2_up_orig = self.up2_to_original(x2_up)  # [B, C, H, W]


        # 所有特征图现在尺寸相同 [B, C, H, W]
        # 噪声门控 - 正确尺寸拼接
        noise_level = self.noise_gate(torch.cat([x0, x1_up, x2_up_orig], dim=1))
        enhanced = x0 * noise_level

        # 最终输出
        out = self.final_conv(enhanced)

        # 自适应增强
        if self.in_channels == self.out_channels:
            return x + self.enhance_factor * out
        else:
            return self.enhance_factor * out


class ResBlock(nn.Module):
    """残差增强块 - 内部实现"""

    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.lrelu = nn.LeakyReLU(0.1)

        # 通道注意力
        self.ca = CA(channels)

        # 自适应特征缩放
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        identity = x
        out = self.lrelu(self.conv1(x))
        out = self.conv2(out)

        # 注意力机制
        out = self.ca(out)

        # 残差连接与自适应缩放
        out = identity + self.gamma * out
        return out


class CA(nn.Module):
    """通道注意力机制 - 内部实现"""

    def __init__(self, in_channels, reduction_ratio=8):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)

        # 确保中间通道数至少为1
        mid_channels = max(1, in_channels // reduction_ratio)

        self.mlp = nn.Sequential(
            nn.Linear(in_channels, mid_channels),
            nn.ReLU(),
            nn.Linear(mid_channels, in_channels)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        b, c, _, _ = x.size()
        avg_out = self.mlp(self.avg_pool(x).view(b, c))
        max_out = self.mlp(self.max_pool(x).view(b, c))
        attention = self.sigmoid(avg_out + max_out).view(b, c, 1, 1)
        return x * attention


if __name__=='__main__':
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x=torch.randn(8,3,128,128).to(device)
    model=RDBM(3,64).to(device)
    y=model(x)
    macs, params = get_model_complexity_info(model, (3, 128, 128), verbose=False, print_per_layer_stat=False)
    print('MACS: ' + str(macs))
    print('Params: ' + str(params))
    print(model)
    print(y.shape)