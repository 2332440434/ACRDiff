import torch
import torch.nn as nn
import torch.nn.functional as F

def normalize_img(img):
    if torch.max(img) > 1 or torch.min(img) < 0:
        # img: b x c x h x w
        b, c, h, w = img.shape
        temp_img = img.view(b, c, h * w)
        im_max = torch.max(temp_img, dim=2)[0].view(b, c, 1)
        im_min = torch.min(temp_img, dim=2)[0].view(b, c, 1)

        temp_img = (temp_img - im_min) / (im_max - im_min + 1e-7)

        img = temp_img.view(b, c, h, w)

    return img


class DoubleConv(nn.Module):

    def __init__(self, in_channels, out_channels, mid_channels=None):
        super().__init__()
        if not mid_channels:
            mid_channels = out_channels
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.double_conv(x)

class DW_MHA(nn.Module):
    def __init__(self, in_channels, key_channels, head_count, value_channels, ks=3):
        super().__init__()
        self.in_channels = in_channels
        self.key_channels = key_channels
        self.head_count = head_count
        self.value_channels = value_channels

        # 原始注意力组件
        self.keys = nn.Conv2d(in_channels, key_channels, 1)
        self.queries = nn.Conv2d(in_channels, key_channels, 1)
        self.values = nn.Conv2d(in_channels, value_channels, 1)
        self.reprojection = nn.Conv2d(value_channels, in_channels, 1)

        # DW-MHA 组件
        self._c_avg = nn.AdaptiveAvgPool2d((1, 1))
        self._c_conv = nn.Conv2d(in_channels, in_channels, 1, bias=False)
        self._c_sig = nn.Sigmoid()
        self._h_avg = nn.AdaptiveAvgPool2d((1, None))
        self._h_conv = nn.Conv2d(in_channels, in_channels, 1, groups=in_channels, bias=False)
        self._w_avg = nn.AdaptiveAvgPool2d((None, 1))
        self._w_conv = nn.Conv2d(in_channels, in_channels, 1, groups=in_channels, bias=False)
        self._hw_conv = nn.Conv2d(in_channels, in_channels, ks,
                                  padding=ks // 2, padding_mode='reflect',
                                  groups=in_channels, bias=False)
        self._chw_conv = nn.Conv2d(in_channels, head_count, 1, bias=False)
        self._chw_sig = nn.Sigmoid()

    def forward(self, x):
        n, _, h, w = x.shape

        # 生成 DW-MHA 多头空间权重
        c_map = self._c_conv(self._c_avg(x))
        c_weight = self._c_sig(c_map)
        h_map = self._h_conv(self._h_avg(x))
        w_map = self._w_conv(self._w_avg(x))
        hw_map = self._hw_conv(w_map @ h_map)
        uia_weights = self._chw_sig(self._chw_conv(c_weight * hw_map))  # [b, h, H, W]
        # 标准注意力计算
        keys = self.keys(x).view(n, self.key_channels, -1)
        queries = self.queries(x).view(n, self.key_channels, -1)
        values = self.values(x).view(n, self.value_channels, -1)

        head_key = self.key_channels // self.head_count
        head_value = self.value_channels // self.head_count

        outputs = []
        for i in range(self.head_count):
            # 提取当前头的参数
            key = F.softmax(keys[:, i * head_key:(i + 1) * head_key, :], dim=2)
            query = F.softmax(queries[:, i * head_key:(i + 1) * head_key, :], dim=1)
            value = values[:, i * head_value:(i + 1) * head_value, :]

            # 应用 DW-MHA 空间权重
            head_weight = uia_weights[:, i].view(n, 1, h * w)  # [b, 1, H*W]
            weighted_value = value * head_weight  # 空间自适应调整

            # 注意力计算
            context = key @ weighted_value.transpose(1, 2)
            attended = (context.transpose(1, 2) @ query).view(n, head_value, h, w)
            outputs.append(attended)

        aggregated = torch.cat(outputs, dim=1)
        reprojected = self.reprojection(aggregated)
        return reprojected + x

class DPAB_Down(nn.Module):
    def __init__(self,in_channels,head_count,out_channels):
        super().__init__()
        self.in_channels = in_channels
        self.head_count = head_count
        self.out_channels = out_channels
        self.pool = nn.MaxPool2d(2)
        self.conv = nn.Sequential(
            DoubleConv(in_channels, out_channels),
        )
        self.pool4trans = nn.AdaptiveAvgPool2d((16, 16))
        self.attn = DW_MHA(in_channels,in_channels*2,head_count,in_channels*2)
        self.transition = nn.Conv2d(in_channels, out_channels, 1)

    def forward(self, x):
        x = self.pool(x)
        x_conv = self.conv(x)
        b, c, h, w = x_conv.shape
        x_trans = self.pool4trans(x)
        x_trans = self.attn(x_trans)
        x_trans = self.transition(x_trans)
        x_trans = F.interpolate(x_trans, size=(h, w), mode='bilinear')
        return x_conv + x_trans

class DPAB_Up(nn.Module):
    def __init__(self,in_channels,head_count,out_channels,bilinear=True):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.head_count = head_count
        # if bilinear, use the normal convolutions to reduce the number of channels
        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
            self.conv = DoubleConv(in_channels, out_channels, in_channels // 2)
        else:
            self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
            self.conv = DoubleConv(in_channels, out_channels)
        self.pool4trans = nn.AdaptiveAvgPool2d((16, 16))
        self.attn = DW_MHA(in_channels,in_channels*2,head_count,in_channels*2)
        self.transition = nn.Conv2d(in_channels, out_channels, 1)

    def forward(self, x1, x2):
        x1 = self.up(x1)
        # input is CHW
        diffY = x2.size()[2] - x1.size()[2]
        diffX = x2.size()[3] - x1.size()[3]

        x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2,
                        diffY // 2, diffY - diffY // 2])
        x = torch.cat([x2, x1], dim=1)
        x_conv = self.conv(x)
        b, c, h, w = x_conv.shape

        x_trans = self.pool4trans(x)
        x_trans = self.attn(x_trans)
        x_trans = self.transition(x_trans)
        x_trans = F.interpolate(x_trans, size=(h, w), mode='bilinear')
        return x_conv + x_trans


class OutConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(OutConv, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x):
        return self.conv(x)

class CCM(nn.Module):
    def __init__(self, n_channels, n_classes, img_size, bilinear=True):
        super().__init__()
        self.n_channels = n_channels
        self.n_classes = n_classes
        factor = 2 if bilinear else 1
        self.bilinear = bilinear


        self.inc = DoubleConv(n_channels, 16)

        self.down1 = DPAB_Down(16, 8, 32)
        self.down2 = DPAB_Down(32, 8, 64)
        self.down3 = DPAB_Down(64, 8, 128)
        self.down4 = DPAB_Down(128, 8, 128)


        self.up1 = DPAB_Up(256, 8, 64)
        self.up2 = DPAB_Up(128, 8, 32)
        self.up3 = DPAB_Up(64, 8, 16)
        self.up4 = DPAB_Up(32, 8, 16)

        self.outc = OutConv(16, 6)

        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        ### color balance
        b, c, h, w = x.shape
        I = x
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)

        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        maps = self.outc(x)
        maps = self.sigmoid(maps)

        T_r = maps[:, 0:1, :, :]
        T_g = maps[:, 1:2, :, :]
        T_b = maps[:, 2:3, :, :]
        B_r = maps[:, 3:4, :, :]
        B_g = maps[:, 4:5, :, :]
        B_b = maps[:, 5:6, :, :]

        R = I[:, 0:1, :, :]
        G = I[:, 1:2, :, :]
        B = I[:, 2:3, :, :]

        # === PCCP：应用物理反演公式做色彩校正 ===#
        eps = 1e-6
        R_corr = (R - B_r) / (T_r + eps)
        G_corr = (G - B_g) / (T_g + eps)
        B_corr = (B - B_b) / (T_b + eps)

        I_corr = torch.cat([R_corr, G_corr, B_corr], dim=1)  # (B,3,H,W)

        # === 修改部分：最后再做一次 normalize_img 确保数值落到 [0,1] ===#
        x_cc = normalize_img(I_corr)
        return x_cc


if __name__=='__main__':
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x=torch.randn(16,16,128,128)
    model=DW_MHA(16,32,8,32,3)
    y=model(x)
    print(model)
    print(y.shape)