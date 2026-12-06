import torch
from torch import nn


class LearnableDWT3D(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size=2, stride=2):
        super().__init__()
        # 相当于 learnable LL
        self.low_conv = nn.Conv3d(in_ch, out_ch, kernel_size, stride, bias=False)
        # 相当于 learnable HF
        self.high_conv = nn.Conv3d(in_ch, out_ch*7, kernel_size, stride, bias=False)

    def forward(self, x):
        LL = self.low_conv(x)
        HF = self.high_conv(x)  # shape: (B, out_ch*7, D/2, H/2, W/2)
        HF = torch.chunk(HF, 7, dim=1)  # 拆成 7 个子带
        return LL, HF
class LearnableIDWT3D(nn.Module):
    def __init__(self, in_ch, out_ch, k=2, s=2):
        super().__init__()
        self.low_up  = nn.ConvTranspose3d(in_ch,    out_ch, k, s, bias=False)
        self.high_up = nn.ConvTranspose3d(in_ch*7, out_ch, k, s, bias=False)
        # 正确初始化
        nn.init.kaiming_normal_(self.low_up.weight,  nonlinearity='linear')
        nn.init.kaiming_normal_(self.high_up.weight, nonlinearity='linear')

    def forward(self, LL, HF_list):
        # 1. 高频防 0
        HF = torch.cat([h.nan_to_num().clamp(min=1e-6) for h in HF_list], dim=1)
        # 2. 反卷积
        low  = self.low_up(LL)
        high = self.high_up(HF)
        # 3. 输出
        out = (low + high)


        return out