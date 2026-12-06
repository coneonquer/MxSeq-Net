import torch
import torch.nn as nn
import torch.nn.functional as F
from monai.networks.blocks import UnetrUpBlock
class DWConv3dBNReLU(nn.Module):
    """Depthwise + Pointwise Conv3D"""
    def __init__(self, in_ch, out_ch, k=3, s=1, p=1):
        super().__init__()
        self.block = nn.Sequential(
            # Depthwise
            nn.Conv3d(in_ch, in_ch, k, s, p, groups=in_ch, bias=False),
            nn.BatchNorm3d(in_ch),
            nn.ReLU(inplace=True),
            # Pointwise
            nn.Conv3d(in_ch, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm3d(out_ch),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.block(x)



class WaveletResidualFusionDecoder3D(nn.Module):
    """
    将 Wavelet 上采样 与 UnetrUpBlock 并行融合的解码块。
    输出 = UnetrUpBlock(decoder_output, skip) + WaveletDecoder3D(decoder_output, skip)
    """
    def __init__(
        self,
        spatial_dims: int = 3,
        in_channels: int = 48,
        skip_channels: int = 96,
        out_channels: int = 96,
        norm_name: str = "instance",
        att_reduction: int = 8,
        res_block: bool = True,
    ):
        super().__init__()


        # 小波分支
        self.wavelet_up = WaveletDecoder3D(
            in_channels=in_channels,
            skip_channels=skip_channels,
            out_channels=out_channels,
            att_reduction=att_reduction
        )
        self.unetr_up = nn.Sequential(
            nn.ConvTranspose3d(in_channels, out_channels, kernel_size=2, stride=2, bias=False),
            nn.BatchNorm3d(out_channels),
            nn.ReLU(inplace=True)
        )

        self.fuse_gate = nn.Sequential(
            nn.AdaptiveAvgPool3d(1),
            nn.Conv3d(out_channels * 2, out_channels // att_reduction, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv3d(out_channels // att_reduction, 1, kernel_size=1),
            nn.Sigmoid()
        )

        # ✅ DWConv 融合卷积
        self.dw_fuse = DWConv3dBNReLU(out_channels, out_channels)

        # ✅ 残差 refine
        self.res_conv = nn.Conv3d(out_channels, out_channels, kernel_size=1, bias=False)

    def forward(self, low_fea, skip):
        """
        low_fea: 来自上层 decoder 的特征
        skip: 对应 encoder 的 skip 特征
        """
        # 分支1：传统上采样 + 拼接
        up_fea = self.unetr_up(low_fea)

        # 分支2：小波上采样 + 高频融合
        wave_fea = self.wavelet_up(low_fea, skip)
        if wave_fea.shape[1] != up_fea.shape[1]:
            pad = up_fea.shape[1] - wave_fea.shape[1]
            wave_fea = F.pad(wave_fea, (0, 0, 0, 0, 0, 0, 0, pad))

        gate = self.fuse_gate(torch.cat([up_fea, wave_fea], dim=1))  # [B,1,1,1,1]
        fused = (1 - gate) * up_fea + gate * wave_fea

        # 5️⃣ DWConv refine + 残差
        out = self.dw_fuse(fused)
        out = out + self.res_conv(up_fea)
        return out
class HFAttention3D(nn.Module):
    """
    对 7 个 HF 子带做注意力加权
    输入: list of 7 tensors, 每个 [B,C,D,H,W]
    输出: list of 7 tensors, 经过注意力加权
    """
    def __init__(self, C, reduction=8):
        super().__init__()
        hidden = max(C // reduction, 4)
        # MLP: 全局池化 -> FC -> attention weights
        self.fc = nn.Sequential(
            nn.Conv3d(C*7, hidden, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv3d(hidden, 7, kernel_size=1),
            nn.Sigmoid()
        )

    def forward(self, HF_list):
        # HF_list: list of 7 tensors, each [B,C,D,H,W]
        B,C,D,H,W = HF_list[0].shape
        x = torch.cat(HF_list, dim=1)  # [B, 7*C, D,H,W]
        w = self.fc(x)                 # [B,7,D,H,W]
        # reshape weights方便广播
        w = w.view(B,7,1,D,H,W)
        # 加权
        HF_weighted = [h * w[:,i] for i,h in enumerate(HF_list)]
        return HF_weighted

# ------------------------------
# Wavelet Decoder 模块
# ------------------------------
class WaveletDecoder3D(nn.Module):
    """
    可学习 3D Wavelet Decoder，替代传统 decoder block
    """
    def __init__(self, in_channels, skip_channels, out_channels, att_reduction=8):
        """
        in_channels: low_fea 通道数
        skip_channels: encoder skip 通道数
        out_channels: 输出通道数
        """
        super().__init__()
        self.dwt3d = LearnableDWT3D(skip_channels, skip_channels)  # learnable DWT
        self.hf_att = HFAttention3D(skip_channels, reduction=att_reduction)
        self.idwt3d = LearnableIDWT3D(skip_channels, out_channels)  # learnable iDWT

        # 可选低频卷积进一步处理 LL
        self.low_conv = nn.Sequential(
            nn.Conv3d(in_channels, skip_channels, kernel_size=3, padding=1),
            nn.BatchNorm3d(skip_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, low_fea, skip):
        """
        low_fea: [B, in_channels, D_low, H_low, W_low]   (来自深层 decoder)
        skip:    [B, skip_channels, D_high, H_high, W_high] (encoder skip)
        """
        # 1) DWT: 拆 skip -> LL + 7 HF
        LL_enc, HF_list = self.dwt3d(skip)  # LL_enc unused; HF_list: 7 tensors [B,C,D,H,W]

        # 2) HF 注意力
        HF_weighted = self.hf_att(HF_list)  # list of 7 tensors

        # 3) 处理低频 low_fea -> LL
        LL = self.low_conv(low_fea)  # [B, skip_channels, D_low,H_low,W_low]

        # 4) iDWT
        out = self.idwt3d(LL, HF_weighted)  # [B, out_channels, D_high,H_high,W_high]

        return out


class LearnableDWT3D(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size=2, stride=2):
        super().__init__()
        self.low_conv  = nn.Conv3d(in_ch, out_ch, kernel_size, stride, bias=False)
        self.high_conv = nn.Conv3d(in_ch, out_ch*7, kernel_size, stride, bias=False)

    def forward(self, x):
        LL = self.low_conv(x)
        HF = self.high_conv(x)
        HF_list = torch.chunk(HF, 7, dim=1)
        return LL, HF_list

class LearnableIDWT3D(nn.Module):
    def __init__(self, in_ch, out_ch, k=2, s=2):
        super().__init__()
        self.low_up  = nn.ConvTranspose3d(in_ch,    out_ch, k, s, bias=False)
        self.high_up = nn.ConvTranspose3d(in_ch*7, out_ch, k, s, bias=False)
        nn.init.kaiming_normal_(self.low_up.weight,  nonlinearity='linear')
        nn.init.kaiming_normal_(self.high_up.weight, nonlinearity='linear')

    def forward(self, LL, HF_list):
        # 防止数值问题
        HF = torch.cat([torch.nan_to_num(h).clamp(min=1e-6) for h in HF_list], dim=1)
        low  = self.low_up(LL)
        high = self.high_up(HF)
        out = (low + high).clamp(min=-5., max=5.)
        return out


# ------------------------------
# 测试
# ------------------------------
if __name__ == "__main__":
    B = 1
    low_fea = torch.randn(B, 768, 32, 32, 32)
    skip = torch.randn(B, 384, 64, 64, 64)
    decoder =  WaveletResidualFusionDecoder3D(spatial_dims=3,in_channels=768,skip_channels= 384, out_channels=384)

    out = decoder(low_fea, skip)
    print("Output shape:", out.shape)  # expected [1, 384, 32,64,64]


