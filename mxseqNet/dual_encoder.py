from __future__ import annotations

from typing import List, Tuple

import torch.nn as nn
import torch
from functools import partial
from ..neural_network import SegmentationNetwork
from monai.networks.blocks import SABlock, MLPBlock
from monai.networks.blocks.dynunet_block import UnetOutBlock
from monai.networks.blocks.unetr_block import UnetrBasicBlock, UnetrUpBlock
from ..vision_lstm import xLSTMBlock_v3
from ..IDCBlock import InceptionDWConv3d
from ..fusionCollection import AdaptiveMixFusionExperts_v5,ConvFusion
from mamba_ssm import Mamba
from dynamic_network_architectures.building_blocks.residual_encoders import ResidualEncoder
import torch.nn.functional as F
class xLSTMBlock(nn.Module):
    def __init__(self, dim, depth, use_norm='group'):
        super().__init__()
        self.lstm = xLSTMBlock_v3(dim=dim, depth=depth)

        # depthwise conv for residual
        self.dwconv = nn.Conv3d(
            in_channels=dim,
            out_channels=dim,
            kernel_size=3,
            padding=1,
            groups=dim,
            bias=True
        )
        nn.init.kaiming_normal_(self.dwconv.weight, mode='fan_out', nonlinearity='relu')
        nn.init.zeros_(self.dwconv.bias)

        # bridge normalization before LSTM (防止输入爆炸)
        if use_norm == 'group':
            self.pre_norm = nn.GroupNorm(num_groups=8, num_channels=dim)
        elif use_norm == 'instance':
            self.pre_norm = nn.InstanceNorm3d(dim, affine=True, eps=1e-6)
        else:
            self.pre_norm = nn.LayerNorm(dim, eps=1e-6)

        # post norm (channel last)
        self.post_norm = nn.LayerNorm(dim, eps=1e-6)

        # residual scaling（防梯度爆炸）
        self.res_scale = nn.Parameter(torch.tensor(0.25))

        # dropout for stability
        self.dropout = nn.Dropout3d(p=0.1)

    def forward(self, x):
        # normalization bridge
        x = self.pre_norm(x)

        # LSTM feature
        out = self.lstm(x)

        # depthwise conv residual
        residual = self.dwconv(x)

        # scaled residual connection
        out = out + self.res_scale * residual

        # optional dropout for numeric stability
        out = self.dropout(out)

        # LayerNorm (channel last)
        out = out.permute(0, 2, 3, 4, 1).contiguous()
        out = self.post_norm(out)
        out = out.permute(0, 4, 1, 2, 3).contiguous()

        return out
class SEFusion(nn.Module):
    """Squeeze-and-Excitation 融合: 将两个分支特征拼接后通过 SE 生成通道权重"""
    def __init__(self, channels, reduction=16):
        super().__init__()
        hidden = max(channels // reduction, 4)
        self.fc1 = nn.Linear(channels * 2, hidden)
        self.fc2 = nn.Linear(hidden, channels * 2)

    def forward(self, a, b):
        B, C = a.shape[:2]
        spatial_ndim = a.ndim - 2
        if spatial_ndim == 3:
            pa = F.adaptive_avg_pool3d(a, 1).view(B, C)
            pb = F.adaptive_avg_pool3d(b, 1).view(B, C)
        else:
            pa = F.adaptive_avg_pool2d(a, 1).view(B, C)
            pb = F.adaptive_avg_pool2d(b, 1).view(B, C)

        x = torch.cat([pa, pb], dim=1)           # (B, 2C)
        x = F.relu(self.fc1(x))
        w = torch.sigmoid(self.fc2(x)).view(B, 2, C)  # (B,2,C)
        wa = w[:, 0, :].view(B, C, *([1] * spatial_ndim))
        wb = w[:, 1, :].view(B, C, *([1] * spatial_ndim))
        return a * wa + b * wb
class MlpChannel(nn.Module):
    def __init__(self, hidden_size, mlp_dim, ):
        super().__init__()
        self.fc1 = nn.Conv3d(hidden_size, mlp_dim, 1)
        self.act = nn.GELU()
        self.fc2 = nn.Conv3d(mlp_dim, hidden_size, 1)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.fc2(x)
        return x
class AttentionFusion(nn.Module):
    """简单通道注意力（加权和）"""
    def __init__(self, channels):
        super().__init__()
        self.w_a = nn.Parameter(torch.tensor(0.5))
        self.w_b = nn.Parameter(torch.tensor(0.5))
        self.sigmoid = nn.Sigmoid()

    def forward(self, a, b):
        wa = self.sigmoid(self.w_a)
        wb = self.sigmoid(self.w_b)
        return a * wa + b * wb
def GN(ch, num_groups=8):
    return nn.GroupNorm(num_groups=min(num_groups, ch), num_channels=ch, eps=1e-5)

class SharedCrossAttention3D(nn.Module):
    """
    高效 Cross-Attention，用于 3D 特征 (B, C, D, H, W)
    特点：
      - 支持 FlashAttention 自动启用
      - 自动下采样或窗口化防止显存爆炸
      - 残差连接 + LayerNorm 稳定收敛
    """
    def __init__(
        self,
        dim,
        num_heads=4,
        dropout=0.0,
        window_size=None,   # 可选：局部窗口化 cross-attention
        downsample_ratio=1, # 可选：下采样 cross-attention
    ):
        super().__init__()
        assert dim % num_heads == 0, "dim must be divisible by num_heads"

        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.window_size = window_size
        self.downsample_ratio = downsample_ratio

        # Q from A, K/V from B
        self.q_proj = nn.Conv3d(dim, dim, 1)
        self.k_proj = nn.Conv3d(dim, dim, 1)
        self.v_proj = nn.Conv3d(dim, dim, 1)

        # 输出投影
        self.out_proj = nn.Conv3d(dim, dim, 1)
        self.dropout = nn.Dropout(dropout)

        # 稳定性增强
        self.norm_q = nn.GroupNorm(8, dim)
        self.norm_k = nn.GroupNorm(8, dim)
        self.norm_v = nn.GroupNorm(8, dim)
        self.res_scale = nn.Parameter(torch.ones(1))  # learnable residual weight

    def forward(self, A, B):
        """
        A: (B, C, D, H, W) - Query来源
        B: (B, C, D, H, W) - Key/Value来源
        """
        Bsize, C, D, H, W = A.shape  # ✅ 不再使用 B_

        # -----------------------------
        # ① 可选下采样
        # -----------------------------
        if self.downsample_ratio > 1:
            A_ = F.avg_pool3d(A, self.downsample_ratio, self.downsample_ratio)
            B_down = F.avg_pool3d(B, self.downsample_ratio, self.downsample_ratio)
        else:
            A_, B_down = A, B

        D_, H_, W_ = A_.shape[2:]

        # -----------------------------
        # ② Q, K, V 投影
        # -----------------------------
        Q = self.norm_q(self.q_proj(A_))
        K = self.norm_k(self.k_proj(B_down))
        V = self.norm_v(self.v_proj(B_down))

        # [B, heads, N, head_dim]
        N = D_ * H_ * W_
        Q = Q.reshape(Bsize, self.num_heads, self.head_dim, N).transpose(-2, -1)
        K = K.reshape(Bsize, self.num_heads, self.head_dim, N)
        V = V.reshape(Bsize, self.num_heads, self.head_dim, N).transpose(-2, -1)
        # -----------------------------
        # ③ 高效注意力计算
        # -----------------------------
        try:
            # 若 PyTorch ≥ 2.0
            attn_out = F.scaled_dot_product_attention(
                Q, K.transpose(-2, -1), V, dropout_p=self.dropout.p, scale=self.scale
            )
        except Exception:
            # 回退普通实现
            attn = torch.matmul(Q, K) * self.scale
            attn = F.softmax(attn, dim=-1)
            attn = self.dropout(attn)
            attn_out = torch.matmul(attn, V)

        # -----------------------------
        # ④ 输出还原
        # -----------------------------
        out = attn_out.transpose(-2, -1).contiguous().view(Bsize, C, D_, H_, W_)
        out = self.out_proj(out)

        # -----------------------------
        # ⑤ 上采样回原尺寸（若使用下采样）
        # -----------------------------
        if self.downsample_ratio > 1:
            out = F.interpolate(out, size=(D, H, W), mode='trilinear', align_corners=False)

        # -----------------------------
        # ⑥ 残差连接
        # -----------------------------
        return A + self.res_scale * out

class DualHetTokenEncoder(nn.Module):
    def __init__(self, enc1, enc2, channels_list,
                 fusion_type='cbam', reduction=16, num_heads=4,
                 num_experts=4, top_k=2, expert_ratio=0.25):
        super().__init__()
        self.enc1 = enc1
        self.enc2 = enc2
        self.channels_list = channels_list
        sharedDim=channels_list[2] #第二层水平
        self.shared_expert = SharedCrossAttention3D(
            dim=sharedDim, #第二层水平
            num_heads=4,
            dropout=0.1)

        # 1) 原融合块（可保持 CBAM/SE/Cross 等逻辑不变）
        self.fusion_blocks = nn.ModuleList()
        for ch in channels_list:
            self.fusion_blocks.append(
                AdaptiveMixFusionExperts_v5(
                    dim=ch, num_experts=num_experts, top_k=top_k,
                    save_heatmap=False,
                    shared_dim=sharedDim,
                 shared_expert=self.shared_expert)
            )



    def forward(self, x):
        o1 = self.enc1(x)  # List[Tensor]
        o2 = self.enc2(x)
        fused = []

        for i, (a, b) in enumerate(zip(o1, o2)):
            f = self.fusion_blocks[i](a, b)  # 原融合块
            out = f
            fused.append(out)
        return fused


class ConcatFusion(nn.Module):
    def __init__(self, enc1, enc2, channels_list,
                 fusion_type='cbam', reduction=16, num_heads=4,
                 num_experts=4, top_k=2, expert_ratio=0.25):
        super().__init__()
        self.enc1 = enc1
        self.enc2 = enc2
        self.channels_list = channels_list

        # 1) 原融合块（可保持 CBAM/SE/Cross 等逻辑不变）
        self.fusion_blocks = nn.ModuleList()
        for ch in channels_list:
            self.fusion_blocks.append(
                ConvFusion(dim=ch,kernel_size=3)
            )



    def forward(self, x):
        o1 = self.enc1(x)  # List[Tensor]
        o2 = self.enc2(x)
        fused = []

        for i, (a, b) in enumerate(zip(o1, o2)):
            f = self.fusion_blocks[i](a, b)  # 原融合块
            out = f
            fused.append(out)
        return fused


class GSC(nn.Module):
    def __init__(self, in_channles) -> None:
        super().__init__()

        self.norm = GN(in_channles)
        self.norm2 = GN(in_channles)
        self.norm3 = GN(in_channles)
        self.norm4 = GN(in_channles)

        self.proj = nn.Conv3d(in_channles, in_channles, 3, 1, 1)
        # self.norm = nn.InstanceNorm3d(in_channles)
        self.nonliner = nn.ReLU()

        self.proj2 = nn.Conv3d(in_channles, in_channles, 3, 1, 1)
        # self.norm2 = nn.InstanceNorm3d(in_channles)
        self.nonliner2 = nn.ReLU()

        self.proj3 = nn.Conv3d(in_channles, in_channles, 1, 1, 0)
        # self.norm3 = nn.InstanceNorm3d(in_channles)
        self.nonliner3 = nn.ReLU()

        self.proj4 = nn.Conv3d(in_channles, in_channles, 1, 1, 0)
        # self.norm4 = nn.InstanceNorm3d(in_channles)
        self.nonliner4 = nn.ReLU()

    def forward(self, x):
        x_residual = x

        x1 = self.proj(x)
        x1 = self.norm(x1)
        x1 = self.nonliner(x1)

        x1 = self.proj2(x1)
        x1 = self.norm2(x1)
        x1 = self.nonliner2(x1)

        x2 = self.proj3(x)
        x2 = self.norm3(x2)
        x2 = self.nonliner3(x2)

        x = x1 + x2
        x = self.proj4(x)
        x = self.norm4(x)
        x = self.nonliner4(x)

        return x + x_residual

class TransformerStage(nn.Module):
    """
    可重复堆叠的 Transformer Stage（Pre-Norm 版本）
    Args:
        dim: 通道数
        num_heads: 头数
        mlp_ratio: MLP 隐藏层倍率
        depth: 重复几次 (Norm+SA+Norm+MLP)
    """
    def __init__(self, dim, num_heads, mlp_ratio=4.0, depth=2):
        super().__init__()
        self.blocks = nn.ModuleList()
        for _ in range(depth):
            self.blocks.append(nn.ModuleList([
                nn.LayerNorm(dim),                       # ① SA 前 Norm
                SABlock(hidden_size=dim, num_heads=num_heads, qkv_bias=True, use_flash_attention=True),
                nn.LayerNorm(dim),                       # ② MLP 前 Norm
                MLPBlock(hidden_size=dim, mlp_dim=int(dim * mlp_ratio))
            ]))

    def forward(self, x):
        for norm1, sa, norm2, mlp in self.blocks:
            # Pre-Norm + 残差
            x = x + sa(norm1(x))
            x = x + mlp(norm2(x))
        return x

class LayerNorm(nn.Module):
    r""" LayerNorm that supports two data formats: channels_last (default) or channels_first.
    The ordering of the dimensions in the inputs. channels_last corresponds to inputs with
    shape (batch_size, height, width, channels) while channels_first corresponds to inputs
    with shape (batch_size, channels, height, width).
    """

    def __init__(self, normalized_shape, eps=1e-6, data_format="channels_last"):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.eps = eps
        self.data_format = data_format
        if self.data_format not in ["channels_last", "channels_first"]:
            raise NotImplementedError
        self.normalized_shape = (normalized_shape,)

    def forward(self, x):
        if self.data_format == "channels_last":
            return F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        elif self.data_format == "channels_first":
            u = x.mean(1, keepdim=True)
            s = (x - u).pow(2).mean(1, keepdim=True)
            x = (x - u) / torch.sqrt(s + self.eps)
            x = self.weight[:, None, None, None] * x + self.bias[:, None, None, None]

            return x

class MambaLayer(nn.Module):  # Tru-ori-mamba 三次扫描 mamba
    def __init__(self, dim, d_state=16, d_conv=4, expand=2, num_slices=None):
        super().__init__()
        self.dim = dim
        self.norm = nn.LayerNorm(dim)
        self.mamba = Mamba(
            d_model=dim,  # Model dimension d_model
            d_state=d_state,  # SSM state expansion factor
            d_conv=d_conv,  # Local convolution width
            expand=expand,  # Block expansion factor
            bimamba_type="v3",
            nslices=num_slices,
        )

    def forward(self, x):
        B, C = x.shape[:2]
        x_skip = x
        assert C == self.dim
        n_tokens = x.shape[2:].numel()
        img_dims = x.shape[2:]
        x_flat = x.reshape(B, C, n_tokens).transpose(-1, -2)
        x_norm = self.norm(x_flat)
        x_mamba = self.mamba(x_norm)

        out = x_mamba.transpose(-1, -2).reshape(B, C, *img_dims)


        out = out + x_skip

        return out

from einops import rearrange
class MambaLayer_ToOM(nn.Module): #三方向扫描ToM
    def __init__(self, dim, d_state=16, d_conv=4, expand=2, num_slices=None):
        super().__init__()
        self.dim = dim
        self.norm = nn.LayerNorm(dim)
        self.mamba = Mamba(
            d_model=dim,  # Model dimension d_model
            d_state=d_state,  # SSM state expansion factor
            d_conv=d_conv,  # Local convolution width
            expand=expand,  # Block expansion factor
        )

    def mamba_forward(self, x):
        B, C = x.shape[:2]
        n_tokens = x.shape[2:].numel()
        img_dims = x.shape[2:]
        x = x.reshape(B, C, n_tokens).transpose(-1, -2)
        x = self.norm(x)
        x = self.mamba(x)
        x = x.transpose(-1, -2).reshape(B, C, *img_dims)

        return x

    def forward(self, x):
        x_skip = x
        out_x_1 = self.mamba_forward(x) #d w h
        x_2 = rearrange(x, "b c d w h -> b c w d h")
        out_x_2 = self.mamba_forward(x_2)#w d h
        out_x_2 = rearrange(out_x_2, "b c w d h -> b c d w h")
        x_3 = rearrange(x, "b c d w h -> b c h w d")
        out_x_3 = self.mamba_forward(x_3)#h w d
        out_x_3 = rearrange(out_x_3, "b c h w d -> b c d w h")
        out = out_x_1 + out_x_2 + out_x_3
        out = out + x_skip
        return out


class InNextMambaLayer(nn.Module):  # Tru-ori-mamba 三次扫描 mamba
    def __init__(self, dim, d_state=16, d_conv=4, expand=2, num_slices=None):
        super().__init__()
        self.dim = dim
        self.norm = nn.LayerNorm(dim)
        self.inNeXtBlock=InceptionDWConv3d(dim)
        self.mamba = Mamba(
            d_model=dim,  # Model dimension d_model
            d_state=d_state,  # SSM state expansion factor
            d_conv=d_conv,  # Local convolution width
            expand=expand,  # Block expansion factor
            bimamba_type="v3",
            nslices=num_slices,
        )


    def forward(self, x):
        B, C = x.shape[:2]
        x_skip = self.inNeXtBlock(x)
        assert C == self.dim
        n_tokens = x.shape[2:].numel()
        img_dims = x.shape[2:]
        x_flat = x.reshape(B, C, n_tokens).transpose(-1, -2)
        x_norm = self.norm(x_flat)
        x_mamba = self.mamba(x_norm)

        out = x_mamba.transpose(-1, -2).reshape(B, C, *img_dims)
        out = out + x_skip

        return out






from dynamic_network_architectures.building_blocks.simple_conv_blocks import StackedConvBlocks








class DuwtEncoder_woAMFE(nn.Module):
    def __init__(self, in_chans=1, depths=[2, 2, 2, 2], dims=[48, 96, 192, 384],
                 drop_path_rate=0., layer_scale_init_value=1e-6, out_indices=[0, 1, 2, 3],fusion_type='attention'):
        super().__init__()


        # self.shared_patch_embed =nn.Sequential(
        #       nn.Conv3d(in_chans, dims[0], kernel_size=7, stride=2, padding=3),
        #       )
        self.shared_patch_embed = StackedConvBlocks(
            num_convs=1,
            conv_op=nn.Conv3d,
            input_channels=in_chans,
            output_channels=dims[0],
            kernel_size=(5, 5, 5),
            initial_stride=2,  # 关键：减半
            conv_bias=True,
            norm_op=nn.InstanceNorm3d,
            # 不要写 padding=xxx
        )

        self.hy_mamba_xlstm = HybridMambaXLSTMEncoder(depths=depths,dims=dims,drop_path_rate=drop_path_rate, layer_scale_init_value=layer_scale_init_value, out_indices=out_indices)

        # self.hy_mamba_transformer = HybridMambaTransformerEncoder(depths=depths,dims=dims,drop_path_rate=drop_path_rate, layer_scale_init_value=layer_scale_init_value, out_indices=out_indices)
        self.resEncoder = ResidualEncoder(input_channels =48, n_stages=4, features_per_stage=[48,96,192,384], conv_op=nn.Conv3d,
                             kernel_sizes=[[3, 3, 3] for _ in range(4)], strides=[[1, 1, 1], [2, 2, 2], [2, 2, 2], [2, 2, 2]],
                             n_blocks_per_stage=[1, 3, 4, 6], conv_bias=True, norm_op=nn.InstanceNorm3d, norm_op_kwargs={"eps": 1e-5, "affine": True},
                                       return_skips=True, disable_default_stem=True
                             )

        self.fusion = ConcatFusion(
            self.resEncoder,
            self.hy_mamba_xlstm,
            channels_list=[48, 96, 192, 384],
            fusion_type=fusion_type
        )



    def forward(self, x):
        x = self.shared_patch_embed(x)  # 先patch 1 48 /2 /2 /2
        outs = self.fusion(x)
        return outs


class DuwtEncoderRight(nn.Module):
    def __init__(self, in_chans=1, depths=[2, 2, 2, 2], dims=[48, 96, 192, 384],
                 drop_path_rate=0., layer_scale_init_value=1e-6, out_indices=[0, 1, 2, 3], fusion_type='attention'):
        super().__init__()

        self.shared_patch_embed = StackedConvBlocks(
            num_convs=1,
            conv_op=nn.Conv3d,
            input_channels=in_chans,
            output_channels=dims[0],
            kernel_size=(5, 5, 5),
            initial_stride=2,  # 关键：减半
            conv_bias=True,
            norm_op=nn.InstanceNorm3d,
        )

        self.hy_mamba_xlstm = HybridMambaXLSTMEncoder(depths=depths, dims=dims, drop_path_rate=drop_path_rate,
                                                      layer_scale_init_value=layer_scale_init_value,
                                                      out_indices=out_indices)

    def forward(self, x):
        x = self.shared_patch_embed(x)  # 先patch
        outs = self.hy_mamba_xlstm(x)  # 右分支

        return outs


class DuwtEncoderLeft(nn.Module):
    def __init__(self, in_chans=1, depths=[2, 2, 2, 2], dims=[48, 96, 192, 384],
                 drop_path_rate=0., layer_scale_init_value=1e-6, out_indices=[0, 1, 2, 3],fusion_type='attention'):
        super().__init__()

        self.shared_patch_embed = StackedConvBlocks(
            num_convs=1,
            conv_op=nn.Conv3d,
            input_channels=in_chans,
            output_channels=dims[0],
            kernel_size=(5, 5, 5),
            initial_stride=2,  # 关键：减半
            conv_bias=True,
            norm_op=nn.InstanceNorm3d,
        )

        self.resEncoder = ResidualEncoder(input_channels=48, n_stages=4, features_per_stage=[48, 96, 192, 384],
                                          conv_op=nn.Conv3d,
                                          kernel_sizes=[[3, 3, 3] for _ in range(4)],
                                          strides=[[1, 1, 1], [2, 2, 2], [2, 2, 2], [2, 2, 2]],
                                          n_blocks_per_stage=[1, 3, 4, 6], conv_bias=True, norm_op=nn.InstanceNorm3d,
                                          norm_op_kwargs={"eps": 1e-5, "affine": True},
                                          return_skips=True, disable_default_stem=True
                                          )

    def forward(self, x):
        x = self.shared_patch_embed(x)  # 先patch
        outs = self.resEncoder(x)  # 左分支


        return outs
