# This file is licensed under AGPL-3.0
# Copyright (c) NXAI GmbH and its affiliates 2024
# Benedikt Alkin, Maximilian Beck, Korbinian Pöppel
import math
from enum import Enum

import einops
import torch
import torch.nn.functional as F
from monai.networks.blocks import PatchEmbeddingBlock
from monai.networks.nets import PatchMerging
from torch import nn
from torch.utils.checkpoint import checkpoint

from .vision_lstm_util import interpolate_sincos, to_ntuple, VitPatchEmbed, VitPosEmbed2d, DropPath


class SequenceTraversal(Enum):
    ROWWISE_FROM_TOP_LEFT = "rowwise_from_top_left"
    ROWWISE_FROM_BOT_RIGHT = "rowwise_from_bot_right"


def bias_linspace_init_(param: torch.Tensor, start: float = 3.4, end: float = 6.0) -> torch.Tensor:
    """Linearly spaced bias init across dimensions."""
    assert param.dim() == 1, f"param must be 1-dimensional (typically a bias), got {param.dim()}"
    n_dims = param.shape[0]
    init_vals = torch.linspace(start, end, n_dims)
    with torch.no_grad():
        param.copy_(init_vals)
    return param


def small_init_(param: torch.Tensor, dim: int) -> torch.Tensor:
    """
    Fills the input Tensor with values according to the method described in Transformers without Tears: Improving
    the Normalization of Self-Attention - Nguyen, T. & Salazar, J. (2019), using a normal distribution.
    Adopted from https://github.com/EleutherAI/gpt-neox/blob/main/megatron/model/init_functions.py.
    """
    std = math.sqrt(2 / (5 * dim))
    torch.nn.init.normal_(param, mean=0.0, std=std)
    return param


def wang_init_(param: torch.Tensor, dim: int, num_blocks: int):
    """ Adopted from https://github.com/EleutherAI/gpt-neox/blob/main/megatron/model/init_functions.py. """
    std = 2 / num_blocks / math.sqrt(dim)
    torch.nn.init.normal_(param, mean=0.0, std=std)
    return param

def parallel_stabilized_simple_window(
    queries, keys, values, igate_preact, fgate_preact,
    window_size=512, stabilize_rowwise=True, eps=1e-6, chunk_size=128
):
    """
    改造版 mLSTM，支持超长序列，采用局部滑窗类似 Swin Transformer。
    每个 token 仅依赖前 window_size 步，显存固定。
    """
    B, NH, S, DH = queries.shape
    _dtype, _device = queries.dtype, queries.device

    # 忘门累积
    log_fgates = torch.nn.functional.logsigmoid(fgate_preact)  # (B, NH, S, 1)
    log_fgates_cumsum = torch.cumsum(log_fgates, dim=-2)

    keys_scaled = keys / math.sqrt(DH)
    h_tilde_state = torch.zeros_like(queries)

    for start in range(0, S, chunk_size):
        end = min(start + chunk_size, S)
        q_chunk = queries[:, :, start:end, :]
        ig_chunk = igate_preact[:, :, start:end, :]

        # 窗口起始位置
        left = max(0, start - window_size)
        k_window = keys_scaled[:, :, left:end, :]
        v_window = values[:, :, left:end, :]
        fg_window = log_fgates_cumsum[:, :, left:end, :]

        # 当前 chunk 与窗口内历史的因果 mask
        chunk_len = end - start
        window_len = end - left
        i = torch.arange(chunk_len, device=_device).view(1, 1, -1, 1) + (start - left)
        j = torch.arange(window_len, device=_device).view(1, 1, 1, -1)
        causal_mask = i >= j  # (1,1,chunk_len,window_len)

        # forget gate 矩阵
        log_fg_matrix = fg_window[:, :, start-left:end-left, None, 0] - fg_window[:, :, None, :, 0]
        log_fg_matrix = torch.where(causal_mask, log_fg_matrix, -float("inf"))  # (B,NH,chunk_len,window_len)

        # D矩阵
        log_D_matrix = log_fg_matrix + ig_chunk  # 自动广播到窗口长度
        if stabilize_rowwise:
            max_log_D, _ = torch.max(log_D_matrix, dim=-1, keepdim=True)
        else:
            max_log_D = torch.max(log_D_matrix.view(B, NH, -1), dim=-1, keepdim=True)[0].unsqueeze(-1)
        D_matrix = torch.exp(log_D_matrix - max_log_D)

        # 注意力计算
        qk = q_chunk @ k_window.transpose(-2, -1)  # (B,NH,chunk_len,window_len)
        C_matrix = qk * D_matrix
        normalizer = torch.maximum(C_matrix.sum(dim=-1, keepdim=True).abs(), torch.exp(-max_log_D))
        C_matrix_normalized = C_matrix / (normalizer + eps)

        # 输出累加
        h_tilde_state[:, :, start:end, :] = C_matrix_normalized @ v_window

    return h_tilde_state



def parallel_stabilized_simple(
        queries: torch.Tensor,
        keys: torch.Tensor,
        values: torch.Tensor,
        igate_preact: torch.Tensor,
        fgate_preact: torch.Tensor,
        lower_triangular_matrix: torch.Tensor = None,
        stabilize_rowwise: bool = True,
        eps: float = 1e-6,
) -> torch.Tensor:
    """
    This is the mLSTM cell in parallel form.
    This version is stabilized. We control the range of exp() arguments by
    ensuring that they are always smaller than 0.0 by subtracting the maximum.

    Args:
        :param queries: (torch.Tensor) (B, NH, S, DH)
        :param keys: (torch.Tensor) (B, NH, S, DH)
        :param values: (torch.Tensor) (B, NH, S, DH)
        :param igate_preact: (torch.Tensor) (B, NH, S, 1)
        :param fgate_preact: (torch.Tensor) (B, NH, S, 1)
        :param lower_triangular_matrix: (torch.Tensor) (S,S). Defaults to None.
        :param stabilize_rowwise: (bool) Wether to stabilize the combination matrix C rowwise (take maximum per row).
            Alternative: Subtract the maximum over all rows. Defaults to True.
        :param eps: (float) small constant to avoid division by 0. Defaults to 1e-6.

    Returns:
        torch.Tensor: (B, NH, S, DH), h_tilde_state
    """

    B, NH, S, DH = queries.shape
    _dtype, _device = queries.dtype, queries.device

    # forget gate matrix
    log_fgates = torch.nn.functional.logsigmoid(fgate_preact)  # (B, NH, S, 1)
    if lower_triangular_matrix is None or S < lower_triangular_matrix.size(-1):
        ltr = torch.tril(torch.ones((S, S), dtype=torch.bool, device=_device))
    else:
        ltr = lower_triangular_matrix
    assert ltr.dtype == torch.bool, f"lower_triangular_matrix must be of dtype bool, got {ltr.dtype}"

    log_fgates_cumsum = torch.cat(
        [
            torch.zeros((B, NH, 1, 1), dtype=_dtype, device=_device),
            torch.cumsum(log_fgates, dim=-2),
        ],
        dim=-2,
    )  # (B, NH, S+1, 1)
    # for each batch/head this is a matrix of shape (S+1, S+1) containing the cumsum of the log forget gate values
    # in the second dimension (colum dimension). Each row has the same is a copy of the first row.
    # First entry of each row is zero.
    rep_log_fgates_cumsum = log_fgates_cumsum.repeat(1, 1, 1, S + 1)  # (B, NH, S+1, S+1)
    # Now in each row cut off / subtract the forgetgate values of the later timesteps
    # where col j > row i
    _log_fg_matrix = rep_log_fgates_cumsum - rep_log_fgates_cumsum.transpose(-2, -1)  # (B, NH, S+1, S+1)
    # Causal masking & selection of the correct submatrix, such that forgetgate at timestep t is not applied
    # to the input at timestep t
    log_fg_matrix = torch.where(ltr, _log_fg_matrix[:, :, 1:, 1:], -float("inf"))  # (B, NH, S, S)

    # gate decay matrix D (combination of forget gate and input gate)
    log_D_matrix = log_fg_matrix + igate_preact.transpose(-2, -1)  # (B, NH, S, S)
    # D matrix stabilization
    if stabilize_rowwise:
        max_log_D, _ = torch.max(log_D_matrix, dim=-1, keepdim=True)  # (B, NH, S, 1)
    else:
        max_log_D = torch.max(log_D_matrix.view(B, NH, -1), dim=-1, keepdim=True)[0].unsqueeze(-1)
        # (B, NH, 1, 1)
    log_D_matrix_stabilized = log_D_matrix - max_log_D  # (B, NH, S, S)
    D_matrix = torch.exp(log_D_matrix_stabilized)  # (B, NH, S, S)

    keys_scaled = keys / math.sqrt(DH)
    # print(torch.cuda.memory_summary())
    # combination matrix C
    qk_matrix = queries @ keys_scaled.transpose(-2, -1)  # (B, NH, S, S)
    C_matrix = qk_matrix * D_matrix  # (B, NH, S, S)
    normalizer = torch.maximum(C_matrix.sum(dim=-1, keepdim=True).abs(), torch.exp(-max_log_D))  # (B, NH, S, 1)
    # (B, NH, S, S)
    C_matrix_normalized = C_matrix / (normalizer + eps)

    # retrieved values
    h_tilde_state = C_matrix_normalized @ values  # (B, NH, S, DH)

    return h_tilde_state


class LinearHeadwiseExpand(nn.Module):
    """
    This is a structured projection layer that projects the input to a higher dimension.
    It only allows integer up-projection factors, i.e. the output dimension is a multiple of the input dimension.
    """

    def __init__(self, dim, num_heads, bias=False):
        super().__init__()
        assert dim % num_heads == 0
        self.dim = dim
        self.num_heads = num_heads

        dim_per_head = dim // num_heads
        self.weight = nn.Parameter(torch.empty(num_heads, dim_per_head, dim_per_head))
        if bias:
            self.bias = nn.Parameter(torch.empty(dim))
        else:
            self.bias = None
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.normal_(self.weight.data, mean=0.0, std=math.sqrt(2 / 5 / self.weight.shape[-1]))
        if self.bias is not None:
            nn.init.zeros_(self.bias.data)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = einops.rearrange(x, "... (nh d) -> ... nh d", nh=self.num_heads)
        x = einops.einsum(
            x,
            self.weight,
            "... nh d, nh out_d d -> ... nh out_d",
        )
        x = einops.rearrange(x, "... nh out_d -> ... (nh out_d)")
        if self.bias is not None:
            x = x + self.bias
        return x

    def extra_repr(self):
        return (
            f"dim={self.dim}, "
            f"num_heads={self.num_heads}, "
            f"bias={self.bias is not None}, "
        )


class CausalConv1d(nn.Module):
    """
    Implements causal depthwise convolution of a time series tensor.
    Input:  Tensor of shape (B,T,F), i.e. (batch, time, feature)
    Output: Tensor of shape (B,T,F)

    Args:
        feature_dim: number of features in the input tensor
        kernel_size: size of the kernel for the depthwise convolution
        causal_conv_bias: whether to use bias in the depthwise convolution
        channel_mixing: whether to use channel mixing (i.e. groups=1) or not (i.e. groups=feature_dim)
                        If True, it mixes the convolved features across channels.
                        If False, all the features are convolved independently.
    """

    def __init__(self, dim, kernel_size=4, bias=True):
        super().__init__()
        self.dim = dim
        self.kernel_size = kernel_size
        self.bias = bias
        # padding of this size assures temporal causality.
        self.pad = kernel_size - 1
        self.conv = nn.Conv1d(
            in_channels=dim,
            out_channels=dim,
            kernel_size=kernel_size,
            padding=self.pad,
            groups=dim,
            bias=bias,
        )
        self.reset_parameters()

    def reset_parameters(self):
        self.conv.reset_parameters()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # conv requires dim first
        x = einops.rearrange(x, "b l d -> b d l")
        # causal conv1d
        x = self.conv(x)
        x = x[:, :, :-self.pad]
        # back to dim last
        x = einops.rearrange(x, "b d l -> b l d")
        return x


class LayerNorm(nn.Module):
    """ LayerNorm but with an optional bias. PyTorch doesn't support simply bias=False. """

    def __init__(
            self,
            ndim: int = -1,
            weight: bool = True,
            bias: bool = False,
            eps: float = 1e-5,
            residual_weight: bool = True,
    ):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(ndim)) if weight else None
        self.bias = nn.Parameter(torch.zeros(ndim)) if bias else None
        self.eps = eps
        self.residual_weight = residual_weight
        self.ndim = ndim
        self.reset_parameters()

    @property
    def weight_proxy(self) -> torch.Tensor:
        if self.weight is None:
            return None
        if self.residual_weight:
            return 1.0 + self.weight
        else:
            return self.weight

    def forward(self, x: torch.Tensor) -> torch.Tensor:

        return F.layer_norm(
            x,
            normalized_shape=(self.ndim,),
            weight=self.weight_proxy,
            bias=self.bias,
            eps=self.eps,
        )

    def reset_parameters(self):
        if self.weight_proxy is not None:
            if self.residual_weight:
                nn.init.zeros_(self.weight)
            else:
                nn.init.ones_(self.weight)
        if self.bias is not None:
            nn.init.zeros_(self.bias)


class MultiHeadLayerNorm(LayerNorm):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        assert x.ndim == 4, "Input must be 4D tensor (B, NH, S, DH)"
        B, NH, S, DH = x.shape

        gn_in_1 = x.transpose(1, 2)  # (B, S, NH, DH)
        gn_in_2 = gn_in_1.reshape(B * S, NH * DH)  # (B * S, NH * DH)
        out = F.group_norm(
            gn_in_2,
            num_groups=NH,
            weight=self.weight_proxy,
            bias=self.bias,
            eps=self.eps,
        )  # .to(x.dtype)
        # (B * S), (NH * DH) -> (B, S, NH, DH) -> (B, NH, S, DH)
        out = out.view(B, S, NH, DH).transpose(1, 2)
        return out


class MatrixLSTMCell(nn.Module):
    def __init__(self, dim, num_heads):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads

        self.igate = nn.Linear(3 * dim, num_heads)
        self.fgate = nn.Linear(3 * dim, num_heads)
        self.outnorm = MultiHeadLayerNorm(ndim=dim, weight=True, bias=False)
        self.causal_mask_cache = {}
        self.reset_parameters()

    # def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    #     B, S, _ = q.shape  # (B, S, H)
    #
    #     if_gate_input = torch.cat([q, k, v], dim=-1)
    #     q = q.view(B, S, self.num_heads, -1)  # (B, S, NH, DH)
    #     k = k.view(B, S, self.num_heads, -1)  # (B, S, NH, DH)
    #     v = v.view(B, S, self.num_heads, -1)  # (B, S, NH, DH)
    #
    #     q = q.transpose(1, 2)  # (B, NH, S, DH)
    #     k = k.transpose(1, 2)  # (B, NH, S, DH)
    #     v = v.transpose(1, 2)  # (B, NH, S, DH)
    #
    #     # compute input and forget gate pre-activations
    #     igate_preact = self.igate(if_gate_input)  # (B, S, NH)
    #     igate_preact = igate_preact.transpose(-1, -2).unsqueeze(-1)  # (B, NH, S, 1)
    #     fgate_preact = self.fgate(if_gate_input)  # (B, S, NH)
    #     fgate_preact = fgate_preact.transpose(-1, -2).unsqueeze(-1)  # (B, NH, S, 1)#
    #
    #     # cache causal mask to avoid memory allocation in every iteration
    #     if S in self.causal_mask_cache:
    #         causal_mask = self.causal_mask_cache[(S, str(q.device))]
    #     else:
    #         causal_mask = torch.tril(torch.ones(S, S, dtype=torch.bool, device=q.device))
    #         self.causal_mask_cache[(S, str(q.device))] = causal_mask
    #
    #
    #     h_state = parallel_stabilized_simple(
    #         queries=q,
    #         keys=k,
    #         values=v,
    #         igate_preact=igate_preact,
    #         fgate_preact=fgate_preact,
    #         lower_triangular_matrix=causal_mask,
    #     )  # (B, NH, S, DH)
    #
    #     h_state_norm = self.outnorm(h_state)  # (B, NH, S, DH)
    #     h_state_norm = h_state_norm.transpose(1, 2).reshape(B, S, -1)  # (B, NH, S, DH) -> (B, S, NH, DH) -> (B, S, H)
    #
    #     return h_state_norm

    def forward(self, q, k, v):
        # ① 判断是否需要重计算（训练阶段才开）
        if self.training and q.requires_grad:
            return checkpoint(self._forward, q, k, v, use_reentrant=False)
        else:
            return self._forward(q, k, v)
    def _forward(self, q, k, v):
        # ② 原逻辑原封不动搬进来
        B, S, _ = q.shape
        if_gate_input = torch.cat([q, k, v], dim=-1)
        q = q.view(B, S, self.num_heads, -1).transpose(1, 2)
        k = k.view(B, S, self.num_heads, -1).transpose(1, 2)
        v = v.view(B, S, self.num_heads, -1).transpose(1, 2)

        igate_preact = self.igate(if_gate_input).transpose(-1, -2).unsqueeze(-1)
        fgate_preact = self.fgate(if_gate_input).transpose(-1, -2).unsqueeze(-1)

        causal_mask = self.get_causal_mask(S, q.device)  # 提取成方法，避免缓存问题
        h_state = parallel_stabilized_simple(
            queries=q, keys=k, values=v,
            igate_preact=igate_preact, fgate_preact=fgate_preact,
            lower_triangular_matrix=causal_mask,
        )

        # h_state = parallel_stabilized_simple_window(
        #     queries=q, keys=k, values=v,
        #     igate_preact=igate_preact, fgate_preact=fgate_preact
        # )
        h_state_norm = self.outnorm(h_state)
        return h_state_norm.transpose(1, 2).reshape(B, S, -1)






    def get_causal_mask(self, S, device):
        key = (S, str(device))
        if key not in self.causal_mask_cache:
            self.causal_mask_cache[key] = torch.tril(torch.ones(S, S, dtype=torch.bool, device=device))
        return self.causal_mask_cache[key]



    def reset_parameters(self):
        self.outnorm.reset_parameters()
        # forget gate initialization
        torch.nn.init.zeros_(self.fgate.weight)
        bias_linspace_init_(self.fgate.bias, start=3.0, end=6.0)
        # input gate initialization
        torch.nn.init.zeros_(self.igate.weight)
        torch.nn.init.normal_(self.igate.bias, mean=0.0, std=0.1)


class ViLLayer(nn.Module): #这个模块结合了卷积操作和矩阵长短期记忆（Matrix LSTM）操作来处理输入数据。
    def __init__(
            self,
            dim,
            direction,
            expansion=2,
            qkv_block_size=4,
            proj_bias=False,
            conv_bias=True,
            kernel_size=4,
    ):
        super().__init__()
        if dim % qkv_block_size != 0:
            qkv_block_size=2
        # assert dim % qkv_block_size == 0
        self.dim = dim
        self.direction = direction
        self.expansion = expansion
        self.qkv_block_size = qkv_block_size
        self.proj_bias = proj_bias
        self.conv_bias = conv_bias
        self.kernel_size = kernel_size

        inner_dim = expansion * dim
        num_heads = inner_dim // qkv_block_size
        self.proj_up = nn.Linear( #一个线性层，用于将输入数据的维度从 dim 扩展到 2 * inner_dim。
            in_features=dim,
            out_features=2 * inner_dim,
            bias=proj_bias,
        )
        #_proj, k_proj, v_proj: 这些是 LinearHeadwiseExpand 类型的线性层，
        # 用于从扩展后的数据中生成 queries, keys, values。它们的头部数量为 num_heads。
        self.q_proj = LinearHeadwiseExpand(
            dim=inner_dim,
            num_heads=num_heads,
            bias=proj_bias,
        )
        self.k_proj = LinearHeadwiseExpand(
            dim=inner_dim,
            num_heads=num_heads,
            bias=proj_bias,
        )
        self.v_proj = LinearHeadwiseExpand(
            dim=inner_dim,
            num_heads=num_heads,
            bias=proj_bias,
        )
     #conv1d: 一个因果卷积层 (CausalConv1d)，用于在时间维度上进行卷积操作。
        self.conv1d = CausalConv1d(
            dim=inner_dim,
            kernel_size=kernel_size,
            bias=conv_bias,
        )
        self.mlstm_cell = MatrixLSTMCell(
            dim=inner_dim,
            num_heads=qkv_block_size,
        )
        self.learnable_skip = nn.Parameter(torch.ones(inner_dim))

        self.proj_down = nn.Linear(
            in_features=inner_dim,
            out_features=dim,
            bias=proj_bias,
        )
        self.reset_parameters() #reset_parameters 函数用于初始化各个子模块的参数

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, S, _ = x.shape #获取输入张量的形状 (B, S, D)，其中 B 是批量大小，S 是序列长度，D 是输入维度。

        # alternate direction in successive layers
        if self.direction == SequenceTraversal.ROWWISE_FROM_TOP_LEFT: #如果损左上到右下
            pass
        elif self.direction == SequenceTraversal.ROWWISE_FROM_BOT_RIGHT:
            x = x.flip(dims=[1])
        else:
            raise NotImplementedError

        # up-projection
        x_inner = self.proj_up(x) #将输入数据投影到高维空间。
        x_mlstm, z = torch.chunk(x_inner, chunks=2, dim=-1) # 将高维数据分成两部分，分别用于 Matrix LSTM 和输出（z）。

        # mlstm branch 左边
        x_mlstm_conv = self.conv1d(x_mlstm)
        x_mlstm_conv_act = F.silu(x_mlstm_conv)
        q = self.q_proj(x_mlstm_conv_act)
        k = self.k_proj(x_mlstm_conv_act)
        v = self.v_proj(x_mlstm)
        h_tilde_state = self.mlstm_cell(q=q, k=k, v=v)
        h_tilde_state_skip = h_tilde_state + (self.learnable_skip * x_mlstm_conv_act)

        # output / z branch
        h_state = h_tilde_state_skip * F.silu(z)

        # down-projection
        x = self.proj_down(h_state)

        # reverse alternating flip
        if self.direction == SequenceTraversal.ROWWISE_FROM_TOP_LEFT:
            pass
        elif self.direction == SequenceTraversal.ROWWISE_FROM_BOT_RIGHT:
            x = x.flip(dims=[1])
        else:
            raise NotImplementedError

        return x

    def reset_parameters(self):
        # init inproj
        small_init_(self.proj_up.weight, dim=self.dim)
        if self.proj_up.bias is not None:
            nn.init.zeros_(self.proj_up.bias)
        # init outproj (original mLSTM uses num_blocks=1)
        wang_init_(self.proj_down.weight, dim=self.dim, num_blocks=1)
        if self.proj_down.bias is not None:
            nn.init.zeros_(self.proj_down.bias)

        nn.init.ones_(self.learnable_skip)

        def _init_qkv_proj(qkv_proj: LinearHeadwiseExpand):
            # use the embedding dim instead of the inner embedding dim
            small_init_(qkv_proj.weight, dim=self.dim)
            if qkv_proj.bias is not None:
                nn.init.zeros_(qkv_proj.bias)

        _init_qkv_proj(self.q_proj)
        _init_qkv_proj(self.k_proj)
        _init_qkv_proj(self.v_proj)

        self.mlstm_cell.reset_parameters()


class ViLBlock(nn.Module):
    def __init__(self, dim, direction, drop_path=0.0, norm_bias=False):
        super().__init__()
        self.dim = dim
        self.direction = direction
        self.drop_path = drop_path
        self.norm_bias = norm_bias

        self.drop_path = DropPath(drop_prob=drop_path)
        self.norm = LayerNorm(ndim=dim, weight=True, bias=norm_bias)

        self.layer = ViLLayer(dim=dim, direction=direction)

        self.reset_parameters()

    def _forward_path(self, x):
        x = self.norm(x)
        x = self.layer(x)
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.drop_path(x, self._forward_path)
        # print('In xlstm now')
        return x

    def reset_parameters(self):
        self.layer.reset_parameters()
        self.norm.reset_parameters()


class VisionLSTM(nn.Module):
    def __init__(
            self,
            dim=192,
            input_shape=(3, 224, 224),
            patch_size=16,
            depth=24,
            output_shape=(1000,),
            mode="classifier",
            pooling="bilateral_avg",
            drop_path_rate=0.0,
            stride=None,
            alternation="bidirectional",
            drop_path_decay=False,
            legacy_norm=False,
    ):
        super().__init__()
        self.input_shape = input_shape
        self.output_shape = output_shape
        ndim = len(self.input_shape) - 1
        self.patch_size = to_ntuple(patch_size, n=ndim)
        self.dim = dim
        self.depth = depth
        self.stride = stride
        self.mode = mode
        self.pooling = pooling
        self.alternation = alternation
        self.drop_path_rate = drop_path_rate
        self.drop_path_decay = drop_path_decay

        # initialize patch_embed
        self.patch_embed = VitPatchEmbed(
            dim=dim,
            stride=stride,
            num_channels=self.input_shape[0],
            resolution=self.input_shape[1:],
            patch_size=self.patch_size,
        )

        # pos embed
        self.pos_embed = VitPosEmbed2d(seqlens=self.patch_embed.seqlens, dim=dim)

        # calculate stochastic depth per block
        if drop_path_decay and drop_path_rate > 0.:
            dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]
        else:
            dpr = [drop_path_rate] * depth

        # directions
        directions = []
        if alternation == "bidirectional":
            for i in range(depth):
                if i % 2 == 0:
                    directions.append(SequenceTraversal.ROWWISE_FROM_TOP_LEFT)
                else:
                    directions.append(SequenceTraversal.ROWWISE_FROM_BOT_RIGHT)
        else:
            raise NotImplementedError(f"invalid alternation '{alternation}'")

        # blocks
        self.blocks = nn.ModuleList(
            [
                ViLBlock(
                    dim=dim,
                    drop_path=dpr[i],
                    direction=directions[i],
                )
                for i in range(depth)
            ]
        )
        # LEGACY: only norm after pooling is needed, norm after blocks is not needed but was used for training
        if legacy_norm:
            self.legacy_norm = LayerNorm(dim, bias=False)
        else:
            self.legacy_norm = nn.Identity()
        self.norm = nn.LayerNorm(dim, eps=1e-6)

        # head
        if mode is None:
            # no head -> use as feature extractor
            assert self.output_shape is None
            assert self.pooling is None
            self.head = None
            self.output_shape = (self.patch_embed.num_patches, dim)
        elif mode == "classifier":
            # linear classification head
            assert self.output_shape is not None and len(self.output_shape) == 1, \
                f"define number of classes via output_shape=(num_classes,) (e.g. output_shape=(1000,) for ImageNet-1K"
            self.head = nn.Linear(dim, self.output_shape[0])
            # following MAE https://github.com/facebookresearch/mae/blob/main/main_finetune.py#L257
            nn.init.trunc_normal_(self.head.weight, std=2e-5)
            nn.init.zeros_(self.head.bias)
        else:
            raise NotImplementedError

    def load_state_dict(self, state_dict, strict=True):
        # interpolate pos_embed for different resolution (e.g. for fine-tuning on higher-resolution)
        old_pos_embed = state_dict["pos_embed.embed"]
        if old_pos_embed.shape != self.pos_embed.embed.shape:
            state_dict["pos_embed.embed"] = interpolate_sincos(embed=old_pos_embed, seqlens=self.pos_embed.seqlens)
        return super().load_state_dict(state_dict=state_dict, strict=strict)

    @torch.jit.ignore
    def no_weight_decay(self):
        return {"pos_embed.embed"}

    def forward(self, x):
        # embed patches
        x = self.patch_embed(x)
        # add pos_embed
        x = self.pos_embed(x)

        # flatten to 1d
        x = einops.rearrange(x, "b ... d -> b (...) d")

        # apply blocks
        for block in self.blocks:
            x = block(x)
        x = self.legacy_norm(x)

        # pool
        if self.pooling is None:
            x = self.norm(x)
        elif self.pooling == "bilateral_avg":
            # norm after pooling
            x = (x[:, 0] + x[:, -1]) / 2
            x = self.norm(x)
        else:
            raise NotImplementedError(f"pooling '{self.pooling}' is not implemented")

        # head
        if self.head is not None:
            x = self.head(x)

        return x


class VisionLSTM3D(nn.Module):
    def __init__(
            self,
            dim=192,
            input_shape=(3, 128, 128, 128),
            patch_size=16,
            depth=24,
            output_shape=(1000,),
            mode="classifier",
            pooling="bilateral_avg",
            drop_path_rate=0.0,
            stride=None,
            alternation="bidirectional",
            drop_path_decay=False,
            legacy_norm=False,
    ):
        super().__init__()
        self.input_shape = input_shape
        self.output_shape = output_shape
        ndim = len(self.input_shape) - 1
        self.patch_size = to_ntuple(patch_size, n=ndim)
        self.dim = dim
        self.depth = depth
        self.stride = stride
        self.mode = mode
        self.pooling = pooling
        self.alternation = alternation
        self.drop_path_rate = drop_path_rate
        self.drop_path_decay = drop_path_decay

        # initialize patch_embed
        self.patch_embed = VitPatchEmbed(
            dim=dim,
            stride=stride,
            num_channels=self.input_shape[0],
            resolution=self.input_shape[1:],
            patch_size=self.patch_size,
        )

        # pos embed
        self.pos_embed = VitPosEmbed2d(seqlens=self.patch_embed.seqlens, dim=dim)

        # calculate stochastic depth per block
        if drop_path_decay and drop_path_rate > 0.:
            dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]
        else:
            dpr = [drop_path_rate] * depth

        # directions
        directions = []
        if alternation == "bidirectional":
            for i in range(depth):
                if i % 2 == 0:
                    directions.append(SequenceTraversal.ROWWISE_FROM_TOP_LEFT)
                else:
                    directions.append(SequenceTraversal.ROWWISE_FROM_BOT_RIGHT)
        else:
            raise NotImplementedError(f"invalid alternation '{alternation}'")

        # blocks
        self.blocks = nn.ModuleList(
            [
                ViLBlock(
                    dim=dim,
                    drop_path=dpr[i],
                    direction=directions[i],
                )
                for i in range(depth)
            ]
        )
        # LEGACY: only norm after pooling is needed, norm after blocks is not needed but was used for training
        if legacy_norm:
            self.legacy_norm = LayerNorm(dim, bias=False)
        else:
            self.legacy_norm = nn.Identity()
        self.norm = nn.LayerNorm(dim, eps=1e-6)

        # head
        if mode is None:
            # no head -> use as feature extractor
            assert self.output_shape is None
            assert self.pooling is None
            self.head = None
            self.output_shape = (self.patch_embed.num_patches, dim)
        elif mode == "classifier":
            # linear classification head
            assert self.output_shape is not None and len(self.output_shape) == 1, \
                f"define number of classes via output_shape=(num_classes,) (e.g. output_shape=(1000,) for ImageNet-1K"
            self.head = nn.Linear(dim, self.output_shape[0])
            # following MAE https://github.com/facebookresearch/mae/blob/main/main_finetune.py#L257
            nn.init.trunc_normal_(self.head.weight, std=2e-5)
            nn.init.zeros_(self.head.bias)
        else:
            raise NotImplementedError

    def load_state_dict(self, state_dict, strict=True):
        # interpolate pos_embed for different resolution (e.g. for fine-tuning on higher-resolution)
        old_pos_embed = state_dict["pos_embed.embed"]
        if old_pos_embed.shape != self.pos_embed.embed.shape:
            state_dict["pos_embed.embed"] = interpolate_sincos(embed=old_pos_embed, seqlens=self.pos_embed.seqlens)
        return super().load_state_dict(state_dict=state_dict, strict=strict)

    @torch.jit.ignore
    def no_weight_decay(self):
        return {"pos_embed.embed"}

    def forward(self, x):
        # embed patches
        x = self.patch_embed(x)
        # add pos_embed
        x = self.pos_embed(x)

        # flatten to 1d
        x = einops.rearrange(x, "b ... d -> b (...) d")

        # apply blocks
        for block in self.blocks:
            x = block(x)
        x = self.legacy_norm(x)

        # pool
        if self.pooling is None:
            x = self.norm(x)
        elif self.pooling == "bilateral_avg":
            # norm after pooling
            x = (x[:, 0] + x[:, -1]) / 2
            x = self.norm(x)
        else:
            raise NotImplementedError(f"pooling '{self.pooling}' is not implemented")

        # head
        if self.head is not None:
            x = self.head(x)

        return x

class VIL3DPatchEncoder(nn.Module):
    def __init__(
            self,
            embed_dims=[48, 96, 192, 384],
            input_shape=(4, 128, 128, 128),
            patch_size=2,
            depths=[2,2,2,2],
            output_shape=(1000,),
            mode="classifier",
            pooling="bilateral_avg",
            drop_path_rate=0.0,
            stride=None,
            alternation="bidirectional",
            drop_path_decay=False,
            legacy_norm=False,
    ):
        super().__init__()
        self.input_shape = input_shape
        self.output_shape = output_shape
        ndim = len(self.input_shape) - 1
        self.patch_size = to_ntuple(patch_size, n=ndim)
        # self.dim = dim
        self.embed_dims = embed_dims
        self.depths = depths
        self.stride = stride
        self.mode = mode
        self.pooling = pooling
        self.alternation = alternation
        self.drop_path_rate = drop_path_rate
        self.drop_path_decay = drop_path_decay

        

        # initialize patch_embed
        self.patch_embed1 = VitPatchEmbed(
            dim=embed_dims[0],
            stride=8,
            num_channels=self.input_shape[0],
            resolution=self.input_shape[1:],
            patch_size=self.patch_size,
        )
        self.patch_embed2 = VitPatchEmbed(
            dim=embed_dims[1],
            stride=stride,
            num_channels=self.embed_dims[0],
            resolution=(self.input_shape[1]//2,)*3,
            patch_size=self.patch_size,
        )
        self.patch_embed3 = VitPatchEmbed(
            dim=embed_dims[2],
            stride=stride,
            num_channels=self.embed_dims[1],
            resolution=(self.input_shape[1]//4,)*3,
            patch_size=self.patch_size,
        )
        self.patch_embed4 = VitPatchEmbed(
            dim=embed_dims[3],
            stride=stride,
            num_channels=self.embed_dims[2],
            resolution=(self.input_shape[1]//8,)*3,
            patch_size=self.patch_size,
        )

        # TODO pos embed
        # self.pos_embed = VitPosEmbed2d(seqlens=self.patch_embed.seqlens, dim=dim)

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]  # stochastic depth decay rule
        depth_all = 0
        for depth_single in self.depths:
            depth_all += depth_single
        
        directions = []
        if alternation == "bidirectional":
            for i in range(len(self.depths)):
                if i % 2 == 0:
                    directions.append(SequenceTraversal.ROWWISE_FROM_TOP_LEFT)
                else:
                    directions.append(SequenceTraversal.ROWWISE_FROM_BOT_RIGHT)
        else:
            raise NotImplementedError(f"invalid alternation '{alternation}'")
        
        cur = 0
        self.block1 = nn.ModuleList([
            ViLBlock(
                    dim=embed_dims[0],
                    drop_path=dpr[cur+i],
                    direction=directions[0],
                )
            for i in range(depths[0])])
        self.norm1 = LayerNorm(embed_dims[0])
        
        cur += depths[1]
        self.block2 = nn.ModuleList([
            ViLBlock(
                    dim=embed_dims[1],
                    drop_path=dpr[cur+i],
                    direction=directions[1],
                )
            for i in range(depths[1])])
        self.norm2 = LayerNorm(embed_dims[1])
        
        cur += depths[2]
        self.block3 = nn.ModuleList([
            ViLBlock(
                    dim=embed_dims[2],
                    drop_path=dpr[cur+i],
                    direction=directions[2],
                )
            for i in range(depths[2])])
        self.norm3 = LayerNorm(embed_dims[2])
        
        cur += depths[3]
        self.block4 = nn.ModuleList([
            ViLBlock(
                    dim=embed_dims[3],
                    drop_path=dpr[cur+i],
                    direction=directions[3],
                )
            for i in range(depths[3])])
        self.norm4 = LayerNorm(embed_dims[3])
        

    def load_state_dict(self, state_dict, strict=True):
        # interpolate pos_embed for different resolution (e.g. for fine-tuning on higher-resolution)
        old_pos_embed = state_dict["pos_embed.embed"]
        if old_pos_embed.shape != self.pos_embed.embed.shape:
            state_dict["pos_embed.embed"] = interpolate_sincos(embed=old_pos_embed, seqlens=self.pos_embed.seqlens)
        return super().load_state_dict(state_dict=state_dict, strict=strict)

    @torch.jit.ignore
    def no_weight_decay(self):
        return {"pos_embed.embed"}

    def forward(self, x):
        B = x.shape[0]
        outs = []
        
        x, H, W, L = self.patch_embed1(x)
        print(x.shape,"----")
        x = einops.rearrange(x, "b ... d -> b (...) d")
        for i, blk in enumerate(self.block1):
            x = blk(x)
        x = self.norm1(x)
        x = x.reshape(B, H, W, L, -1).permute(0, 4, 1, 2, 3).contiguous()
        outs.append(x)
        
        x, H, W, L = self.patch_embed2(x)
        print(x.shape,"----")

        x = einops.rearrange(x, "b ... d -> b (...) d")
        for i, blk in enumerate(self.block2):
            x = blk(x)
        x = self.norm2(x)
        x = x.reshape(B, H, W, L, -1).permute(0, 4, 1, 2, 3).contiguous()
        outs.append(x)
        
        x, H, W, L = self.patch_embed3(x)
        print(x.shape,"----")

        x = einops.rearrange(x, "b ... d -> b (...) d")
        for i, blk in enumerate(self.block3):
            x = blk(x)
        x = self.norm3(x)
        x = x.reshape(B, H, W, L, -1).permute(0, 4, 1, 2, 3).contiguous()
        outs.append(x)
        
        x, H, W, L = self.patch_embed4(x)
        x = einops.rearrange(x, "b ... d -> b (...) d")
        for i, blk in enumerate(self.block4):
            x = blk(x)
        x = self.norm4(x)
        x = x.reshape(B, H, W, L, -1).permute(0, 4, 1, 2, 3).contiguous()
        outs.append(x)

        return outs


class VIL3DPatchEncoder3dconv(nn.Module):
    def __init__(
            self,
            embed_dims=[48, 96, 192, 384],
            input_shape=(4, 128, 128, 128),
            patch_size=2,
            depths=[2,2,2,2],
            output_shape=(1000,),
            mode="classifier",
            pooling="bilateral_avg",
            drop_path_rate=0.0,
            stride=None,
            alternation="bidirectional",
            drop_path_decay=False,
            legacy_norm=False,
    ):
        super().__init__()
        self.input_shape = input_shape
        self.output_shape = output_shape
        ndim = len(self.input_shape) - 1
        self.patch_size = to_ntuple(patch_size, n=ndim)
        # self.dim = dim
        self.embed_dims = embed_dims
        self.depths = depths
        self.stride = stride
        self.mode = mode
        self.pooling = pooling
        self.alternation = alternation
        self.drop_path_rate = drop_path_rate
        self.drop_path_decay = drop_path_decay

        self.proj_conv3d_1 = nn.Conv3d(self.input_shape[0], embed_dim[0], kernel_size=patch_size, stride=stride,
                              padding=patch_size // 2, bias=False)
        self.proj_norm_1 = nn.BatchNorm3d(embed_dim)

        # initialize patch_embed
        self.patch_embed1 = VitPatchEmbed(
            dim=embed_dims[0],
            stride=stride,
            num_channels=self.input_shape[0],
            resolution=self.input_shape[1:],
            patch_size=self.patch_size,
        )
        self.patch_embed2 = VitPatchEmbed(
            dim=embed_dims[1],
            stride=stride,
            num_channels=self.embed_dims[0],
            resolution=(self.input_shape[1]//2,)*3,
            patch_size=self.patch_size,
        )
        self.patch_embed3 = VitPatchEmbed(
            dim=embed_dims[2],
            stride=stride,
            num_channels=self.embed_dims[1],
            resolution=(self.input_shape[1]//4,)*3,
            patch_size=self.patch_size,
        )
        self.patch_embed4 = VitPatchEmbed(
            dim=embed_dims[3],
            stride=stride,
            num_channels=self.embed_dims[2],
            resolution=(self.input_shape[1]//8,)*3,
            patch_size=self.patch_size,
        )

        # TODO pos embed
        # self.pos_embed = VitPosEmbed2d(seqlens=self.patch_embed.seqlens, dim=dim)

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]  # stochastic depth decay rule
        depth_all = 0
        for depth_single in self.depths:
            depth_all += depth_single
        
        directions = []
        if alternation == "bidirectional":
            for i in range(len(self.depths)):
                if i % 2 == 0:
                    directions.append(SequenceTraversal.ROWWISE_FROM_TOP_LEFT)
                else:
                    directions.append(SequenceTraversal.ROWWISE_FROM_BOT_RIGHT)
        else:
            raise NotImplementedError(f"invalid alternation '{alternation}'")
        
        cur = 0
        self.block1 = nn.ModuleList([
            ViLBlock(
                    dim=embed_dims[0],
                    drop_path=dpr[cur+i],
                    direction=directions[0],
                )
            for i in range(depths[0])])
        self.norm1 = LayerNorm(embed_dims[0])
        
        cur += depths[1]
        self.block2 = nn.ModuleList([
            ViLBlock(
                    dim=embed_dims[1],
                    drop_path=dpr[cur+i],
                    direction=directions[1],
                )
            for i in range(depths[1])])
        self.norm2 = LayerNorm(embed_dims[1])
        
        cur += depths[2]
        self.block3 = nn.ModuleList([
            ViLBlock(
                    dim=embed_dims[2],
                    drop_path=dpr[cur+i],
                    direction=directions[2],
                )
            for i in range(depths[2])])
        self.norm3 = LayerNorm(embed_dims[2])
        
        cur += depths[3]
        self.block4 = nn.ModuleList([
            ViLBlock(
                    dim=embed_dims[3],
                    drop_path=dpr[cur+i],
                    direction=directions[3],
                )
            for i in range(depths[3])])
        self.norm4 = LayerNorm(embed_dims[3])
        

    def load_state_dict(self, state_dict, strict=True):
        # interpolate pos_embed for different resolution (e.g. for fine-tuning on higher-resolution)
        old_pos_embed = state_dict["pos_embed.embed"]
        if old_pos_embed.shape != self.pos_embed.embed.shape:
            state_dict["pos_embed.embed"] = interpolate_sincos(embed=old_pos_embed, seqlens=self.pos_embed.seqlens)
        return super().load_state_dict(state_dict=state_dict, strict=strict)

    @torch.jit.ignore
    def no_weight_decay(self):
        return {"pos_embed.embed"}

    def forward(self, x):
        B = x.shape[0]
        outs = []
        
        x, H, W, L = self.patch_embed1(x)
        # print(x.shape,"----")
        x = einops.rearrange(x, "b ... d -> b (...) d")
        for i, blk in enumerate(self.block1):
            x = blk(x)
        x = self.norm1(x)
        x = x.reshape(B, H, W, L, -1).permute(0, 4, 1, 2, 3).contiguous()
        outs.append(x)
        
        x, H, W, L = self.patch_embed2(x)
        # print(x.shape,"----")

        x = einops.rearrange(x, "b ... d -> b (...) d")
        for i, blk in enumerate(self.block2):
            x = blk(x)
        x = self.norm2(x)
        x = x.reshape(B, H, W, L, -1).permute(0, 4, 1, 2, 3).contiguous()
        outs.append(x)
        
        x, H, W, L = self.patch_embed3(x)
        # print(x.shape,"----")

        x = einops.rearrange(x, "b ... d -> b (...) d")
        for i, blk in enumerate(self.block3):
            x = blk(x)
        x = self.norm3(x)
        x = x.reshape(B, H, W, L, -1).permute(0, 4, 1, 2, 3).contiguous()
        outs.append(x)
        
        x, H, W, L = self.patch_embed4(x)
        x = einops.rearrange(x, "b ... d -> b (...) d")
        for i, blk in enumerate(self.block4):
            x = blk(x)
        x = self.norm4(x)
        x = x.reshape(B, H, W, L, -1).permute(0, 4, 1, 2, 3).contiguous()
        outs.append(x)

        return outs

from typing import Sequence, Union
class VisionLSTM3D_FeatureExtractor(nn.Module):
    """
    ViT 风格输入的 VisionLSTM3D
    使用 ViLBlock 作为 backbone，输出特征序列（不含 cls_token/head）。
    """

    def __init__(
        self,
        in_channels: int = 3,
        img_size: Union[Sequence[int], int] = (128, 128, 128),
        patch_size: Union[Sequence[int], int] = 16,
        hidden_size: int = 192,
        num_layers: int = 24,
        pos_embed: str = "sincos",   # 可选 "sincos" / "conv"
        dropout_rate: float = 0.0,
        spatial_dims: int = 3,
        drop_path_rate: float = 0.0,
        drop_path_decay: bool = False,
        alternation: str = "bidirectional",
    ) -> None:
        super().__init__()

        self.hidden_size = hidden_size

        # Patch Embedding (用你原来的 VitPatchEmbed)
        # self.patch_embed = VitPatchEmbed(
        #     dim=hidden_size,
        #     stride=None,
        #     num_channels=in_channels,
        #     resolution=img_size,
        #     patch_size=patch_size if isinstance(patch_size, tuple) else (patch_size,) * spatial_dims,
        # )
        self.patch_embed =PatchEmbeddingBlock(
            in_channels=in_channels,
            img_size=img_size,
            patch_size=patch_size,
            hidden_size=hidden_size,
            num_heads=12,
            pos_embed=pos_embed,
            dropout_rate=dropout_rate,
            spatial_dims=spatial_dims,
        )



        # stochastic depth rate per block
        if drop_path_decay and drop_path_rate > 0.:
            dpr = [x.item() for x in torch.linspace(0, drop_path_rate, num_layers)]
        else:
            dpr = [drop_path_rate] * num_layers

        # alternation (方向选择)
        directions = []
        if alternation == "bidirectional":
            for i in range(num_layers):
                if i % 2 == 0:
                    directions.append(SequenceTraversal.ROWWISE_FROM_TOP_LEFT)
                else:
                    directions.append(SequenceTraversal.ROWWISE_FROM_BOT_RIGHT)
        else:
            raise NotImplementedError(f"invalid alternation '{alternation}'")

        # backbone blocks (ViLBlock 替代 TransformerBlock)
        self.blocks = nn.ModuleList(
            [
                ViLBlock(
                    dim=hidden_size,
                    drop_path=dpr[i],
                    direction=directions[i],
                )
                for i in range(num_layers)
            ]
        )

        # Final norm
        self.norm = nn.LayerNorm(hidden_size)

    def forward(self, x):
        # Step 1: Patch Embedding
        x = self.patch_embed(x)  # (B, D1, D2, D3, C)



        # Step 4: backbone blocks (ViLBlock)
        hidden_states_out = []
        for blk in self.blocks:
            x = blk(x)
            hidden_states_out.append(x)  # 记录每一层的输出

        # Step 5: Final norm
        x = self.norm(x)

        # return 最终输出 & 每一层特征
        return x, hidden_states_out


class PerceptronPosEmbed(nn.Module):
    """
    Perceptron-based positional embedding
    输入 shape = (B, N, D)，输出 shape 相同
    N 为 patch 数量
    """
    def __init__(self, num_patches: int, dim: int, hidden_dim: int = None):
        super().__init__()
        hidden_dim = hidden_dim or dim * 2
        self.mlp = nn.Sequential(
            nn.Linear(3, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, dim)
        )

        # 生成网格位置 (x, y, z)，范围 [0,1]
        # 注意：这里假设 patch_embed 给出了 (Dx, Dy, Dz) 形状
        self.register_buffer("coords", None, persistent=False)
        self.num_patches = num_patches
        self.dim = dim

    def build_coords(self, seqlens):
        """
        seqlens: tuple of spatial patch numbers, e.g. (Dx, Dy, Dz)
        """
        ranges = [torch.linspace(0, 1, steps=s) for s in seqlens]
        mesh = torch.meshgrid(*ranges, indexing="ij")
        coords = torch.stack(mesh, dim=-1).reshape(-1, len(seqlens))  # (N, ndim)
        return coords

    def forward(self, x, seqlens):
        if self.coords is None:
            coords = self.build_coords(seqlens).to(x.device)  # (N, 3)
            self.coords = coords
        pos = self.mlp(self.coords)  # (N, D)
        return x + pos.unsqueeze(0)  # broadcast to batch


class VisionLSTM3D_branch(nn.Module):
    """
    ViT 风格输入的 VisionLSTM3D
    使用 ViLBlock 作为 backbone，输出特征序列（不含 cls_token/head）。
    """

    def __init__(
        self,
        in_channels: int = 3,
        img_size: Union[Sequence[int], int] = (128, 128, 128),
        patch_size: Union[Sequence[int], int] = 16,
        hidden_size: int = 192,
        num_layers: int = 24,
        pos_embed: str = "sincos",   # 可选 "sincos" / "conv"
        dropout_rate: float = 0.0,
        spatial_dims: int = 3,
        drop_path_rate: float = 0.0,
        drop_path_decay: bool = False,
        alternation: str = "bidirectional",
    ) -> None:
        super().__init__()

        self.hidden_size = hidden_size

        # stochastic depth rate per block
        if drop_path_decay and drop_path_rate > 0.:
            dpr = [x.item() for x in torch.linspace(0, drop_path_rate, num_layers)]
        else:
            dpr = [drop_path_rate] * num_layers

        # alternation (方向选择)
        directions = []
        if alternation == "bidirectional":
            for i in range(num_layers):
                if i % 2 == 0:
                    directions.append(SequenceTraversal.ROWWISE_FROM_TOP_LEFT)
                else:
                    directions.append(SequenceTraversal.ROWWISE_FROM_BOT_RIGHT)
        else:
            raise NotImplementedError(f"invalid alternation '{alternation}'")

        # backbone blocks (ViLBlock 替代 TransformerBlock)
        self.blocks = nn.ModuleList(
            [
                ViLBlock(
                    dim=hidden_size,
                    drop_path=dpr[i],
                    direction=directions[i],
                )
                for i in range(num_layers)
            ]
        )

        # Final norm
        self.norm = nn.LayerNorm(hidden_size)

    def forward(self, x):
        # Step 4: backbone blocks (ViLBlock)
        hidden_states_out = []
        for blk in self.blocks:
            x = blk(x)
            hidden_states_out.append(x)  # 记录每一层的输出

        # Step 5: Final norm
        x = self.norm(x)

        # return 最终输出 & 每一层特征
        return x, hidden_states_out



class xLSTMBlock_v2(nn.Module):
    def __init__(
        self,
        depth:int =2,
        dim:int =48,
        alternation: str = "bidirectional"
    ):
        super().__init__()

        # alternation (方向选择)
        directions = []
        if alternation == "bidirectional":
            for i in range(depth):
                if i % 2 == 0:
                    directions.append(SequenceTraversal.ROWWISE_FROM_TOP_LEFT)
                else:
                    directions.append(SequenceTraversal.ROWWISE_FROM_BOT_RIGHT)
        else:
            raise NotImplementedError(f"invalid alternation '{alternation}'")

        # 各层的 ViLBlock 堆叠
        self.blocks =nn.ModuleList()


        for j in range(depth):
            self.blocks.append(ViLBlock(dim=dim,direction=directions[j%2]))

        # 输出变换
        self.proj_out = lambda x, normalize: self._proj_out(x, normalize)

    def _proj_out(self, x, normalize=True,d=1,h=1,w=1):
        """
        把 [B, N, C] → [B, C, D, H, W]
        注意：这里假设 x 是 patch token flatten 后的特征
        """
        B, N, C = x.shape
        D =d
        H =h
        W =w
        assert d*h*w == N, "invalid number of patches"
        x = x.transpose(1, 2).contiguous().view(B, C, D, H, W)
        if normalize:
            x = F.layer_norm(x, x.shape[1:])
        return x

    def forward(self, x, normalize=True):
        """
        x: [B, C, D, H, W]
        return: x
        """
        B, C, D, H, W = x.shape
 # ---- 将 B,C,D,H,W 展开成 token [B,N,C] ----
        N = D * H * W
        x = x.flatten(2).transpose(1, 2).contiguous()  # [B, N, C]
        for i, layer in enumerate(self.blocks):
          x = layer(x)  # [B, N, C]
            # ---- 投影回空间形状 [B,C,D,H,W] ----

        x = self._proj_out(x, normalize, D, H, W) #B C D H W

        return x

class xLSTMEncoder(nn.Module):
    def __init__(
        self,

        patch_size: int = 2,
        depths: Sequence[int] = (2, 2, 2, 2),
        feature_size: int = 48,
        drop_rate: float = 0.0,
        dropout_path_rate: float = 0.0,
        norm_layer: type = nn.LayerNorm,
        spatial_dims: int = 3,
        use_v2: bool = False,
        alternation: str = "bidirectional",
    ):
        super().__init__()

        self.use_v2 = use_v2
        self.pos_drop = nn.Dropout(drop_rate)

        # stochastic depth
        dpr = [x.item() for x in torch.linspace(0, dropout_path_rate, sum(depths))]

        # 通道配置（与 Swin 对齐）
        dims = [feature_size * (2 ** i) for i in range(len(depths))]

        # alternation (方向选择)
        directions = []
        if alternation == "bidirectional":
            for i in range(depths[0]):
                if i % 2 == 0:
                    directions.append(SequenceTraversal.ROWWISE_FROM_TOP_LEFT)
                else:
                    directions.append(SequenceTraversal.ROWWISE_FROM_BOT_RIGHT)
        else:
            raise NotImplementedError(f"invalid alternation '{alternation}'")

        # 各层的 ViLBlock 堆叠
        self.layers = nn.ModuleList()
        self.downsamples = nn.ModuleList()
        cur = 0
        for i, depth in enumerate(depths):
            blocks = []
            for j in range(depth):
                blocks.append(ViLBlock(dim=dims[i], drop_path=dpr[cur + j],direction=directions[i%2]))
            cur += depth
            self.layers.append(nn.Sequential(*blocks))

            # 添加下采样层（最后一层不下采样）
            if i < len(depths) :
                self.downsamples.append(PatchMerging( dims[i], norm_layer))
            else:
                self.downsamples.append(None)

        # 输出变换
        self.proj_out = lambda x, normalize: self._proj_out(x, normalize)

    def _proj_out(self, x, normalize=True,d=1,h=1,w=1):
        """
        把 [B, N, C] → [B, C, D, H, W]
        注意：这里假设 x 是 patch token flatten 后的特征
        """
        B, N, C = x.shape
        # D = H = W = int(round(N ** (1 / 3)))  # 假设立方体结构
        D =d
        H =h
        W =w
        assert d*h*w == N, "invalid number of patches"
        x = x.transpose(1, 2).contiguous().view(B, C, D, H, W)
        if normalize:
            x = F.layer_norm(x, x.shape[1:])
        return x

    def forward(self, x, normalize=True):
        """
        x: [B, C, D, H, W]
        return: list of tensors [x0_out, x1_out, ..., x4_out] 每个 [B, C, D_i, H_i, W_i]
        """
        x = self.pos_drop(x)

        outs = []
        B, C, D, H, W = x.shape

        # x0_out 直接记录输入
        outs.append(x)

        for i, layer in enumerate(self.layers):
            # ---- 将 B,C,D,H,W 展开成 token [B,N,C] ----
            N = D * H * W
            x = x.flatten(2).transpose(1, 2).contiguous()  # [B, N, C]
            # ---- ViLBlock 层堆叠 ----
            if i !=0 and i !=1: # 前两层不使用mLSTM 使用其他的
             x = layer(x)  # [B, N, C]
            # ---- 投影回空间形状 [B,C,D,H,W] ----
            x_out = self._proj_out(x, normalize, D, H, W)
            # ---- 下采样 ----
            if self.downsamples[i] is not None:
                # PatchMerging 或其他下采样，需要输入 [B,N,C] 或 [B,D,H,W,C]
                # 假设这里 PatchMerging 接受 [B,D,H,W,C]
                x_ds = x_out.permute(0, 2, 3, 4, 1).contiguous()  # B D H W C
                x = self.downsamples[i](x_ds)  # 下采样输出 [B, N_ds, C_ds]

                x =x.permute(0, 4, 1, 2, 3).contiguous() #B D H W C -> [B, C, D, H, W]

                # 更新空间尺寸
                D, H, W = D // 2, H // 2, W // 2
            outs.append(x)

        return outs
class ViLBlockResidual(nn.Module):
    def __init__(self, dim, direction, mlp_ratio=4.0, norm_layer=nn.LayerNorm):
        super().__init__()
        self.vil_block = ViLBlock(dim=dim, direction=direction)
        self.norm1 = norm_layer(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, int(dim * mlp_ratio)),
            nn.GELU(),
            nn.Linear(int(dim * mlp_ratio), dim)
        )
        self.norm2 = norm_layer(dim)



    def forward(self, x):
        # ViLBlock + 残差
        residual = x
        x = self.vil_block(x)
        x = x + residual

        # LayerNorm
        x = self.norm1(x)

        # MLP + 残差
        residual2 = x

        x = self.mlp(x)
        x = x + residual2

        # 最终归一化
        x = self.norm2(x)
        return x


class xLSTMBlock_v3(nn.Module):
    def __init__(
        self,
        depth:int =2,
        dim:int =48,
        alternation: str = "bidirectional"
    ):
        super().__init__()

        # alternation (方向选择)
        directions = []
        if alternation == "bidirectional":
            for i in range(depth):
                if i % 2 == 0:
                    directions.append(SequenceTraversal.ROWWISE_FROM_TOP_LEFT)
                else:
                    directions.append(SequenceTraversal.ROWWISE_FROM_BOT_RIGHT)
        else:
            raise NotImplementedError(f"invalid alternation '{alternation}'")

        # 各层的 ViLBlock 堆叠
        self.blocks =nn.ModuleList()


        for j in range(depth):
            self.blocks.append(ViLBlockResidual(dim=dim,direction=directions[j%2]))

        # 输出变换
        self.proj_out = lambda x, normalize: self._proj_out(x, normalize)

    def _proj_out(self, x, normalize=True,d=1,h=1,w=1):
        """
        把 [B, N, C] → [B, C, D, H, W]
        注意：这里假设 x 是 patch token flatten 后的特征
        """
        B, N, C = x.shape
        D =d
        H =h
        W =w
        assert d*h*w == N, "invalid number of patches"
        x = x.transpose(1, 2).contiguous().view(B, C, D, H, W)
        if normalize:
            x = F.layer_norm(x, x.shape[1:])
        return x

    def forward(self, x, normalize=True):
        """
        x: [B, C, D, H, W]
        return: x
        """
        B, C, D, H, W = x.shape
 # ---- 将 B,C,D,H,W 展开成 token [B,N,C] ----
        N = D * H * W
        x = x.flatten(2).transpose(1, 2).contiguous()  # [B, N, C]
        for i, layer in enumerate(self.blocks):
          x = layer(x)  # [B, N, C]
            # ---- 投影回空间形状 [B,C,D,H,W] ----

        x = self._proj_out(x, normalize, D, H, W) #B C D H W

        return x



class ViLBlockResidualv2(nn.Module):
    def __init__(self, dim, direction, mlp_ratio=4.0, norm_layer=nn.LayerNorm,channel_token = False):
        super().__init__()
        self.vil_block = ViLBlock(dim=dim, direction=direction)
        self.norm1 = norm_layer(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, int(dim * mlp_ratio)),
            nn.GELU(),
            nn.Linear(int(dim * mlp_ratio), dim)
        )
        self.norm2 = norm_layer(dim)
        self.channel_token = channel_token



    def forward(self, x):
        # ViLBlock + 残差
        residual = x
        x = self.vil_block(x)
        x = x + residual

        # LayerNorm
        x = self.norm1(x)

        # MLP + 残差
        residual2 = x

        x = self.mlp(x)
        x = x + residual2

        # 最终归一化
        x = self.norm2(x)
        return x

class xLSTMBlock_v4(nn.Module):
    def __init__(
        self,
        depth:int =2,
        dim:int =48,
        alternation: str = "bidirectional"
    ):
        super().__init__()

        # alternation (方向选择)
        directions = []
        if alternation == "bidirectional":
            for i in range(depth):
                if i % 2 == 0:
                    directions.append(SequenceTraversal.ROWWISE_FROM_TOP_LEFT)
                else:
                    directions.append(SequenceTraversal.ROWWISE_FROM_BOT_RIGHT)
        else:
            raise NotImplementedError(f"invalid alternation '{alternation}'")

        # 各层的 ViLBlock 堆叠
        self.blocks =nn.ModuleList()



        for j in range(depth):
            self.blocks.append(ViLBlockResidualv2(dim=dim,direction=directions[j%2]))

        # 输出变换
        self.proj_out = lambda x, normalize: self._proj_out(x, normalize)

    def _proj_out(self, x, normalize=True,d=1,h=1,w=1):
        """
        把 [B, N, C] → [B, C, D, H, W]
        注意：这里假设 x 是 patch token flatten 后的特征
        """
        B, N, C = x.shape
        D =d
        H =h
        W =w
        assert d*h*w == N, "invalid number of patches"
        x = x.transpose(1, 2).contiguous().view(B, C, D, H, W)
        if normalize:
            x = F.layer_norm(x, x.shape[1:])
        return x

    def forward(self, x, normalize=True):
        """
        x: [B, C, D, H, W]
        return: x
        """
        B, C, D, H, W = x.shape
 # ---- 将 B,C,D,H,W 展开成 token [B,N,C] ----
        N = D * H * W
        x = x.flatten(2).transpose(1, 2).contiguous()  # [B, N, C]
        for i, layer in enumerate(self.blocks):
          x = layer(x)  # [B, N, C]
            # ---- 投影回空间形状 [B,C,D,H,W] ----

        x = self._proj_out(x, normalize, D, H, W) #B C D H W

        return x
