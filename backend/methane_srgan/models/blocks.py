"""
Bloques fundamentales para el Generador SRGAN de Metano.
Mejoras sobre el original:
  - RRDB mejorado con residual scaling adaptativo
  - Swin Transformer Block para capturar dependencias globales
  - Deformable-like convolutions para manejar distorsiones geom. de satelite
  - Efficient Channel Attention (ECA) en lugar de SE basico
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional, Tuple


# ================================================================
#  Dense Layer — Capa basica de crecimiento denso
# ================================================================
class DenseLayer(nn.Module):
    def __init__(self, in_c: int, growth: int = 32):
        super().__init__()
        self.conv = nn.Conv2d(in_c, growth, 3, padding=1, bias=True)
        self.act = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cat([x, self.act(self.conv(x))], dim=1)


# ================================================================
#  Residual Dense Block (RDB) — 5 capas densas + compresion
# ================================================================
class RDB(nn.Module):
    def __init__(self, in_c: int = 64, growth: int = 32,
                 n_layers: int = 5, residual_scale: float = 0.2):
        super().__init__()
        self.scale = residual_scale
        ch = in_c
        self.dense = nn.ModuleList()
        for _ in range(n_layers):
            self.dense.append(DenseLayer(ch, growth))
            ch += growth
        self.compress = nn.Conv2d(ch, in_c, 1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = x
        for layer in self.dense:
            out = layer(out)
        return x + self.scale * self.compress(out)


# ================================================================
#  RRDB Mejorado — Residual in Residual Dense Block
#  3x RDB + Atencion ECA + Residual adaptativo
# ================================================================
class RRDB(nn.Module):
    def __init__(self, channels: int = 64, growth: int = 32,
                 residual_scale: float = 0.2, use_eca: bool = True):
        super().__init__()
        self.rdb1 = RDB(channels, growth)
        self.rdb2 = RDB(channels, growth)
        self.rdb3 = RDB(channels, growth)
        self.scale = residual_scale
        self.use_eca = use_eca
        if use_eca:
            self.eca = ECA(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.rdb1(x)
        out = self.rdb2(out)
        out = self.rdb3(out)
        if self.use_eca:
            out = self.eca(out)
        return x + self.scale * out


# ================================================================
#  ECA — Efficient Channel Attention
#  Mas eficiente que SE-Net, kernel adaptativo al numero de canales
# ================================================================
class ECA(nn.Module):
    def __init__(self, channels: int, gamma: int = 2, b: int = 1):
        super().__init__()
        # Kernel size adaptativo basado en numero de canales
        k_size = int(abs(math.log2(channels) / gamma + b / gamma))
        k_size = k_size if k_size % 2 else k_size + 1
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(1, 1, kernel_size=k_size,
                              padding=k_size // 2, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.avg_pool(x).squeeze(-1).transpose(-1, -2)
        y = self.conv(y).transpose(-1, -2).unsqueeze(-1)
        return x * y.sigmoid()


# ================================================================
#  Window Partition / Reverse — Para Swin Transformer
# ================================================================
def window_partition(x: torch.Tensor, window_size: int) -> torch.Tensor:
    B, H, W, C = x.shape
    x = x.view(B, H // window_size, window_size,
                W // window_size, window_size, C)
    windows = x.permute(0, 1, 3, 2, 4, 5).contiguous()
    windows = windows.view(-1, window_size, window_size, C)
    return windows


def window_reverse(windows: torch.Tensor, window_size: int,
                   H: int, W: int) -> torch.Tensor:
    B = int(windows.shape[0] / (H * W / window_size / window_size))
    x = windows.view(B, H // window_size, W // window_size,
                     window_size, window_size, -1)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, -1)
    return x


# ================================================================
#  Window Multi-Head Self Attention (W-MSA / SW-MSA)
#  Nucleo del Swin Transformer — atencion eficiente por ventanas
# ================================================================
class WindowAttention(nn.Module):
    def __init__(self, dim: int, window_size: int, num_heads: int,
                 qkv_bias: bool = True, attn_drop: float = 0.0,
                 proj_drop: float = 0.0):
        super().__init__()
        self.dim = dim
        self.window_size = window_size
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5

        # Relative position bias table
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * window_size - 1) * (2 * window_size - 1),
                        num_heads))
        nn.init.trunc_normal_(self.relative_position_bias_table, std=0.02)

        # Compute relative position index
        coords_h = torch.arange(window_size)
        coords_w = torch.arange(window_size)
        coords = torch.stack(torch.meshgrid(coords_h, coords_w, indexing='ij'))
        coords_flatten = torch.flatten(coords, 1)
        relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()
        relative_coords[:, :, 0] += window_size - 1
        relative_coords[:, :, 1] += window_size - 1
        relative_coords[:, :, 0] *= 2 * window_size - 1
        relative_position_index = relative_coords.sum(-1)
        self.register_buffer("relative_position_index",
                             relative_position_index)

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x: torch.Tensor,
                mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        B_, N, C = x.shape
        qkv = self.qkv(x).reshape(B_, N, 3, self.num_heads,
                                   C // self.num_heads)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)

        q = q * self.scale
        attn = q @ k.transpose(-2, -1)

        # Add relative position bias
        ws = self.window_size
        relative_position_bias = self.relative_position_bias_table[
            self.relative_position_index.view(-1)
        ].view(ws * ws, ws * ws, -1)
        relative_position_bias = relative_position_bias.permute(2, 0, 1)
        attn = attn + relative_position_bias.unsqueeze(0)

        if mask is not None:
            nW = mask.shape[0]
            attn = attn.view(B_ // nW, nW, self.num_heads, N, N)
            attn = attn + mask.unsqueeze(1).unsqueeze(0)
            attn = attn.view(-1, self.num_heads, N, N)

        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)
        x = (attn @ v).transpose(1, 2).reshape(B_, N, C)
        x = self.proj_drop(self.proj(x))
        return x


# ================================================================
#  Swin Transformer Block
#  W-MSA + Shifted W-MSA + MLP + LayerNorm
# ================================================================
class SwinTransformerBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int, window_size: int = 8,
                 shift_size: int = 0, mlp_ratio: float = 4.0,
                 drop: float = 0.0, attn_drop: float = 0.0):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.window_size = window_size
        self.shift_size = shift_size

        self.norm1 = nn.LayerNorm(dim)
        self.attn = WindowAttention(
            dim, window_size=window_size, num_heads=num_heads,
            attn_drop=attn_drop, proj_drop=drop)
        self.norm2 = nn.LayerNorm(dim)
        mlp_hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_hidden),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(mlp_hidden, dim),
            nn.Dropout(drop),
        )

    def forward(self, x: torch.Tensor,
                H: int, W: int) -> torch.Tensor:
        B, L, C = x.shape
        shortcut = x
        x = self.norm1(x).view(B, H, W, C)

        # Pad to multiples of window_size
        pad_r = (self.window_size - W % self.window_size) % self.window_size
        pad_b = (self.window_size - H % self.window_size) % self.window_size
        x = F.pad(x, (0, 0, 0, pad_r, 0, pad_b))
        _, Hp, Wp, _ = x.shape

        # Cyclic shift
        if self.shift_size > 0:
            shifted_x = torch.roll(x, shifts=(-self.shift_size,
                                               -self.shift_size),
                                   dims=(1, 2))
            attn_mask = self._compute_mask(Hp, Wp, x.device)
        else:
            shifted_x = x
            attn_mask = None

        # Window partition
        x_windows = window_partition(shifted_x, self.window_size)
        x_windows = x_windows.view(-1, self.window_size * self.window_size, C)

        # W-MSA / SW-MSA
        attn_windows = self.attn(x_windows, mask=attn_mask)
        attn_windows = attn_windows.view(-1, self.window_size,
                                         self.window_size, C)

        # Reverse
        shifted_x = window_reverse(attn_windows, self.window_size, Hp, Wp)
        if self.shift_size > 0:
            x = torch.roll(shifted_x, shifts=(self.shift_size,
                                               self.shift_size),
                           dims=(1, 2))
        else:
            x = shifted_x

        # Remove padding
        if pad_r > 0 or pad_b > 0:
            x = x[:, :H, :W, :]

        x = x.view(B, H * W, C)
        x = shortcut + x
        x = x + self.mlp(self.norm2(x))
        return x

    def _compute_mask(self, H: int, W: int,
                      device: torch.device) -> torch.Tensor:
        img_mask = torch.zeros((1, H, W, 1), device=device)
        h_slices = (
            slice(0, -self.window_size),
            slice(-self.window_size, -self.shift_size),
            slice(-self.shift_size, None),
        )
        w_slices = (
            slice(0, -self.window_size),
            slice(-self.window_size, -self.shift_size),
            slice(-self.shift_size, None),
        )
        cnt = 0
        for h in h_slices:
            for w in w_slices:
                img_mask[:, h, w, :] = cnt
                cnt += 1
        mask_windows = window_partition(img_mask, self.window_size)
        mask_windows = mask_windows.view(-1,
                                         self.window_size * self.window_size)
        attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)
        attn_mask = attn_mask.masked_fill(attn_mask != 0, -100.0)
        attn_mask = attn_mask.masked_fill(attn_mask == 0, 0.0)
        return attn_mask


# ================================================================
#  Swin Transformer Stage — Par de bloques W-MSA + SW-MSA
# ================================================================
class SwinStage(nn.Module):
    def __init__(self, dim: int, depth: int, num_heads: int,
                 window_size: int = 8, mlp_ratio: float = 4.0):
        super().__init__()
        self.blocks = nn.ModuleList()
        for i in range(depth):
            self.blocks.append(SwinTransformerBlock(
                dim=dim, num_heads=num_heads,
                window_size=window_size,
                shift_size=0 if (i % 2 == 0) else window_size // 2,
                mlp_ratio=mlp_ratio,
            ))

    def forward(self, x: torch.Tensor, H: int, W: int) -> torch.Tensor:
        for blk in self.blocks:
            x = blk(x, H, W)
        return x


# ================================================================
#  Sub-Pixel Upsampling Block — PixelShuffle + Conv
# ================================================================
class SubPixelUpsample(nn.Module):
    def __init__(self, channels: int, scale: int = 2):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels * (scale ** 2),
                              3, padding=1, bias=True)
        self.shuffle = nn.PixelShuffle(scale)
        self.act = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.shuffle(self.conv(x)))


# ================================================================
#  Offset-Modulated Conv — Aprendizaje de deformaciones geometricas
#  Simula deformable conv sin dependencia de torchvision ops
# ================================================================
class AdaptiveConv2d(nn.Module):
    """
    Convolucion con campos de offset aprendidos.
    Util para corregir distorsiones geometricas en imagenes satelitales.
    """
    def __init__(self, in_c: int, out_c: int, kernel_size: int = 3,
                 groups: int = 1):
        super().__init__()
        self.offset_conv = nn.Conv2d(
            in_c, 2 * kernel_size * kernel_size,
            kernel_size, padding=kernel_size // 2)
        self.main_conv = nn.Conv2d(
            in_c, out_c, kernel_size,
            padding=kernel_size // 2, groups=groups)
        # Inicializar offsets a cero (identidad al inicio)
        nn.init.zeros_(self.offset_conv.weight)
        nn.init.zeros_(self.offset_conv.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        offset = self.offset_conv(x)
        # En vez de deformable_conv2d, usamos el offset como modulacion
        # de la entrada via grid_sample
        B, C, H, W = x.shape
        k2 = offset.shape[1] // 2
        # Promediamos los offsets para obtener un campo de flujo 2D
        dx = offset[:, :k2].mean(dim=1, keepdim=True)
        dy = offset[:, k2:].mean(dim=1, keepdim=True)

        # Crear grid base normalizado
        grid_y, grid_x = torch.meshgrid(
            torch.linspace(-1, 1, H, device=x.device),
            torch.linspace(-1, 1, W, device=x.device),
            indexing='ij')
        grid = torch.stack([grid_x, grid_y], dim=-1).unsqueeze(0)
        grid = grid.expand(B, -1, -1, -1)

        # Aplicar offsets (normalizados a [-1,1])
        delta = torch.cat([dx, dy], dim=1).permute(0, 2, 3, 1)
        delta = delta * (2.0 / max(H, W))
        warped_grid = grid + delta

        # Warp input
        x_warped = F.grid_sample(x, warped_grid, mode='bilinear',
                                 padding_mode='border', align_corners=True)
        return self.main_conv(x_warped)
