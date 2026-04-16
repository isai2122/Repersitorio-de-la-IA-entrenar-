"""
Modulos de atencion avanzados para deteccion de metano.
Mejoras sobre el CBAM original:
  - CBAM mejorado con squeeze-excitation mas robusto
  - Cross-Scale Attention para fusionar info multi-escala
  - Spatial-Spectral Attention para datos hiperespectrales
  - Non-Local Attention mejorado con eficiencia O(N) via linear attention
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


# ================================================================
#  Channel Attention Mejorado — Squeeze-and-Excitation Dual Pool
# ================================================================
class ChannelAttention(nn.Module):
    """
    Atencion de canal con avg+max pooling y MLP compartido.
    Aprende a ponderar canales que contienen sennal de CH4.
    """
    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        mid = max(channels // reduction, 8)
        self.mlp = nn.Sequential(
            nn.Linear(channels, mid, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(mid, channels, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, _, _ = x.shape
        avg = x.mean(dim=(2, 3))
        mx = x.amax(dim=(2, 3))
        w = (self.mlp(avg) + self.mlp(mx)).sigmoid().view(B, C, 1, 1)
        return x * w


# ================================================================
#  Spatial Attention — Mapa de calor 2D para zonas de gas
# ================================================================
class SpatialAttention(nn.Module):
    """
    Genera mapa de atencion espacial 2D.
    Focaliza en regiones con alta concentracion de CH4.
    """
    def __init__(self, kernel_size: int = 7):
        super().__init__()
        pad = kernel_size // 2
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=pad, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg = x.mean(dim=1, keepdim=True)
        mx = x.amax(dim=1, keepdim=True)
        attn = torch.cat([avg, mx], dim=1)
        return x * self.conv(attn).sigmoid()


# ================================================================
#  CBAM Mejorado — Canal + Espacial + Gating residual
# ================================================================
class CBAM(nn.Module):
    """
    Convolutional Block Attention Module mejorado.
    Incluye gating residual para evitar que la atencion
    destruya features importantes durante entrenamiento temprano.
    """
    def __init__(self, channels: int, reduction: int = 16,
                 spatial_kernel: int = 7):
        super().__init__()
        self.channel = ChannelAttention(channels, reduction)
        self.spatial = SpatialAttention(spatial_kernel)
        # Gate aprendido: controla cuanta atencion aplicar
        self.gate = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attended = self.channel(x)
        attended = self.spatial(attended)
        # Gating: empieza en 0 (identidad), aprende gradualmente
        return x + self.gate * (attended - x)


# ================================================================
#  Linear Attention — O(N) en vez de O(N^2)
#  Para capturar correlaciones de largo alcance eficientemente
# ================================================================
class LinearAttention(nn.Module):
    """
    Atencion lineal usando kernel trick (ELU+1).
    Complejidad O(N) en vez de O(N^2) del softmax attention.
    Critico para imagenes satelitales grandes.
    """
    def __init__(self, dim: int, heads: int = 4):
        super().__init__()
        self.heads = heads
        head_dim = dim // heads
        self.to_qkv = nn.Conv2d(dim, dim * 3, 1, bias=False)
        self.to_out = nn.Sequential(
            nn.Conv2d(dim, dim, 1),
            nn.GroupNorm(1, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        qkv = self.to_qkv(x).chunk(3, dim=1)
        q, k, v = [t.reshape(B, self.heads, C // self.heads, H * W)
                    for t in qkv]
        # Kernel trick: phi(x) = elu(x) + 1
        q = F.elu(q, alpha=1.0) + 1
        k = F.elu(k, alpha=1.0) + 1
        # Linear attention: O(N*d^2) en vez de O(N^2*d)
        k_sum = k.sum(dim=-1, keepdim=True)
        kv = torch.einsum('bhdn,bhen->bhde', k, v)
        qkv = torch.einsum('bhdn,bhde->bhen', q, kv)
        normalizer = torch.einsum('bhdn,bhdn->bhn',
                                  q, k_sum.expand_as(q))
        out = qkv / (normalizer.unsqueeze(2) + 1e-6)
        out = out.reshape(B, C, H, W)
        return self.to_out(out) + x


# ================================================================
#  Cross-Scale Attention — Fusiona features de distintas escalas
#  La pluma de gas existe en multiples escalas espaciales
# ================================================================
class CrossScaleAttention(nn.Module):
    """
    Fusiona features de baja y alta resolucion usando atencion cruzada.
    La escala baja da contexto global, la alta da detalles de la pluma.
    """
    def __init__(self, dim: int, num_heads: int = 4):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5

        self.q_proj = nn.Conv2d(dim, dim, 1)
        self.k_proj = nn.Conv2d(dim, dim, 1)
        self.v_proj = nn.Conv2d(dim, dim, 1)
        self.out_proj = nn.Conv2d(dim, dim, 1)
        self.norm_q = nn.GroupNorm(1, dim)
        self.norm_kv = nn.GroupNorm(1, dim)

    def forward(self, x_hi: torch.Tensor,
                x_lo: torch.Tensor) -> torch.Tensor:
        """
        x_hi: features de alta resolucion [B, C, H, W]
        x_lo: features de baja resolucion [B, C, H', W'] (H'<H)
        Retorna: x_hi refinado con contexto de x_lo
        """
        B, C, H, W = x_hi.shape
        x_hi_n = self.norm_q(x_hi)
        x_lo_n = self.norm_kv(x_lo)

        # Upsample x_lo a misma resolucion que x_hi
        x_lo_up = F.interpolate(x_lo_n, size=(H, W), mode='bilinear',
                                align_corners=False)

        q = self.q_proj(x_hi_n).reshape(B, self.num_heads,
                                         C // self.num_heads, H * W)
        k = self.k_proj(x_lo_up).reshape(B, self.num_heads,
                                          C // self.num_heads, H * W)
        v = self.v_proj(x_lo_up).reshape(B, self.num_heads,
                                          C // self.num_heads, H * W)

        attn = (q.transpose(-2, -1) @ k) * self.scale
        attn = attn.softmax(dim=-1)
        out = (v @ attn.transpose(-2, -1)).reshape(B, C, H, W)
        return x_hi + self.out_proj(out)


# ================================================================
#  Spectral Attention — Atencion en el dominio de frecuencia
#  Plumas de gas tienen firmas espectrales especificas
# ================================================================
class SpectralAttention(nn.Module):
    """
    Aplica atencion en dominio de frecuencia via FFT.
    Las plumas de gas tienen patrones de baja frecuencia espacial
    que se distinguen del ruido de alta frecuencia atmosferico.
    """
    def __init__(self, channels: int):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1, channels, 1, 1))
        self.bias = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(channels, channels),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        # FFT 2D
        x_freq = torch.fft.rfft2(x, norm='ortho')
        # Filtro aprendido en frecuencia
        mag = x_freq.abs()
        phase = x_freq.angle()
        # Gate basado en estadisticas del canal
        g = self.gate(mag.float().mean(dim=(-2, -1)).unsqueeze(-1).unsqueeze(-1))
        g = g.view(B, C, 1, 1)
        # Modular magnitud
        mag = mag * (self.weight * g + self.bias)
        # Reconstruir
        x_filtered = torch.fft.irfft2(
            torch.polar(mag, phase), s=(H, W), norm='ortho')
        return x_filtered


# ================================================================
#  Plume-Aware Attention — Atencion especifica para plumas de gas
#  INNOVACION: atencion guiada por gradientes espaciales
# ================================================================
class PlumeAwareAttention(nn.Module):
    """
    Atencion que detecta automaticamente regiones con gradientes
    fuertes de concentracion (bordes de pluma) y enfoca ahi.
    Unico para deteccion de metano.
    """
    def __init__(self, channels: int):
        super().__init__()
        # Kernels Sobel fijos para gradiente
        sx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],
                          dtype=torch.float32).view(1, 1, 3, 3)
        sy = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]],
                          dtype=torch.float32).view(1, 1, 3, 3)
        self.register_buffer('sx', sx)
        self.register_buffer('sy', sy)
        self.refine = nn.Sequential(
            nn.Conv2d(channels + 1, channels, 3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Calcular magnitud del gradiente promediando canales
        x_gray = x.mean(dim=1, keepdim=True)
        gx = F.conv2d(x_gray, self.sx, padding=1)
        gy = F.conv2d(x_gray, self.sy, padding=1)
        grad_mag = torch.sqrt(gx ** 2 + gy ** 2 + 1e-8)
        # Normalizar
        grad_mag = grad_mag / (grad_mag.amax(dim=(2, 3), keepdim=True) + 1e-8)
        # Generar mascara de atencion
        attn = self.refine(torch.cat([x, grad_mag], dim=1))
        return x * attn
