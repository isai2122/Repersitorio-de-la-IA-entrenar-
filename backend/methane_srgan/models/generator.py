"""
Generador Hibrido RRDB + Swin Transformer para Super-Resolucion de Metano.

Arquitectura: CNN (local) + Transformer (global) = lo mejor de ambos mundos.

Mejoras sobre el original:
  1. Cuerpo hibrido: bloques RRDB capturan texturas locales,
     Swin Transformer captura dependencias globales de la pluma
  2. Multi-escala: features piramidales para plumas de distintos tamanos
  3. Upsampling progresivo con atencion entre escalas
  4. Skip connections profundos para preservar informacion
  5. Dropout para MC-Dropout en inferencia (incertidumbre)
  6. AdaptiveConv para distorsiones geometricas satelitales

Input:  [B, C_in, H, W]  donde C_in = num canales de entrada
        - Canal 0: CH4 columnar (mol/m2)
        - Canal 1: qa_value (calidad del pixel)
        - Canales 2+: auxiliares opcionales (viento, albedo, etc.)
Output: [B, 1, H*scale, W*scale] — pluma SR de alta definicion
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional

from .blocks import (RRDB, SwinStage, SubPixelUpsample,
                     AdaptiveConv2d, ECA)
from .attention import (CBAM, LinearAttention, CrossScaleAttention,
                        PlumeAwareAttention, SpectralAttention)
from .fusion import MultiSourceFusion


class HybridGeneratorRRDB(nn.Module):
    """
    Generador hibrido CNN-Transformer de elite.
    Diseno: Head -> RRDB Body -> Swin Body -> Fusion -> Upsample -> Tail
    """
    def __init__(
        self,
        in_channels: int = 2,
        out_channels: int = 1,
        n_feat: int = 64,
        n_rrdb: int = 16,
        n_swin_depth: int = 6,
        n_swin_heads: int = 4,
        swin_window: int = 8,
        scale: int = 8,
        dropout: float = 0.1,
        use_adaptive_conv: bool = True,
    ):
        super().__init__()
        self.scale = scale
        self.n_feat = n_feat

        # ─── Head: Extraccion inicial de features ───
        if use_adaptive_conv:
            self.head = nn.Sequential(
                AdaptiveConv2d(in_channels, n_feat, 3),
                nn.LeakyReLU(0.2, inplace=True),
            )
        else:
            self.head = nn.Sequential(
                nn.Conv2d(in_channels, n_feat, 3, padding=1),
                nn.LeakyReLU(0.2, inplace=True),
            )

        # ─── Body CNN: RRDB blocks para features locales ───
        self.rrdb_body = nn.Sequential(
            *[RRDB(n_feat, growth=32, use_eca=True) for _ in range(n_rrdb)]
        )
        self.rrdb_conv = nn.Conv2d(n_feat, n_feat, 3, padding=1)

        # ─── Body Transformer: Swin stages para contexto global ───
        self.swin_body = SwinStage(
            dim=n_feat, depth=n_swin_depth,
            num_heads=n_swin_heads, window_size=swin_window,
        )
        self.swin_conv = nn.Conv2d(n_feat, n_feat, 3, padding=1)

        # ─── Fusion: Combinar CNN + Transformer ───
        self.fusion = nn.Sequential(
            nn.Conv2d(n_feat * 2, n_feat, 1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(n_feat, n_feat, 3, padding=1),
        )

        # ─── Atencion especializada para plumas ───
        self.plume_attn = PlumeAwareAttention(n_feat)
        self.spectral_attn = SpectralAttention(n_feat)

        # ─── Dropout para MC-Dropout (incertidumbre) ───
        self.mc_dropout = nn.Dropout2d(dropout)

        # ─── Fusion Multi-Fuente (Sentinel-2, Infra, Viento) ───
        self.fusion_module = MultiSourceFusion(
            ch4_channels=n_feat,
            use_s2=True,
            use_infra=True,
            use_wind=True,
            aux_dim=32
        )

        # ─── Upsampling progresivo ───
        # scale=8 -> 3 etapas de x2 (2^3=8)
        # scale=4 -> 2 etapas de x2
        # scale=16 -> 4 etapas de x2
        n_up = 0
        s = scale
        while s > 1:
            s //= 2
            n_up += 1

        self.upsamplers = nn.ModuleList()
        self.up_attns = nn.ModuleList()
        for _ in range(n_up):
            self.upsamplers.append(SubPixelUpsample(n_feat, scale=2))
            self.up_attns.append(ECA(n_feat))

        # ─── Tail: Reconstruccion final ───
        self.tail = nn.Sequential(
            nn.Conv2d(n_feat, n_feat, 3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(n_feat, n_feat // 2, 3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(n_feat // 2, out_channels, 3, padding=1),
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, a=0.2,
                                        nonlinearity='leaky_relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor, 
                s2: Optional[torch.Tensor] = None,
                infra: Optional[torch.Tensor] = None,
                wind: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, C, H, W = x.shape

        # Head
        feat = self.head(x)
        identity = feat

        # RRDB body (features locales/texturas)
        rrdb_out = self.rrdb_body(feat)
        rrdb_out = self.rrdb_conv(rrdb_out)

        # Swin body (contexto global)
        B_, C_, H_, W_ = rrdb_out.shape
        swin_in = rrdb_out.flatten(2).transpose(1, 2)  # [B, H*W, C]
        swin_out = self.swin_body(swin_in, H_, W_)
        swin_out = swin_out.transpose(1, 2).view(B_, C_, H_, W_)
        swin_out = self.swin_conv(swin_out)

        # Fusion CNN + Transformer
        fused = self.fusion(torch.cat([rrdb_out, swin_out], dim=1))

        # Fusion Multi-Fuente (S2, Infra, Viento)
        fused = self.fusion_module(fused, s2, infra, wind)

        # Skip connection global
        fused = fused + identity

        # Atencion especializada
        fused = self.plume_attn(fused)
        fused = self.spectral_attn(fused)

        # MC-Dropout (activo durante training y MC inference)
        fused = self.mc_dropout(fused)

        # Upsampling progresivo con atencion
        up = fused
        for upsampler, attn in zip(self.upsamplers, self.up_attns):
            up = upsampler(up)
            up = attn(up)

        # Tail
        out = self.tail(up)
        return out


# ================================================================
#  Generador Ligero — Para entrenamiento rapido / GPUs pequenas
# ================================================================
class LightGenerator(nn.Module):
    """
    Version ligera para GPUs con <8GB VRAM.
    Menos RRDB, sin Swin Transformer, atencion basica.
    """
    def __init__(self, in_channels: int = 2, out_channels: int = 1,
                 n_feat: int = 48, n_rrdb: int = 8, scale: int = 8):
        super().__init__()
        self.head = nn.Conv2d(in_channels, n_feat, 3, padding=1)
        self.body = nn.Sequential(
            *[RRDB(n_feat, growth=24, use_eca=True) for _ in range(n_rrdb)]
        )
        self.body_conv = nn.Conv2d(n_feat, n_feat, 3, padding=1)
        self.attn = CBAM(n_feat)

        n_up = 0
        s = scale
        while s > 1:
            s //= 2
            n_up += 1
        self.up = nn.Sequential(
            *[SubPixelUpsample(n_feat, 2) for _ in range(n_up)]
        )
        self.tail = nn.Sequential(
            nn.Conv2d(n_feat, n_feat // 2, 3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(n_feat // 2, out_channels, 3, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.head(x)
        body = self.body_conv(self.body(feat))
        body = self.attn(body)
        feat = feat + body
        feat = self.up(feat)
        return self.tail(feat)
