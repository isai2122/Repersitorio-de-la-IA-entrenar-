"""
Discriminadores avanzados para entrenamiento GAN de metano SR.

Mejoras sobre el original:
  1. U-Net Discriminator: retroalimentacion por pixel (no solo global)
     -> el generador recibe gradientes mas informativos
  2. Multi-escala mejorado con gradient penalty (R1)
  3. Spectral Normalization en todas las capas
  4. Minibatch standard deviation para diversidad
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import spectral_norm


# ================================================================
#  Bloque basico con Spectral Norm
# ================================================================
class SNConvBlock(nn.Module):
    def __init__(self, in_c: int, out_c: int, stride: int = 1,
                 use_bn: bool = False):
        super().__init__()
        layers = [
            spectral_norm(nn.Conv2d(in_c, out_c, 4,
                                    stride=stride, padding=1, bias=not use_bn)),
            nn.LeakyReLU(0.2, inplace=True),
        ]
        if use_bn:
            layers.insert(1, nn.InstanceNorm2d(out_c, affine=True))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


# ================================================================
#  Minibatch Std — Fuerza diversidad en el generador
# ================================================================
class MinibatchStd(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        std = x.std(dim=0, keepdim=True).mean(dim=(1, 2, 3), keepdim=True)
        std_map = std.expand(B, 1, H, W)
        return torch.cat([x, std_map], dim=1)


# ================================================================
#  U-Net Discriminator — Feedback por pixel
#  Da retroalimentacion pixel a pixel al generador
#  Mucho mas informativo que discriminador global
# ================================================================
class UNetDiscriminator(nn.Module):
    """
    Discriminador U-Net con spectral normalization.
    Output: mapa de probabilidad [B, 1, H, W] por pixel.

    Ventaja: el generador recibe gradientes densos (por pixel)
    en vez de un solo escalar. Esto mejora detalles finos
    como bordes de pluma de gas.
    """
    def __init__(self, in_channels: int = 1, base_channels: int = 64):
        super().__init__()
        bc = base_channels

        # Encoder (downsampling)
        self.enc1 = SNConvBlock(in_channels, bc, stride=1)
        self.enc2 = SNConvBlock(bc, bc * 2, stride=2)
        self.enc3 = SNConvBlock(bc * 2, bc * 4, stride=2)
        self.enc4 = SNConvBlock(bc * 4, bc * 8, stride=2)

        # Bottleneck
        self.mbstd = MinibatchStd()
        self.bottleneck = SNConvBlock(bc * 8 + 1, bc * 8, stride=1)

        # Decoder (upsampling con skip connections)
        self.dec3 = nn.Sequential(
            spectral_norm(nn.Conv2d(bc * 8 + bc * 4, bc * 4, 3, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.dec2 = nn.Sequential(
            spectral_norm(nn.Conv2d(bc * 4 + bc * 2, bc * 2, 3, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.dec1 = nn.Sequential(
            spectral_norm(nn.Conv2d(bc * 2 + bc, bc, 3, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
        )

        # Output: realismo por pixel
        self.out = spectral_norm(nn.Conv2d(bc, 1, 3, padding=1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Encoder
        e1 = self.enc1(x)      # [B, bc, H, W]
        e2 = self.enc2(e1)     # [B, bc*2, H/2, W/2]
        e3 = self.enc3(e2)     # [B, bc*4, H/4, W/4]
        e4 = self.enc4(e3)     # [B, bc*8, H/8, W/8]

        # Bottleneck
        b = self.mbstd(e4)
        b = self.bottleneck(b)

        # Decoder con skip connections
        d3 = F.interpolate(b, size=e3.shape[2:], mode='bilinear',
                           align_corners=False)
        d3 = self.dec3(torch.cat([d3, e3], dim=1))

        d2 = F.interpolate(d3, size=e2.shape[2:], mode='bilinear',
                           align_corners=False)
        d2 = self.dec2(torch.cat([d2, e2], dim=1))

        d1 = F.interpolate(d2, size=e1.shape[2:], mode='bilinear',
                           align_corners=False)
        d1 = self.dec1(torch.cat([d1, e1], dim=1))

        return self.out(d1)


# ================================================================
#  Multi-Scale Discriminator — Analiza 3 escalas
# ================================================================
class MultiScaleDiscriminator(nn.Module):
    """
    Discriminador multi-escala: analiza imagen a 3 resoluciones.
    Cada escala tiene su propio discriminador.
    Escala 1: resolucion completa (detalles finos)
    Escala 2: x2 downsampled (estructura media)
    Escala 3: x4 downsampled (estructura global)
    """
    def __init__(self, in_channels: int = 1):
        super().__init__()
        self.disc1 = self._make_patch_disc(in_channels)
        self.disc2 = self._make_patch_disc(in_channels)
        self.disc3 = self._make_patch_disc(in_channels)
        self.down = nn.AvgPool2d(2, stride=2)

    @staticmethod
    def _make_patch_disc(in_c: int) -> nn.Sequential:
        return nn.Sequential(
            SNConvBlock(in_c, 64, stride=1),
            SNConvBlock(64, 64, stride=2),
            SNConvBlock(64, 128, stride=1),
            SNConvBlock(128, 128, stride=2),
            SNConvBlock(128, 256, stride=1),
            # Remove the last stride=2 layer to prevent feature maps from becoming too small
            SNConvBlock(256, 512, stride=1),
            spectral_norm(nn.Conv2d(512, 1, 3, padding=1)),
        )

    def forward(self, x: torch.Tensor) -> list:
        x2 = self.down(x)
        x4 = self.down(x2)
        return [self.disc1(x), self.disc2(x2), self.disc3(x4)]


# ================================================================
#  Dual Discriminator — U-Net + Multi-Scale combinados
#  Maximo feedback al generador
# ================================================================
class DualDiscriminator(nn.Module):
    """
    Combina U-Net Disc (per-pixel) con Multi-Scale Disc (multi-resolucion).
    El generador recibe feedback tanto local como global.
    """
    def __init__(self, in_channels: int = 1):
        super().__init__()
        self.unet_disc = UNetDiscriminator(in_channels)
        self.ms_disc = MultiScaleDiscriminator(in_channels)

    def forward(self, x: torch.Tensor) -> dict:
        return {
            'unet': self.unet_disc(x),
            'multi_scale': self.ms_disc(x),
        }
