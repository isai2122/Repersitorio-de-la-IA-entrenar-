"""
Perdidas perceptuales y de frecuencia para super-resolucion.

Mejoras:
  - VGG19 multi-nivel con pesos diferenciados
  - Perdida en dominio de frecuencia (FFT) para texturas
  - Perdida de gradiente (bordes de pluma de gas)
  - Perdida SSIM diferenciable
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional


# ================================================================
#  VGG19 Feature Extractor
# ================================================================
class VGG19Features(nn.Module):
    """
    Extrae features de VGG19 en multiples capas.
    Capas: conv1_2, conv2_2, conv3_4, conv4_4, conv5_4
    """
    def __init__(self, layers=(3, 8, 17, 26, 35)):
        super().__init__()
        try:
            from torchvision.models import vgg19, VGG19_Weights
            vgg = vgg19(weights=VGG19_Weights.DEFAULT).features
        except Exception:
            from torchvision.models import vgg19
            vgg = vgg19(pretrained=True).features

        self.slices = nn.ModuleList()
        prev = 0
        for idx in layers:
            self.slices.append(nn.Sequential(*list(vgg[prev:idx + 1])))
            prev = idx + 1

        for p in self.parameters():
            p.requires_grad = False

        # Converter 1-canal a 3-canal para VGG
        self.expand = nn.Conv2d(1, 3, 1, bias=False)
        nn.init.constant_(self.expand.weight, 1.0 / 3.0)
        self.expand.weight.requires_grad = False

        # ImageNet normalization
        self.register_buffer('mean',
                             torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('std',
                             torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x: torch.Tensor) -> list:
        if x.shape[1] == 1:
            x = self.expand(x)
        x = (x - self.mean) / self.std
        features = []
        for sl in self.slices:
            x = sl(x)
            features.append(x)
        return features


# ================================================================
#  Multi-Level Perceptual Loss
# ================================================================
class PerceptualLoss(nn.Module):
    """
    Perdida perceptual multi-nivel con VGG19.
    Pesos crecientes para capas mas profundas (estructura > textura).
    """
    def __init__(self, layer_weights=(0.1, 0.1, 0.25, 0.5, 1.0)):
        super().__init__()
        self.vgg = VGG19Features()
        self.weights = layer_weights
        self.criterion = nn.L1Loss()

    def forward(self, sr: torch.Tensor, hr: torch.Tensor) -> torch.Tensor:
        sr_feats = self.vgg(sr)
        with torch.no_grad():
            hr_feats = self.vgg(hr)
        loss = 0.0
        for w, sf, hf in zip(self.weights, sr_feats, hr_feats):
            loss += w * self.criterion(sf, hf)
        return loss


# ================================================================
#  FFT Frequency Loss — Perdida en dominio de frecuencia
#  Captura texturas y patrones periodicos de plumas de gas
# ================================================================
class FFTLoss(nn.Module):
    """
    Compara SR y HR en dominio de frecuencia.
    Las plumas de gas tienen componentes de baja frecuencia
    caracteristicos que deben preservarse.
    """
    def __init__(self, loss_weight: float = 1.0):
        super().__init__()
        self.weight = loss_weight

    def forward(self, sr: torch.Tensor, hr: torch.Tensor) -> torch.Tensor:
        sr_fft = torch.fft.rfft2(sr, norm='ortho')
        hr_fft = torch.fft.rfft2(hr, norm='ortho')
        # Perdida en magnitud y fase
        mag_loss = F.l1_loss(sr_fft.abs(), hr_fft.abs())
        phase_loss = F.l1_loss(sr_fft.angle(), hr_fft.angle())
        return self.weight * (mag_loss + 0.1 * phase_loss)


# ================================================================
#  Gradient Loss — Preservar bordes de pluma
# ================================================================
class GradientLoss(nn.Module):
    """
    Penaliza diferencias en gradientes espaciales (bordes).
    Critico para preservar contornos de la pluma de gas.
    """
    def __init__(self):
        super().__init__()
        # Sobel kernels
        kx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],
                          dtype=torch.float32).view(1, 1, 3, 3)
        ky = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]],
                          dtype=torch.float32).view(1, 1, 3, 3)
        self.register_buffer('kx', kx)
        self.register_buffer('ky', ky)

    def _gradient(self, x: torch.Tensor):
        if x.shape[1] > 1:
            x = x.mean(dim=1, keepdim=True)
        gx = F.conv2d(x, self.kx, padding=1)
        gy = F.conv2d(x, self.ky, padding=1)
        return gx, gy

    def forward(self, sr: torch.Tensor, hr: torch.Tensor) -> torch.Tensor:
        sr_gx, sr_gy = self._gradient(sr)
        hr_gx, hr_gy = self._gradient(hr)
        return F.l1_loss(sr_gx, hr_gx) + F.l1_loss(sr_gy, hr_gy)


# ================================================================
#  SSIM Loss — Structural Similarity diferenciable
# ================================================================
class SSIMLoss(nn.Module):
    """
    1 - SSIM como funcion de perdida.
    Preserva estructura perceptual mejor que L1/L2.
    """
    def __init__(self, window_size: int = 11, sigma: float = 1.5):
        super().__init__()
        self.window_size = window_size
        gauss = torch.tensor([
            math.exp(-(x - window_size // 2) ** 2 / (2 * sigma ** 2))
            for x in range(window_size)
        ])
        gauss = gauss / gauss.sum()
        kernel_1d = gauss.unsqueeze(1)
        kernel_2d = kernel_1d @ kernel_1d.t()
        kernel = kernel_2d.expand(1, 1, window_size, window_size).contiguous()
        self.register_buffer('window', kernel)
        self.C1 = 0.01 ** 2
        self.C2 = 0.03 ** 2

    def forward(self, sr: torch.Tensor, hr: torch.Tensor) -> torch.Tensor:
        if sr.shape[1] > 1:
            sr = sr.mean(dim=1, keepdim=True)
            hr = hr.mean(dim=1, keepdim=True)

        pad = self.window_size // 2
        mu_sr = F.conv2d(sr, self.window, padding=pad)
        mu_hr = F.conv2d(hr, self.window, padding=pad)

        mu_sr_sq = mu_sr ** 2
        mu_hr_sq = mu_hr ** 2
        mu_sr_hr = mu_sr * mu_hr

        sigma_sr_sq = F.conv2d(sr * sr, self.window, padding=pad) - mu_sr_sq
        sigma_hr_sq = F.conv2d(hr * hr, self.window, padding=pad) - mu_hr_sq
        sigma_sr_hr = F.conv2d(sr * hr, self.window, padding=pad) - mu_sr_hr

        ssim = ((2 * mu_sr_hr + self.C1) * (2 * sigma_sr_hr + self.C2)) / \
               ((mu_sr_sq + mu_hr_sq + self.C1) * (sigma_sr_sq + sigma_hr_sq + self.C2))

        return 1.0 - ssim.mean()
