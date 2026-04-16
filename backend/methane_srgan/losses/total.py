"""
Perdida total del generador — combina todas las perdidas.

Sistema de pesos dinamico:
  - Los pesos se ajustan automaticamente segun el estado del entrenamiento
  - Las perdidas de fisica aumentan gradualmente (curriculum)
  - Las perdidas adversariales se activan despues del warm-up
"""

import torch
import torch.nn as nn
from typing import Optional

from .adversarial import RelativisticGANLoss, DualDiscriminatorLoss
from .perceptual import PerceptualLoss, FFTLoss, GradientLoss, SSIMLoss
from .physics import (WindPhysicsLoss, MassConservationLoss,
                      PlumeContinuityLoss, GaussianPlumeModelLoss)
from .wavelet import WaveletLoss, CharbonnierLoss


class TotalGeneratorLoss(nn.Module):
    """
    Funcion de perdida total del generador.
    Combina 8 perdidas con pesos dinamicos.

    Fases del entrenamiento:
      Fase 1 (warm-up): Solo pixel + SSIM
      Fase 2: + perceptual + gradient + FFT
      Fase 3: + adversarial
      Fase 4: + fisica (wind, mass, plume model)
    """
    def __init__(
        self,
        w_pixel: float = 1.0,
        w_ssim: float = 0.5,
        w_perceptual: float = 0.1,
        w_fft: float = 0.05,
        w_gradient: float = 0.1,
        w_adversarial: float = 0.005,
        w_wind: float = 0.05,
        w_mass: float = 0.02,
        w_continuity: float = 0.01,
        w_plume_model: float = 0.03,
        w_wavelet: float = 0.05,
        w_charbonnier: float = 0.3,
        scale: int = 8,
        use_dual_disc: bool = False,
    ):
        super().__init__()

        # Perdidas de reconstruccion
        self.pixel_loss = CharbonnierLoss()
        self.ssim_loss = SSIMLoss()

        # Perdidas perceptuales
        self.perceptual_loss = PerceptualLoss()
        self.fft_loss = FFTLoss()
        self.gradient_loss = GradientLoss()

        # Perdida adversarial
        if use_dual_disc:
            self.adv_loss = DualDiscriminatorLoss()
        else:
            self.adv_loss = RelativisticGANLoss()

        # Perdidas de fisica
        self.wind_loss = WindPhysicsLoss()
        self.mass_loss = MassConservationLoss(scale)
        self.continuity_loss = PlumeContinuityLoss()
        self.plume_model_loss = GaussianPlumeModelLoss()

        # Perdidas wavelet y charbonnier
        self.wavelet_loss = WaveletLoss(levels=3)
        self.charbonnier_loss = CharbonnierLoss()

        # Pesos
        self.w = {
            'pixel': w_pixel,
            'ssim': w_ssim,
            'perceptual': w_perceptual,
            'fft': w_fft,
            'gradient': w_gradient,
            'adversarial': w_adversarial,
            'wind': w_wind,
            'mass': w_mass,
            'continuity': w_continuity,
            'plume_model': w_plume_model,
            'wavelet': w_wavelet,
            'charbonnier': w_charbonnier,
        }

    def forward(
        self,
        sr: torch.Tensor,
        hr: torch.Tensor,
        real_preds=None,
        fake_preds=None,
        wind_u: Optional[torch.Tensor] = None,
        wind_v: Optional[torch.Tensor] = None,
        lr_ch4: Optional[torch.Tensor] = None,
        epoch: int = 0,
        max_epochs: int = 200,
    ) -> tuple:
        """
        Calcula perdida total con curriculum learning.

        Args:
            sr: Super-resolution output [B, 1, H_sr, W_sr]
            hr: Ground truth HR [B, 1, H_sr, W_sr]
            real_preds: Discriminador output para HR
            fake_preds: Discriminador output para SR
            wind_u, wind_v: Campo de viento [B, 1, H_sr, W_sr]
            lr_ch4: Input LR para conservacion de masa [B, 1, H_lr, W_lr]
            epoch: Epoca actual
            max_epochs: Total de epocas
        """
        losses = {}
        total = torch.tensor(0.0, device=sr.device)

        # Progreso del entrenamiento [0, 1]
        progress = min(epoch / max(max_epochs, 1), 1.0)

        # ─── Fase 1: Pixel + SSIM + Charbonnier + Wavelet (siempre activos) ───
        l_pixel = self.pixel_loss(sr, hr)
        losses['pixel'] = l_pixel.item()
        total = total + self.w['pixel'] * l_pixel

        l_ssim = self.ssim_loss(sr, hr)
        losses['ssim'] = l_ssim.item()
        total = total + self.w['ssim'] * l_ssim

        l_charb = self.charbonnier_loss(sr, hr)
        losses['charbonnier'] = l_charb.item()
        total = total + self.w['charbonnier'] * l_charb

        l_wavelet = self.wavelet_loss(sr, hr)
        losses['wavelet'] = l_wavelet.item()
        total = total + self.w['wavelet'] * l_wavelet

        # ─── Fase 2: Perceptual + Gradient + FFT (desde 10%) ───
        if progress >= 0.1:
            ramp = min((progress - 0.1) / 0.2, 1.0)

            l_perc = self.perceptual_loss(sr, hr)
            losses['perceptual'] = l_perc.item()
            total = total + self.w['perceptual'] * ramp * l_perc

            l_grad = self.gradient_loss(sr, hr)
            losses['gradient'] = l_grad.item()
            total = total + self.w['gradient'] * ramp * l_grad

            l_fft = self.fft_loss(sr, hr)
            losses['fft'] = l_fft.item()
            total = total + self.w['fft'] * ramp * l_fft

        # ─── Fase 3: Adversarial (desde 25%) ───
        if progress >= 0.25 and real_preds is not None:
            ramp = min((progress - 0.25) / 0.15, 1.0)
            l_adv = self.adv_loss.gen_loss(real_preds, fake_preds)
            losses['adversarial'] = l_adv.item()
            total = total + self.w['adversarial'] * ramp * l_adv

        # ─── Fase 4: Fisica (desde 40%) ───
        if progress >= 0.4:
            ramp = min((progress - 0.4) / 0.2, 1.0)

            if wind_u is not None and wind_v is not None:
                l_wind = self.wind_loss(sr, wind_u, wind_v)
                losses['wind'] = l_wind.item()
                total = total + self.w['wind'] * ramp * l_wind

                l_plume = self.plume_model_loss(sr, wind_u, wind_v)
                losses['plume_model'] = l_plume.item()
                total = total + self.w['plume_model'] * ramp * l_plume

            if lr_ch4 is not None:
                l_mass = self.mass_loss(sr, lr_ch4)
                losses['mass'] = l_mass.item()
                total = total + self.w['mass'] * ramp * l_mass

            l_cont = self.continuity_loss(sr)
            losses['continuity'] = l_cont.item()
            total = total + self.w['continuity'] * ramp * l_cont

        losses['total'] = total.item()
        return total, losses
