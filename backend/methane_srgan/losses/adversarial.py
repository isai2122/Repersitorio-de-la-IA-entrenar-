"""
Perdidas adversariales avanzadas para entrenamiento GAN.

Mejoras:
  - GAN Relativista Promedio (RaGAN) mejorado
  - Hinge Loss para estabilidad
  - R1 Gradient Penalty (reemplaza weight clipping)
  - Soporte para U-Net + Multi-Scale discriminadores
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.autograd as autograd


# ================================================================
#  Relativistic Average GAN Loss (RaGAN)
# ================================================================
class RelativisticGANLoss(nn.Module):
    """
    RaGAN: El discriminador evalua si la imagen real es
    'mas realista que la fake en promedio' y viceversa.
    Mucho mas estable que BCE estandar.
    """
    def __init__(self):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()

    def disc_loss(self, real_preds, fake_preds) -> torch.Tensor:
        if isinstance(real_preds, list):
            loss = 0.0
            for r, f in zip(real_preds, fake_preds):
                r_mean, f_mean = r.mean(), f.mean()
                loss += self.bce(r - f_mean, torch.ones_like(r))
                loss += self.bce(f - r_mean, torch.zeros_like(f))
            return loss / len(real_preds)
        else:
            r_mean, f_mean = real_preds.mean(), fake_preds.mean()
            return (self.bce(real_preds - f_mean, torch.ones_like(real_preds)) +
                    self.bce(fake_preds - r_mean, torch.zeros_like(fake_preds)))

    def gen_loss(self, real_preds, fake_preds) -> torch.Tensor:
        if isinstance(real_preds, list):
            loss = 0.0
            for r, f in zip(real_preds, fake_preds):
                r_mean, f_mean = r.mean(), f.mean()
                loss += self.bce(r - f_mean, torch.zeros_like(r))
                loss += self.bce(f - r_mean, torch.ones_like(f))
            return loss / len(real_preds)
        else:
            r_mean, f_mean = real_preds.mean(), fake_preds.mean()
            return (self.bce(real_preds - f_mean, torch.zeros_like(real_preds)) +
                    self.bce(fake_preds - r_mean, torch.ones_like(fake_preds)))


# ================================================================
#  Hinge Loss — Alternativa mas estable
# ================================================================
class HingeLoss(nn.Module):
    """Hinge loss para GANs — muy estable, usado en BigGAN/StyleGAN."""

    def disc_loss(self, real_preds, fake_preds) -> torch.Tensor:
        if isinstance(real_preds, list):
            loss = 0.0
            for r, f in zip(real_preds, fake_preds):
                loss += F.relu(1.0 - r).mean() + F.relu(1.0 + f).mean()
            return loss / len(real_preds)
        return F.relu(1.0 - real_preds).mean() + F.relu(1.0 + fake_preds).mean()

    def gen_loss(self, real_preds, fake_preds) -> torch.Tensor:
        if isinstance(fake_preds, list):
            return -sum(f.mean() for f in fake_preds) / len(fake_preds)
        return -fake_preds.mean()


# ================================================================
#  R1 Gradient Penalty — Regularizacion del discriminador
#  Mantiene gradientes del disc cercanos a 0 en datos reales
#  -> entrenamiento estable sin colapso de modo
# ================================================================
def r1_gradient_penalty(discriminator: nn.Module,
                        real_images: torch.Tensor,
                        weight: float = 10.0) -> torch.Tensor:
    """
    R1 regularization de Mescheder et al.
    Penaliza gradientes grandes del discriminador en datos reales.
    """
    real_images = real_images.detach().requires_grad_(True)
    pred = discriminator(real_images)

    if isinstance(pred, dict):
        pred = pred['unet']
    if isinstance(pred, list):
        pred = pred[0]

    grad = autograd.grad(
        outputs=pred.sum(),
        inputs=real_images,
        create_graph=True,
        retain_graph=True,
    )[0]

    penalty = grad.pow(2).reshape(grad.shape[0], -1).sum(1).mean()
    return weight * penalty


# ================================================================
#  Dual Discriminator Loss — Para U-Net + Multi-Scale
# ================================================================
class DualDiscriminatorLoss(nn.Module):
    """
    Combina perdidas de U-Net disc y Multi-Scale disc.
    """
    def __init__(self, loss_type: str = 'relativistic'):
        super().__init__()
        if loss_type == 'relativistic':
            self.loss_fn = RelativisticGANLoss()
        else:
            self.loss_fn = HingeLoss()

    def disc_loss(self, real_out: dict, fake_out: dict) -> torch.Tensor:
        l_unet = self.loss_fn.disc_loss(real_out['unet'], fake_out['unet'])
        l_ms = self.loss_fn.disc_loss(real_out['multi_scale'],
                                       fake_out['multi_scale'])
        return l_unet + l_ms

    def gen_loss(self, real_out: dict, fake_out: dict) -> torch.Tensor:
        l_unet = self.loss_fn.gen_loss(real_out['unet'], fake_out['unet'])
        l_ms = self.loss_fn.gen_loss(real_out['multi_scale'],
                                      fake_out['multi_scale'])
        return l_unet + l_ms
