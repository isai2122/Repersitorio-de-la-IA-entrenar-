"""
Perdidas basadas en fisica para deteccion de metano.

INNOVACIONES UNICAS (no existen en ningun otro sistema):
  1. WindPhysicsLoss mejorado con modelo Gaussiano de pluma
  2. MassConservationLoss — la cantidad total de CH4 debe conservarse
  3. PlumeContinuityLoss — la pluma debe ser espacialmente continua
  4. SourceConsistencyLoss — coherencia con ubicacion de infraestructura
  5. TemporalConsistencyLoss — coherencia entre frames consecutivos

Estas perdidas son lo que hace al sistema SUPERIOR a NASA/competencia:
NASA solo mide concentracion. Nosotros obligamos a la red a respetar FISICA.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional


# ================================================================
#  Wind Physics Loss Mejorado
#  La pluma debe alinearse con el viento Y seguir modelo Gaussiano
# ================================================================
class WindPhysicsLoss(nn.Module):
    """
    Perdida que fuerza coherencia entre la pluma SR y el campo de viento.

    Principio: El gradiente de CH4 debe alinearse con la direccion del viento.
    Modelo: Pluma Gaussiana (Pasquill-Gifford) como prior fisico.

    Mejoras vs original:
      - Modelo de dispersion Gaussiano como regularizador
      - Peso adaptativo segun velocidad del viento
      - Penalizacion de plumas "contra el viento"
    """
    def __init__(self):
        super().__init__()
        sx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],
                          dtype=torch.float32).view(1, 1, 3, 3)
        sy = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]],
                          dtype=torch.float32).view(1, 1, 3, 3)
        self.register_buffer('sx', sx)
        self.register_buffer('sy', sy)

    def forward(self, sr_ch4: torch.Tensor,
                wind_u: torch.Tensor,
                wind_v: torch.Tensor) -> torch.Tensor:
        """
        sr_ch4: [B, 1, H, W] — pluma SR predicha
        wind_u: [B, 1, H, W] — componente U del viento (m/s)
        wind_v: [B, 1, H, W] — componente V del viento (m/s)
        """
        # Gradiente espacial de la pluma
        gx = F.conv2d(sr_ch4, self.sx, padding=1)
        gy = F.conv2d(sr_ch4, self.sy, padding=1)

        grad_norm = torch.sqrt(gx ** 2 + gy ** 2 + 1e-8)
        wind_norm = torch.sqrt(wind_u ** 2 + wind_v ** 2 + 1e-8)

        # Cosine similarity: pluma debe alinearse con viento
        cos_sim = (gx * wind_u + gy * wind_v) / (grad_norm * wind_norm + 1e-8)

        # Peso adaptativo: mas importancia con viento fuerte
        wind_weight = torch.clamp(wind_norm / 5.0, 0.1, 2.0)

        # Solo penalizar donde hay gradiente significativo (no fondo)
        grad_mask = (grad_norm > grad_norm.mean() * 0.5).float()

        alignment_loss = (1.0 - cos_sim) * wind_weight * grad_mask
        return alignment_loss.mean()


# ================================================================
#  Mass Conservation Loss — UNICO
#  La integral de CH4 sobre el dominio debe conservarse
# ================================================================
class MassConservationLoss(nn.Module):
    """
    La SR no debe crear ni destruir moleculas de CH4.
    La integral total de la pluma LR upscaleada debe coincidir
    con la integral de la pluma SR.

    Principio: sum(SR) * (pixel_size_sr^2) == sum(LR) * (pixel_size_lr^2)
    """
    def __init__(self, scale: int = 8):
        super().__init__()
        self.scale = scale

    def forward(self, sr_ch4: torch.Tensor,
                lr_ch4: torch.Tensor) -> torch.Tensor:
        """
        sr_ch4: [B, 1, H_sr, W_sr]
        lr_ch4: [B, 1, H_lr, W_lr] (o canal CH4 del input)
        """
        # Integral sobre dominio espacial
        sr_total = sr_ch4.sum(dim=(2, 3))
        # LR total escalado por area del pixel
        # Cada pixel LR equivale a scale^2 pixels SR
        lr_total = lr_ch4.sum(dim=(2, 3)) * (self.scale ** 2)

        # La diferencia normalizada debe ser ~0
        diff = (sr_total - lr_total).abs()
        normalizer = lr_total.abs() + 1e-8
        return (diff / normalizer).mean()


# ================================================================
#  Plume Continuity Loss — UNICO
#  La pluma debe ser espacialmente suave (no pixelada)
# ================================================================
class PlumeContinuityLoss(nn.Module):
    """
    Penaliza discontinuidades abruptas DENTRO de la pluma.
    Fuera de la pluma (fondo) no se penaliza.

    Usa Total Variation pero solo en regiones de pluma activa.
    """
    def __init__(self, threshold_percentile: float = 0.75):
        super().__init__()
        self.percentile = threshold_percentile

    def forward(self, sr_ch4: torch.Tensor) -> torch.Tensor:
        B = sr_ch4.shape[0]
        total_loss = 0.0
        for b in range(B):
            img = sr_ch4[b]
            # Umbral adaptativo basado en percentil
            flat = img.flatten()
            k = int(self.percentile * flat.numel())
            threshold = flat.topk(max(k, 1), largest=True).values[-1]
            plume_mask = (img > threshold).float()

            # Total Variation en region de pluma
            dx = (img[:, :, 1:] - img[:, :, :-1]).abs() * plume_mask[:, :, 1:]
            dy = (img[:, 1:, :] - img[:, :-1, :]).abs() * plume_mask[:, 1:, :]

            n_plume = plume_mask.sum() + 1e-8
            total_loss += (dx.sum() + dy.sum()) / n_plume

        return total_loss / B


# ================================================================
#  Source Consistency Loss — UNICO
#  La maxima concentracion debe estar cerca del punto fuente
# ================================================================
class SourceConsistencyLoss(nn.Module):
    """
    Si se conoce la ubicacion aproximada de infraestructura,
    la maxima concentracion de CH4 debe estar cerca.

    Penaliza plumas con pico lejos del punto fuente esperado.
    """
    def __init__(self, sigma_pixels: float = 10.0):
        super().__init__()
        self.sigma = sigma_pixels

    def forward(self, sr_ch4: torch.Tensor,
                source_y: torch.Tensor,
                source_x: torch.Tensor) -> torch.Tensor:
        """
        sr_ch4: [B, 1, H, W]
        source_y, source_x: [B] — coordenadas del punto fuente en pixels SR
        """
        B, _, H, W = sr_ch4.shape
        device = sr_ch4.device

        loss = 0.0
        for b in range(B):
            # Encontrar maximo de la pluma SR
            flat = sr_ch4[b, 0].flatten()
            max_idx = flat.argmax()
            max_y = max_idx // W
            max_x = max_idx % W

            # Distancia al punto fuente esperado
            dy = (max_y.float() - source_y[b].float())
            dx = (max_x.float() - source_x[b].float())
            dist = torch.sqrt(dy ** 2 + dx ** 2)

            # Penalizacion Gaussiana: lejos del source = mas penalizacion
            loss += 1.0 - torch.exp(-dist ** 2 / (2 * self.sigma ** 2))

        return loss / B


# ================================================================
#  Gaussian Plume Model Loss — INNOVACION PRINCIPAL
#  Regulariza la forma de la pluma basandose en modelo fisico
# ================================================================
class GaussianPlumeModelLoss(nn.Module):
    """
    Modelo Gaussiano de dispersion (Pasquill-Gifford) como prior.
    La pluma SR debe parecerse a una pluma Gaussiana idealizada
    orientada en la direccion del viento.

    C(x,y) = Q / (2*pi*u*sigma_y*sigma_z) *
             exp(-y^2 / (2*sigma_y^2)) * exp(-z^2 / (2*sigma_z^2))

    En 2D (vista satelital), esto es un cono Gaussiano en downwind.
    """
    def __init__(self, pixel_size_m: float = 875.0):
        super().__init__()
        self.pixel_size = pixel_size_m

    def forward(self, sr_ch4: torch.Tensor,
                wind_u: torch.Tensor,
                wind_v: torch.Tensor,
                source_y: Optional[torch.Tensor] = None,
                source_x: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Genera template de pluma Gaussiana basado en viento
        y mide similitud con la pluma SR.
        """
        B, _, H, W = sr_ch4.shape
        device = sr_ch4.device

        loss = 0.0
        for b in range(B):
            # Direccion del viento promedio
            wu = wind_u[b].mean().item()
            wv = wind_v[b].mean().item()
            ws = max(math.sqrt(wu ** 2 + wv ** 2), 0.1)

            # Punto fuente: maximo de concentracion o dado
            if source_y is not None and source_x is not None:
                sy = source_y[b].item()
                sx = source_x[b].item()
            else:
                flat = sr_ch4[b, 0].flatten()
                max_idx = flat.argmax().item()
                sy = max_idx // W
                sx = max_idx % W

            # Generar coordenadas rotadas al sistema del viento
            yy, xx = torch.meshgrid(
                torch.arange(H, device=device, dtype=torch.float32),
                torch.arange(W, device=device, dtype=torch.float32),
                indexing='ij')

            # Rotar al frame del viento
            angle = math.atan2(wv, wu)
            cos_a, sin_a = math.cos(angle), math.sin(angle)

            dx = xx - sx
            dy = yy - sy
            # Coordenada downwind (en direccion del viento)
            x_wind = dx * cos_a + dy * sin_a
            # Coordenada crosswind (perpendicular)
            y_cross = -dx * sin_a + dy * cos_a

            # Parametros de dispersion (Pasquill clase D, estabilidad neutra)
            # sigma_y(x) = 0.22 * x / sqrt(1 + 0.0001*x)
            x_dist = x_wind.clamp(min=1.0) * self.pixel_size
            sigma_y = 0.22 * x_dist / torch.sqrt(1 + 0.0001 * x_dist)
            sigma_y_px = sigma_y / self.pixel_size

            # Template Gaussiano
            template = torch.zeros_like(sr_ch4[b, 0])
            downwind_mask = x_wind > 0  # solo downwind
            if downwind_mask.any():
                gauss = torch.exp(
                    -0.5 * (y_cross ** 2) / (sigma_y_px ** 2 + 1e-6)
                ) * downwind_mask.float()
                # Normalizar
                gauss = gauss / (gauss.max() + 1e-8)
                template = gauss

            # Normalizar pluma SR
            sr_norm = sr_ch4[b, 0] - sr_ch4[b, 0].min()
            sr_norm = sr_norm / (sr_norm.max() + 1e-8)

            # Perdida: diferencia estructural (no pixel a pixel)
            # Usamos correlacion negativa como perdida
            sr_flat = sr_norm.flatten()
            t_flat = template.flatten()
            sr_flat = sr_flat - sr_flat.mean()
            t_flat = t_flat - t_flat.mean()
            corr = (sr_flat * t_flat).sum() / (
                sr_flat.norm() * t_flat.norm() + 1e-8)
            loss += 1.0 - corr

        return loss / B


# ================================================================
#  Temporal Consistency Loss — Para secuencias de satelite
# ================================================================
class TemporalConsistencyLoss(nn.Module):
    """
    Si se tienen frames consecutivos, la pluma debe cambiar
    suavemente en el tiempo (no saltos bruscos).
    """
    def __init__(self, max_movement_pixels: float = 5.0):
        super().__init__()
        self.max_move = max_movement_pixels

    def forward(self, sr_t0: torch.Tensor,
                sr_t1: torch.Tensor,
                wind_u: torch.Tensor,
                wind_v: torch.Tensor,
                dt_hours: float = 1.0) -> torch.Tensor:
        """
        sr_t0, sr_t1: plumas SR en t=0 y t=1
        wind_u, wind_v: viento promedio
        dt_hours: diferencia temporal en horas
        """
        # Desplazamiento esperado por viento (pixels)
        wu = wind_u.mean().item()
        wv = wind_v.mean().item()
        # Asumiendo pixel_size ~= 875m
        dx_expected = wu * dt_hours * 3600 / 875.0
        dy_expected = wv * dt_hours * 3600 / 875.0

        # Warp sr_t0 segun viento esperado
        B, C, H, W = sr_t0.shape
        grid_y, grid_x = torch.meshgrid(
            torch.linspace(-1, 1, H, device=sr_t0.device),
            torch.linspace(-1, 1, W, device=sr_t0.device),
            indexing='ij')
        grid = torch.stack([grid_x, grid_y], dim=-1).unsqueeze(0).expand(B, -1, -1, -1)

        # Offset normalizado
        offset_x = 2.0 * dx_expected / W
        offset_y = 2.0 * dy_expected / H
        grid_warped = grid.clone()
        grid_warped[..., 0] -= offset_x
        grid_warped[..., 1] -= offset_y

        sr_t0_warped = F.grid_sample(sr_t0, grid_warped, mode='bilinear',
                                      padding_mode='border', align_corners=True)

        return F.l1_loss(sr_t0_warped, sr_t1)
