"""
Metricas de evaluacion para super-resolucion de metano.

Incluye:
  - PSNR (Peak Signal-to-Noise Ratio)
  - SSIM (Structural Similarity Index)
  - LPIPS (Learned Perceptual Image Patch Similarity) — si disponible
  - FID (Frechet Inception Distance) — si disponible
  - Metricas especificas para deteccion de metano:
    - Detection Precision / Recall
    - Source Localization Error
    - Physical Consistency Score
"""

import torch
import torch.nn.functional as F
import numpy as np
import math
from typing import Dict, Optional
from scipy.ndimage import label


# ================================================================
#  PSNR
# ================================================================
def psnr(sr: np.ndarray, hr: np.ndarray,
         data_range: Optional[float] = None) -> float:
    """Peak Signal-to-Noise Ratio."""
    if data_range is None:
        data_range = hr.max() - hr.min()
    mse = np.mean((sr - hr) ** 2)
    if mse < 1e-10:
        return float('inf')
    return float(10 * math.log10(data_range ** 2 / mse))


def psnr_torch(sr: torch.Tensor, hr: torch.Tensor,
               data_range: float = 2.0) -> float:
    """PSNR para tensores [-1, 1]."""
    mse = F.mse_loss(sr, hr).item()
    if mse < 1e-10:
        return float('inf')
    return float(10 * math.log10(data_range ** 2 / mse))


# ================================================================
#  SSIM
# ================================================================
def ssim(sr: np.ndarray, hr: np.ndarray,
         window_size: int = 11, sigma: float = 1.5,
         C1: float = 0.01**2, C2: float = 0.03**2) -> float:
    """Structural Similarity Index."""
    from scipy.ndimage import uniform_filter

    mu_sr = uniform_filter(sr, window_size)
    mu_hr = uniform_filter(hr, window_size)

    mu_sr_sq = mu_sr ** 2
    mu_hr_sq = mu_hr ** 2
    mu_sr_hr = mu_sr * mu_hr

    sigma_sr_sq = uniform_filter(sr ** 2, window_size) - mu_sr_sq
    sigma_hr_sq = uniform_filter(hr ** 2, window_size) - mu_hr_sq
    sigma_sr_hr = uniform_filter(sr * hr, window_size) - mu_sr_hr

    numerator = (2 * mu_sr_hr + C1) * (2 * sigma_sr_hr + C2)
    denominator = (mu_sr_sq + mu_hr_sq + C1) * (sigma_sr_sq + sigma_hr_sq + C2)

    ssim_map = numerator / (denominator + 1e-8)
    return float(ssim_map.mean())


# ================================================================
#  Metricas de deteccion de metano
# ================================================================
def detection_metrics(sr_ch4: np.ndarray, hr_ch4: np.ndarray,
                      threshold_sigma: float = 3.0) -> Dict:
    """
    Precision y recall de deteccion de hotspots.
    Compara clusters detectados en SR vs HR.
    """
    def _get_clusters(img, sigma_thresh):
        mean = img.mean()
        std = img.std()
        mask = img > (mean + sigma_thresh * std)
        labeled_arr, n = label(mask)
        centers = []
        for i in range(1, n + 1):
            region = labeled_arr == i
            if region.sum() >= 2:
                from scipy.ndimage import center_of_mass
                cy, cx = center_of_mass(region)
                centers.append((cy, cx))
        return centers

    sr_centers = _get_clusters(sr_ch4, threshold_sigma)
    hr_centers = _get_clusters(hr_ch4, threshold_sigma)

    if len(hr_centers) == 0:
        return {'precision': 1.0 if len(sr_centers) == 0 else 0.0,
                'recall': 1.0,
                'f1': 1.0 if len(sr_centers) == 0 else 0.0,
                'n_sr': len(sr_centers), 'n_hr': 0}

    if len(sr_centers) == 0:
        return {'precision': 0.0, 'recall': 0.0, 'f1': 0.0,
                'n_sr': 0, 'n_hr': len(hr_centers)}

    # Match por distancia (10 pixels = match)
    match_threshold = 10.0
    matched = 0
    used_hr = set()

    for sy, sx in sr_centers:
        best_dist = float('inf')
        best_idx = -1
        for j, (hy, hx) in enumerate(hr_centers):
            if j in used_hr:
                continue
            d = math.sqrt((sy - hy)**2 + (sx - hx)**2)
            if d < best_dist:
                best_dist = d
                best_idx = j
        if best_dist < match_threshold and best_idx >= 0:
            matched += 1
            used_hr.add(best_idx)

    precision = matched / len(sr_centers) if sr_centers else 0
    recall = matched / len(hr_centers) if hr_centers else 0
    f1 = (2 * precision * recall / (precision + recall)
          if (precision + recall) > 0 else 0)

    return {
        'precision': float(precision),
        'recall': float(recall),
        'f1': float(f1),
        'n_sr': len(sr_centers),
        'n_hr': len(hr_centers),
        'matched': matched,
    }


def physical_consistency(sr_ch4: np.ndarray, lr_ch4: np.ndarray,
                         scale: int = 8) -> Dict:
    """
    Evalua consistencia fisica de la SR:
    1. Conservacion de masa
    2. Suavidad (no artefactos)
    3. Rango de valores razonable
    """
    # Conservacion de masa
    sr_total = sr_ch4.sum()
    lr_total = lr_ch4.sum() * (scale ** 2)
    mass_error = abs(sr_total - lr_total) / (abs(lr_total) + 1e-8)

    # Suavidad: gradiente promedio (menor = mas suave)
    grad_y = np.abs(sr_ch4[1:, :] - sr_ch4[:-1, :])
    grad_x = np.abs(sr_ch4[:, 1:] - sr_ch4[:, :-1])
    smoothness = float((grad_y.mean() + grad_x.mean()) / 2)

    # Rango de valores
    in_range = (sr_ch4.min() >= lr_ch4.min() * 0.5 and
                sr_ch4.max() <= lr_ch4.max() * 2.0)

    return {
        'mass_conservation_error': float(mass_error),
        'smoothness': smoothness,
        'values_in_range': bool(in_range),
        'sr_min': float(sr_ch4.min()),
        'sr_max': float(sr_ch4.max()),
        'sr_mean': float(sr_ch4.mean()),
    }


def evaluate_full(sr_ch4: np.ndarray, hr_ch4: np.ndarray,
                  lr_ch4: np.ndarray, scale: int = 8) -> Dict:
    """Evaluacion completa con todas las metricas."""
    results = {
        'psnr': psnr(sr_ch4, hr_ch4),
        'ssim': ssim(sr_ch4, hr_ch4),
    }
    results.update({f'det_{k}': v
                    for k, v in detection_metrics(sr_ch4, hr_ch4).items()})
    results.update({f'phys_{k}': v
                    for k, v in physical_consistency(
                        sr_ch4, lr_ch4, scale).items()})
    return results
