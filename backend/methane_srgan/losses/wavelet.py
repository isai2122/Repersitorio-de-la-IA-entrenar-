"""
Perdida en dominio Wavelet — Preservar contenido frecuencial.

Las transformadas wavelet descomponen la imagen en sub-bandas
de frecuencia (LL, LH, HL, HH). Cada sub-banda captura
informacion diferente:
  - LL: estructura de baja frecuencia (forma general de la pluma)
  - LH: bordes horizontales
  - HL: bordes verticales
  - HH: detalles diagonales y texturas finas

Penalizando cada sub-banda por separado, la red aprende a
reconstruir TODOS los niveles de detalle, no solo los dominantes.

NASA no usa nada de esto. Es una ventaja significativa.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ================================================================
#  Haar Wavelet Transform 2D
# ================================================================
class HaarWavelet2D(nn.Module):
    """
    Transformada Wavelet Haar 2D.
    Descompone imagen en 4 sub-bandas: LL, LH, HL, HH
    """
    def __init__(self):
        super().__init__()
        # Filtros Haar
        # Low-pass
        ll = torch.tensor([[1, 1], [1, 1]], dtype=torch.float32) / 4.0
        # High-pass
        lh = torch.tensor([[-1, -1], [1, 1]], dtype=torch.float32) / 4.0
        hl = torch.tensor([[-1, 1], [-1, 1]], dtype=torch.float32) / 4.0
        hh = torch.tensor([[1, -1], [-1, 1]], dtype=torch.float32) / 4.0

        filters = torch.stack([ll, lh, hl, hh])
        filters = filters.unsqueeze(1)  # [4, 1, 2, 2]
        self.register_buffer('filters', filters)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [B, 1, H, W]
        Returns: [B, 4, H/2, W/2] — LL, LH, HL, HH
        """
        if x.shape[1] > 1:
            x = x.mean(dim=1, keepdim=True)
        return F.conv2d(x, self.filters, stride=2)

    def inverse(self, coeffs: torch.Tensor) -> torch.Tensor:
        """
        Reconstruccion inversa (aproximada).
        coeffs: [B, 4, H/2, W/2]
        Returns: [B, 1, H, W]
        """
        filters_t = self.filters.flip(-1, -2)
        return F.conv_transpose2d(coeffs, filters_t, stride=2)


# ================================================================
#  Multi-Level Wavelet Transform
# ================================================================
class MultiLevelWavelet(nn.Module):
    """
    Transformada wavelet multi-nivel.
    Aplica Haar recursivamente sobre la sub-banda LL.
    """
    def __init__(self, levels: int = 3):
        super().__init__()
        self.levels = levels
        self.haar = HaarWavelet2D()

    def forward(self, x: torch.Tensor) -> list:
        """
        Returns: lista de coeficientes por nivel.
        Cada nivel: [B, 4, H/2^l, W/2^l]
        """
        coeffs = []
        current = x
        if current.shape[1] > 1:
            current = current.mean(dim=1, keepdim=True)

        for _ in range(self.levels):
            c = self.haar(current)
            coeffs.append(c)
            current = c[:, 0:1]  # LL para siguiente nivel
        return coeffs


# ================================================================
#  Wavelet Loss — Perdida en dominio wavelet
# ================================================================
class WaveletLoss(nn.Module):
    """
    Compara SR y HR en dominio wavelet multi-nivel.

    Pesos por sub-banda:
      - LL (estructura): peso alto
      - LH, HL (bordes): peso medio
      - HH (detalle fino): peso bajo (evitar amplificar ruido)

    Pesos por nivel:
      - Nivel 1 (mas fino): peso bajo
      - Nivel 2 (medio): peso medio
      - Nivel 3 (mas grueso): peso alto
    """
    def __init__(self, levels: int = 3,
                 band_weights: tuple = (1.0, 0.5, 0.5, 0.2),
                 level_weights: tuple = (0.3, 0.5, 1.0)):
        super().__init__()
        self.wavelet = MultiLevelWavelet(levels)
        self.band_weights = band_weights
        self.level_weights = level_weights[:levels]
        self.criterion = nn.L1Loss()

    def forward(self, sr: torch.Tensor, hr: torch.Tensor) -> torch.Tensor:
        sr_coeffs = self.wavelet(sr)
        with torch.no_grad():
            hr_coeffs = self.wavelet(hr)

        total_loss = torch.tensor(0.0, device=sr.device)

        for level_idx, (sc, hc) in enumerate(zip(sr_coeffs, hr_coeffs)):
            lw = self.level_weights[level_idx] if level_idx < len(self.level_weights) else 0.5
            # sc, hc: [B, 4, H, W]
            for band_idx in range(min(4, sc.shape[1])):
                bw = self.band_weights[band_idx] if band_idx < len(self.band_weights) else 0.5
                total_loss += lw * bw * self.criterion(
                    sc[:, band_idx:band_idx+1],
                    hc[:, band_idx:band_idx+1]
                )

        return total_loss


# ================================================================
#  Charbonnier Loss — L1 suavizado para plumas de gas
# ================================================================
class CharbonnierLoss(nn.Module):
    """
    sqrt(x^2 + epsilon^2) — mas robusto que L1 y L2.
    L1 tiene gradiente discontinuo en 0.
    L2 penaliza demasiado outliers.
    Charbonnier es el punto medio ideal.
    """
    def __init__(self, epsilon: float = 1e-6):
        super().__init__()
        self.eps_sq = epsilon ** 2

    def forward(self, sr: torch.Tensor, hr: torch.Tensor) -> torch.Tensor:
        diff = sr - hr
        return torch.sqrt(diff ** 2 + self.eps_sq).mean()
