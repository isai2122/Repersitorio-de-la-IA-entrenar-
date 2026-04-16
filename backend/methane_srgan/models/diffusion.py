"""
Refinamiento por Difusion ligero — Post-procesamiento SRGAN.

Tecnica DEGAN (2025): despues del SRGAN, un paso de difusion
refina detalles finos que el GAN pudo perder.

Ventajas:
  - Recupera detalles de alta frecuencia perdidos por el GAN
  - Reduce artefactos tipicos de GANs (checkerboard, ringing)
  - Rapido: solo 5-10 pasos de difusion (no 1000 como DDPM completo)
  - Se aplica sobre la salida del GAN, no reemplaza al GAN

Esto es lo que usan los mejores sistemas de SR en 2025.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional


# ================================================================
#  Noise Schedule — Beta schedule para difusion
# ================================================================
def cosine_beta_schedule(timesteps: int, s: float = 0.008):
    """Cosine schedule de Nichol & Dhariwal — mas suave que linear."""
    steps = timesteps + 1
    x = torch.linspace(0, timesteps, steps)
    alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * math.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return torch.clip(betas, 0.0001, 0.02)


# ================================================================
#  Residual Block para el denoiser
# ================================================================
class ResBlock(nn.Module):
    def __init__(self, channels: int, time_emb_dim: int = 64):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.norm1 = nn.GroupNorm(8, channels)
        self.norm2 = nn.GroupNorm(8, channels)
        self.act = nn.SiLU(inplace=True)
        # Time embedding projection
        self.time_proj = nn.Linear(time_emb_dim, channels)

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        h = self.act(self.norm1(self.conv1(x)))
        # Modular por timestep
        t = self.time_proj(t_emb)[:, :, None, None]
        h = h + t
        h = self.act(self.norm2(self.conv2(h)))
        return x + h


# ================================================================
#  Lightweight Denoiser — Red de denoising simple
# ================================================================
class LightDenoiser(nn.Module):
    """
    Red de denoising ligera para refinamiento por difusion.
    Mucho mas pequena que un U-Net completo — solo 4 ResBlocks.
    Diseada para refinar, no generar desde cero.
    """
    def __init__(self, channels: int = 1, hidden: int = 64,
                 n_blocks: int = 4, max_timesteps: int = 20):
        super().__init__()
        # Condicionamiento: imagen SR del GAN
        self.cond_proj = nn.Conv2d(channels, hidden, 3, padding=1)
        # Input: imagen ruidosa
        self.in_proj = nn.Conv2d(channels, hidden, 3, padding=1)
        # Time embedding
        self.time_emb = nn.Sequential(
            nn.Embedding(max_timesteps, hidden),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
        )
        # ResBlocks
        self.blocks = nn.ModuleList([
            ResBlock(hidden, hidden) for _ in range(n_blocks)
        ])
        # Output
        self.out = nn.Sequential(
            nn.GroupNorm(8, hidden),
            nn.SiLU(),
            nn.Conv2d(hidden, channels, 3, padding=1),
        )

    def forward(self, x_noisy: torch.Tensor, t: torch.Tensor,
                sr_condition: torch.Tensor) -> torch.Tensor:
        """
        x_noisy: imagen con ruido [B, 1, H, W]
        t: timestep [B] (int)
        sr_condition: output del GAN [B, 1, H, W]

        Returns: prediccion de ruido [B, 1, H, W]
        """
        t_emb = self.time_emb(t)  # [B, hidden]
        h = self.in_proj(x_noisy) + self.cond_proj(sr_condition)
        for block in self.blocks:
            h = block(h, t_emb)
        return self.out(h)


# ================================================================
#  Diffusion Refiner — Pipeline completo de refinamiento
# ================================================================
class DiffusionRefiner(nn.Module):
    """
    Refinador por difusion que mejora la salida del SRGAN.

    Pipeline:
    1. Tomar output SR del GAN
    2. Agregar ruido controlado (forward diffusion parcial)
    3. Denoising iterativo con el denoiser condicionado al SR
    4. Output: version refinada con detalles mejorados

    Solo 5-10 pasos de denoising (vs 1000 de DDPM completo).
    Muy rapido en inferencia.
    """
    def __init__(self, channels: int = 1, hidden: int = 64,
                 n_refine_steps: int = 10, noise_level: float = 0.3):
        super().__init__()
        self.n_steps = n_refine_steps
        self.noise_level = noise_level

        # Beta schedule
        betas = cosine_beta_schedule(n_refine_steps)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)

        self.register_buffer('betas', betas)
        self.register_buffer('alphas', alphas)
        self.register_buffer('alphas_cumprod', alphas_cumprod)
        self.register_buffer('sqrt_alphas_cumprod',
                             torch.sqrt(alphas_cumprod))
        self.register_buffer('sqrt_one_minus_alphas_cumprod',
                             torch.sqrt(1.0 - alphas_cumprod))

        # Denoiser
        self.denoiser = LightDenoiser(
            channels, hidden, n_blocks=4,
            max_timesteps=n_refine_steps
        )

    def add_noise(self, x: torch.Tensor, t: torch.Tensor,
                  noise: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Forward diffusion: agregar ruido en timestep t."""
        if noise is None:
            noise = torch.randn_like(x)
        sqrt_alpha = self.sqrt_alphas_cumprod[t][:, None, None, None]
        sqrt_one_minus = self.sqrt_one_minus_alphas_cumprod[t][:, None, None, None]
        return sqrt_alpha * x + sqrt_one_minus * noise

    @torch.no_grad()
    def refine(self, sr_gan: torch.Tensor,
               n_steps: Optional[int] = None) -> torch.Tensor:
        """
        Refina la salida del GAN usando difusion condicionada.

        sr_gan: [B, 1, H, W] — output del SRGAN
        n_steps: pasos de denoising (default: self.n_steps)
        """
        if n_steps is None:
            n_steps = self.n_steps

        B = sr_gan.shape[0]
        device = sr_gan.device

        # Empezar desde ruido parcial sobre el SR del GAN
        # No empezamos de ruido puro — empezamos del SR con ruido leve
        start_t = min(n_steps - 1, int(n_steps * self.noise_level))
        t_tensor = torch.full((B,), start_t, device=device, dtype=torch.long)
        noise = torch.randn_like(sr_gan) * self.noise_level
        x = sr_gan + noise

        # Denoising iterativo (reverse diffusion)
        for t in range(start_t, -1, -1):
            t_batch = torch.full((B,), t, device=device, dtype=torch.long)

            # Predecir ruido
            noise_pred = self.denoiser(x, t_batch, sr_gan)

            # DDPM reverse step
            alpha_t = self.alphas[t]
            alpha_cum_t = self.alphas_cumprod[t]
            beta_t = self.betas[t]

            x = (1.0 / torch.sqrt(alpha_t)) * (
                x - (beta_t / torch.sqrt(1.0 - alpha_cum_t)) * noise_pred
            )

            # Agregar ruido (excepto en el ultimo paso)
            if t > 0:
                sigma = torch.sqrt(beta_t)
                x = x + sigma * torch.randn_like(x) * 0.5

        # Mezclar refinado con original (para estabilidad)
        refined = 0.7 * x + 0.3 * sr_gan

        return refined

    def training_loss(self, hr: torch.Tensor,
                      sr_gan: torch.Tensor) -> torch.Tensor:
        """
        Perdida de entrenamiento del denoiser.
        Entrena a predecir el ruido agregado al HR.
        """
        B = hr.shape[0]
        device = hr.device

        # Random timestep
        t = torch.randint(0, self.n_steps, (B,), device=device)

        # Agregar ruido al HR
        noise = torch.randn_like(hr)
        noisy_hr = self.add_noise(hr, t, noise)

        # Predecir ruido condicionado al SR del GAN
        noise_pred = self.denoiser(noisy_hr, t, sr_gan)

        # Loss: diferencia entre ruido real y predicho
        return F.mse_loss(noise_pred, noise)
