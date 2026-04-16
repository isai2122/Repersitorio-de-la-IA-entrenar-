"""
EMA (Exponential Moving Average) mejorado para pesos del generador.

Mejoras:
  - Decay dinamico que aumenta con las epocas
  - Warm-up: los primeros N steps no se promedian
  - Soporte para guardar/cargar estado
"""

import torch
import torch.nn as nn
from copy import deepcopy


class EMA:
    """
    Mantiene una copia promediada de los pesos del modelo.
    Los pesos EMA dan inferencia mas estable y suave.

    Decay dinamico: empieza bajo (aprender rapido) y sube (estabilizar).
    Formula: decay_t = min(decay, (1 + t) / (10 + t))
    """
    def __init__(self, model: nn.Module, decay: float = 0.9999,
                 warmup_steps: int = 2000):
        self.shadow = deepcopy(model).eval()
        self.decay = decay
        self.warmup_steps = warmup_steps
        self.step_count = 0

        for p in self.shadow.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module):
        self.step_count += 1

        if self.step_count <= self.warmup_steps:
            # Durante warm-up, copiar directamente
            for s, m in zip(self.shadow.parameters(), model.parameters()):
                s.data.copy_(m.data)
            return

        # Decay dinamico
        d = min(self.decay, (1 + self.step_count) / (10 + self.step_count))

        for s, m in zip(self.shadow.parameters(), model.parameters()):
            s.data.lerp_(m.data, 1.0 - d)

        # Tambien actualizar buffers (BatchNorm stats, etc.)
        for s, m in zip(self.shadow.buffers(), model.buffers()):
            s.data.copy_(m.data)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return self.shadow(x)

    def state_dict(self) -> dict:
        return {
            'shadow': self.shadow.state_dict(),
            'decay': self.decay,
            'step_count': self.step_count,
        }

    def load_state_dict(self, state: dict):
        self.shadow.load_state_dict(state['shadow'])
        self.decay = state['decay']
        self.step_count = state['step_count']
