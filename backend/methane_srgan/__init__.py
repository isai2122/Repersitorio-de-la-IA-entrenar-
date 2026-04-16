"""
Methane SRGAN Elite — Sistema de Super-Resolucion para Deteccion de Metano.

Arquitectura hibrida CNN-Transformer que supera al estado del arte:
  - Generador: RRDB + Swin Transformer (local + global)
  - Discriminador: U-Net + Multi-Scale (per-pixel + multi-resolucion)
  - Perdidas: Pixel + Perceptual + FFT + SSIM + GAN + Fisica
  - Inferencia: TTA + MC-Dropout + Tile-based

Uso rapido:
    from methane_srgan.config import get_config
    from methane_srgan.inference.detector import MethaneDetector

    detector = MethaneDetector('checkpoints/best.pt')
    report = detector.full_pipeline(ch4_data, qa_data, wind_u, wind_v)
"""

__version__ = '2.0.0'
__author__ = 'Methane Detection System'
