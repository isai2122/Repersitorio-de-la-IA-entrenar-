"""
Configuracion YAML del sistema SRGAN de metano.
"""

# ================================================================
#  Configuracion por defecto
# ================================================================
DEFAULT_CONFIG = {
    # ── Modelo ──
    'model_type': 'hybrid',          # 'hybrid' o 'light'
    'in_channels': 2,                # CH4 + QA
    'out_channels': 1,               # CH4 SR
    'n_feat': 64,                    # Features base del generador
    'n_rrdb': 16,                    # Numero de bloques RRDB
    'n_swin_depth': 6,               # Profundidad del Swin Transformer
    'n_swin_heads': 4,               # Cabezas de atencion
    'swin_window': 8,                # Tamano de ventana Swin
    'scale': 8,                      # Factor de super-resolucion (7km -> ~875m)
    'dropout': 0.1,                  # Dropout para MC-Dropout

    # ── Discriminador ──
    'disc_type': 'unet',             # 'unet', 'multiscale', 'dual'

    # ── Entrenamiento ──
    'epochs': 200,
    'batch_size': 4,                 # Ajustar segun VRAM
    'lr_g': 2e-4,                    # Learning rate generador
    'lr_d': 2e-4,                    # Learning rate discriminador
    'lr_min': 1e-7,                  # LR minimo para cosine annealing
    'weight_decay': 1e-4,
    'grad_clip': 1.0,
    'grad_accumulation': 1,          # Acumulacion de gradientes
    'warmup_epochs': 5,
    'ema_decay': 0.9999,
    'ema_warmup': 2000,

    # ── Pesos de perdidas ──
    'w_pixel': 1.0,                  # L1 pixel loss
    'w_ssim': 0.5,                   # SSIM loss
    'w_perceptual': 0.1,             # VGG perceptual loss
    'w_fft': 0.05,                   # Frequency domain loss
    'w_gradient': 0.1,               # Edge/gradient loss
    'w_adversarial': 0.005,          # GAN adversarial loss
    'w_wind': 0.05,                  # Wind physics loss
    'w_mass': 0.02,                  # Mass conservation loss
    'w_continuity': 0.01,            # Plume continuity loss
    'w_plume_model': 0.03,           # Gaussian plume model loss
    'adv_loss_type': 'relativistic', # 'relativistic' o 'hinge'
    'r1_weight': 10.0,               # R1 gradient penalty weight
    'r1_interval': 16,               # R1 cada N steps

    # ── Datos ──
    'data_dir': 'data',
    'patch_size': 64,                # Tamano de patch para training
    'num_workers': 4,
    'pin_memory': True,

    # ── Inferencia ──
    'n_mc_samples': 20,              # MC-Dropout samples
    'use_tta': True,                 # Test-Time Augmentation
    'tile_size': 0,                  # 0 = no tiling, >0 = tile size
    'detection_sigma': 3.0,          # Threshold para hotspots
    'pixel_size_m': 875.0,           # Tamano pixel SR en metros

    # ── Directorios ──
    'checkpoint_dir': 'checkpoints',
    'log_dir': 'logs',
    'output_dir': 'output',

    # ── Hardware ──
    'device': 'auto',                # 'auto', 'cuda', 'cpu'
    'save_every': 25,

    # ── Fusion Multi-Fuente ──
    'use_fusion': False,             # Activar modulo de fusion
    'use_s2': True,                  # Usar Sentinel-2 RGB/NIR
    'use_infra': True,               # Usar mapas de infraestructura
    'use_wind': True,                # Usar campo de viento en fusion
    'aux_dim': 32,                   # Dimension de features auxiliares

    # ── Refinamiento por Difusion ──
    'use_diffusion': False,          # Activar refinamiento por difusion
    'diff_steps': 10,                # Pasos de denoising
    'diff_noise_level': 0.3,         # Nivel de ruido inicial (0-1)
    'w_diffusion': 0.1,              # Peso de la perdida de difusion
}


# ================================================================
#  Configuraciones presets
# ================================================================
PRESETS = {
    # Para GPUs potentes (A100, 3090, 4090) — 24GB+
    'elite': {
        'model_type': 'hybrid',
        'n_feat': 96,
        'n_rrdb': 23,
        'n_swin_depth': 8,
        'n_swin_heads': 6,
        'batch_size': 8,
        'epochs': 300,
        'disc_type': 'dual',
    },

    # Para GPUs medias (3060, 3070, 4060) — 8-12GB
    'standard': {
        'model_type': 'hybrid',
        'n_feat': 64,
        'n_rrdb': 16,
        'n_swin_depth': 6,
        'n_swin_heads': 4,
        'batch_size': 4,
        'epochs': 200,
        'disc_type': 'unet',
    },

    # Para GPUs basicas (T4, 2060) — 4-8GB
    'light': {
        'model_type': 'light',
        'n_feat': 48,
        'n_rrdb': 8,
        'batch_size': 2,
        'epochs': 150,
        'disc_type': 'multiscale',
    },

    # Para Google Colab (T4 gratis)
    'colab': {
        'model_type': 'hybrid',
        'n_feat': 64,
        'n_rrdb': 12,
        'n_swin_depth': 4,
        'n_swin_heads': 4,
        'batch_size': 2,
        'grad_accumulation': 4,
        'epochs': 100,
        'disc_type': 'unet',
    },

    # Para Kaggle (P100)
    'kaggle': {
        'model_type': 'hybrid',
        'n_feat': 64,
        'n_rrdb': 16,
        'n_swin_depth': 6,
        'n_swin_heads': 4,
        'batch_size': 4,
        'epochs': 200,
        'disc_type': 'unet',
    },
}


def get_config(preset: str = 'standard', **overrides) -> dict:
    """
    Obtener configuracion con preset y overrides opcionales.

    Uso:
        cfg = get_config('colab', epochs=50, batch_size=1)
    """
    config = dict(DEFAULT_CONFIG)

    if preset in PRESETS:
        config.update(PRESETS[preset])

    config.update(overrides)

    # Auto-detect device
    if config['device'] == 'auto':
        import torch
        config['device'] = 'cuda' if torch.cuda.is_available() else 'cpu'

    return config


def save_config(config: dict, path: str):
    """Guardar configuracion como YAML."""
    try:
        import yaml
        with open(path, 'w') as f:
            yaml.dump(config, f, default_flow_style=False, sort_keys=False)
    except ImportError:
        import json
        with open(path, 'w') as f:
            json.dump(config, f, indent=2)


def load_config(path: str) -> dict:
    """Cargar configuracion desde YAML o JSON."""
    try:
        import yaml
        with open(path, 'r') as f:
            return yaml.safe_load(f)
    except ImportError:
        import json
        with open(path, 'r') as f:
            return json.load(f)
