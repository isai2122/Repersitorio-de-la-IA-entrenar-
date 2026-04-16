#!/usr/bin/env python3
"""
Script principal de entrenamiento — Methane SRGAN Elite.

Uso:
  # Entrenamiento estandar
  python train.py --data data/magdalena_medio --preset standard

  # Google Colab (GPU T4 gratis)
  python train.py --data data/ --preset colab --epochs 100

  # GPU potente (A100, 4090)
  python train.py --data data/ --preset elite --batch 8

  # Resumir entrenamiento desde checkpoint
  python train.py --data data/ --resume checkpoints/srgan_epoch_50.pt
"""

import argparse
import os
import sys
import logging

# Agregar el directorio padre al path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
from torch.utils.data import DataLoader, random_split

from methane_srgan.config import get_config, save_config
from methane_srgan.data.dataset import MethaneSRDataset
from methane_srgan.training.trainer import Trainer


def main():
    parser = argparse.ArgumentParser(
        description='Entrenar SRGAN para deteccion de metano')

    parser.add_argument('--data', type=str, required=True,
                        help='Directorio con datos de entrenamiento')
    parser.add_argument('--preset', type=str, default='standard',
                        choices=['elite', 'standard', 'light', 'colab', 'kaggle'],
                        help='Preset de configuracion')
    parser.add_argument('--epochs', type=int, default=None,
                        help='Numero de epocas (override)')
    parser.add_argument('--batch', type=int, default=None,
                        help='Batch size (override)')
    parser.add_argument('--lr', type=float, default=None,
                        help='Learning rate (override)')
    parser.add_argument('--scale', type=int, default=8,
                        help='Factor de super-resolucion')
    parser.add_argument('--resume', type=str, default=None,
                        help='Path a checkpoint para resumir')
    parser.add_argument('--output', type=str, default='checkpoints',
                        help='Directorio de checkpoints')
    parser.add_argument('--device', type=str, default='auto',
                        help='Device: auto, cuda, cpu')

    args = parser.parse_args()

    # Configuracion
    overrides = {'data_dir': args.data, 'scale': args.scale,
                 'checkpoint_dir': args.output, 'device': args.device}
    if args.epochs:
        overrides['epochs'] = args.epochs
    if args.batch:
        overrides['batch_size'] = args.batch
    if args.lr:
        overrides['lr_g'] = args.lr
        overrides['lr_d'] = args.lr

    config = get_config(args.preset, **overrides)

    # Logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s [%(levelname)s] %(name)s: %(message)s',
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(os.path.join(config['checkpoint_dir'],
                                             'training.log')),
        ]
    )
    logger = logging.getLogger('train')

    # Imprimir config
    logger.info("=" * 60)
    logger.info("  METHANE SRGAN ELITE — ENTRENAMIENTO")
    logger.info("=" * 60)
    logger.info(f"Preset: {args.preset}")
    logger.info(f"Data: {args.data}")
    logger.info(f"Device: {config['device']}")
    logger.info(f"Scale: {config['scale']}x")
    logger.info(f"Model: {config['model_type']}")
    logger.info(f"Epochs: {config['epochs']}")
    logger.info(f"Batch: {config['batch_size']}")

    if config['device'] == 'cuda' and torch.cuda.is_available():
        logger.info(f"GPU: {torch.cuda.get_device_name(0)}")
        logger.info(f"VRAM: {torch.cuda.get_device_properties(0).total_mem / 1e9:.1f} GB")

    # Guardar config
    os.makedirs(config['checkpoint_dir'], exist_ok=True)
    save_config(config, os.path.join(config['checkpoint_dir'], 'config.json'))

    # Dataset
    logger.info("Cargando dataset...")
    try:
        full_dataset = MethaneSRDataset(
            args.data, scale=config['scale'],
            patch_size=config['patch_size'],
            augment=True, mode='train')
    except ValueError as e:
        logger.error(f"Error cargando datos: {e}")
        logger.info("Asegurate de tener archivos .npy en data/hr/ o data/lr/")
        logger.info("Ejecuta: python -m methane_srgan.data.download_sentinel --action guide")
        sys.exit(1)

    # Split train/val
    n_val = max(1, int(len(full_dataset) * 0.1))
    n_train = len(full_dataset) - n_val
    train_dataset, val_dataset = random_split(
        full_dataset, [n_train, n_val],
        generator=torch.Generator().manual_seed(42))

    train_loader = DataLoader(
        train_dataset,
        batch_size=config['batch_size'],
        shuffle=True,
        num_workers=config['num_workers'],
        pin_memory=config['pin_memory'],
        persistent_workers=True if config['num_workers'] > 0 else False,
        drop_last=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=0,
    )

    logger.info(f"Train: {n_train} samples, Val: {n_val} samples")

    # Trainer
    trainer = Trainer(config)

    # Resumir si hay checkpoint
    if args.resume:
        logger.info(f"Resumiendo desde: {args.resume}")
        trainer.load_checkpoint(args.resume)

    # Entrenar
    trainer.train(train_loader, val_loader)

    logger.info("Entrenamiento completado!")


if __name__ == '__main__':
    main()
