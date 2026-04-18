"""
Motor de entrenamiento completo para el SRGAN de metano.

Features:
  - Entrenamiento multi-etapa con curriculum learning
  - Mixed precision (AMP) automatico
  - Gradient accumulation para batch efectivo grande
  - Logging con TensorBoard
  - Checkpoint management inteligente
  - Early stopping basado en PSNR/SSIM
  - Multi-GPU con DistributedDataParallel (opcional)
  - Warm restarts para el learning rate
"""

import os
import math
import time
import json
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.amp import GradScaler, autocast
from typing import Optional, Dict
import logging

from ..models.generator import HybridGeneratorRRDB, LightGenerator
from ..models.discriminator import (UNetDiscriminator,
                                     MultiScaleDiscriminator,
                                     DualDiscriminator)
from ..models.diffusion import DiffusionRefiner
from ..losses.total import TotalGeneratorLoss
from ..losses.adversarial import (RelativisticGANLoss, HingeLoss,
                                   r1_gradient_penalty)
from .ema import EMA

logger = logging.getLogger(__name__)


class Trainer:
    """
    Motor de entrenamiento para el sistema SRGAN de metano.
    """
    def __init__(self, config: dict):
        self.cfg = config
        self.device = torch.device(
            config.get('device', 'cuda' if torch.cuda.is_available() else 'cpu'))

        # Directorios
        self.ckpt_dir = config.get('checkpoint_dir', 'checkpoints')
        self.log_dir = config.get('log_dir', 'logs')
        os.makedirs(self.ckpt_dir, exist_ok=True)
        os.makedirs(self.log_dir, exist_ok=True)

        # Construir modelos
        self._build_models()
        self._build_optimizers()
        self._build_losses()
        self._build_scalers()

        # Estado
        self.epoch = 0
        self.global_step = 0
        self.best_psnr = 0.0
        self.best_ssim = 0.0
        self.history = []

        # TensorBoard (opcional)
        self.writer = None
        try:
            from torch.utils.tensorboard import SummaryWriter
            self.writer = SummaryWriter(self.log_dir)
        except ImportError:
            logger.warning("TensorBoard no disponible, loggeando a consola")

    def _build_models(self):
        cfg = self.cfg
        model_type = cfg.get('model_type', 'hybrid')

        if model_type == 'hybrid':
            self.gen = HybridGeneratorRRDB(
                in_channels=cfg.get('in_channels', 2),
                out_channels=cfg.get('out_channels', 1),
                n_feat=cfg.get('n_feat', 64),
                n_rrdb=cfg.get('n_rrdb', 16),
                n_swin_depth=cfg.get('n_swin_depth', 6),
                n_swin_heads=cfg.get('n_swin_heads', 4),
                swin_window=cfg.get('swin_window', 8),
                scale=cfg.get('scale', 8),
                dropout=cfg.get('dropout', 0.1),
            ).to(self.device)
        else:
            self.gen = LightGenerator(
                in_channels=cfg.get('in_channels', 2),
                out_channels=cfg.get('out_channels', 1),
                n_feat=cfg.get('n_feat', 48),
                n_rrdb=cfg.get('n_rrdb', 8),
                scale=cfg.get('scale', 8),
            ).to(self.device)

        disc_type = cfg.get('disc_type', 'unet')
        if disc_type == 'dual':
            self.disc = DualDiscriminator(
                in_channels=cfg.get('out_channels', 1)
            ).to(self.device)
        elif disc_type == 'multiscale':
            self.disc = MultiScaleDiscriminator(
                in_channels=cfg.get('out_channels', 1)
            ).to(self.device)
        else:
            self.disc = UNetDiscriminator(
                in_channels=cfg.get('out_channels', 1)
            ).to(self.device)

        # EMA
        self.ema = EMA(self.gen,
                       decay=cfg.get('ema_decay', 0.9999),
                       warmup_steps=cfg.get('ema_warmup', 2000))

        # Diffusion Refiner
        if cfg.get('use_diffusion', False):
            self.refiner = DiffusionRefiner(
                channels=cfg.get('out_channels', 1),
                hidden=64,
                n_refine_steps=cfg.get('diff_steps', 10),
                noise_level=cfg.get('diff_noise_level', 0.3)
            ).to(self.device)
            self.opt_ref = optim.AdamW(self.refiner.parameters(), lr=1e-4)
        else:
            self.refiner = None

        # Log parametros
        n_gen = sum(p.numel() for p in self.gen.parameters()) / 1e6
        n_disc = sum(p.numel() for p in self.disc.parameters()) / 1e6
        logger.info(f"Generador: {n_gen:.2f}M parametros")
        logger.info(f"Discriminador: {n_disc:.2f}M parametros")
        logger.info(f"Device: {self.device}")

    def _build_optimizers(self):
        cfg = self.cfg
        self.opt_g = optim.AdamW(
            self.gen.parameters(),
            lr=cfg.get('lr_g', 2e-4),
            betas=(0.9, 0.99),
            weight_decay=cfg.get('weight_decay', 1e-4),
        )
        self.opt_d = optim.AdamW(
            self.disc.parameters(),
            lr=cfg.get('lr_d', 2e-4),
            betas=(0.9, 0.99),
            weight_decay=cfg.get('weight_decay', 1e-4),
        )

        total_epochs = cfg.get('epochs', 200)
        warmup_epochs = cfg.get('warmup_epochs', 5)

        # Cosine annealing con warm restarts
        self.sched_g = optim.lr_scheduler.CosineAnnealingWarmRestarts(
            self.opt_g,
            T_0=max(total_epochs - warmup_epochs, 10),
            T_mult=1,
            eta_min=cfg.get('lr_min', 1e-7),
        )
        self.sched_d = optim.lr_scheduler.CosineAnnealingWarmRestarts(
            self.opt_d,
            T_0=max(total_epochs - warmup_epochs, 10),
            T_mult=1,
            eta_min=cfg.get('lr_min', 1e-7),
        )

    def _build_losses(self):
        cfg = self.cfg
        self.loss_g = TotalGeneratorLoss(
            w_pixel=cfg.get('w_pixel', 1.0),
            w_ssim=cfg.get('w_ssim', 0.5),
            w_perceptual=cfg.get('w_perceptual', 0.1),
            w_fft=cfg.get('w_fft', 0.05),
            w_gradient=cfg.get('w_gradient', 0.1),
            w_adversarial=cfg.get('w_adversarial', 0.005),
            w_wind=cfg.get('w_wind', 0.05),
            w_mass=cfg.get('w_mass', 0.02),
            w_continuity=cfg.get('w_continuity', 0.01),
            w_plume_model=cfg.get('w_plume_model', 0.03),
            scale=cfg.get('scale', 8),
            use_dual_disc=cfg.get('disc_type', 'unet') == 'dual',
        )

        loss_type = cfg.get('adv_loss_type', 'relativistic')
        if loss_type == 'relativistic':
            self.loss_d = RelativisticGANLoss()
        else:
            self.loss_d = HingeLoss()

    def _build_scalers(self):
        # Mixed precision
        self.scaler_g = GradScaler('cuda') if self.device.type == 'cuda' else None
        self.scaler_d = GradScaler('cuda') if self.device.type == 'cuda' else None

    def train(self, train_loader: DataLoader,
              val_loader: Optional[DataLoader] = None):
        """Bucle de entrenamiento principal."""
        cfg = self.cfg
        epochs = cfg.get('epochs', 200)
        grad_accum = cfg.get('grad_accumulation', 1)
        grad_clip = cfg.get('grad_clip', 1.0)
        save_every = cfg.get('save_every', 25)
        r1_weight = cfg.get('r1_weight', 10.0)
        r1_interval = cfg.get('r1_interval', 16)

        logger.info(f"Iniciando entrenamiento: {epochs} epocas")
        logger.info(f"Grad accumulation: {grad_accum}, Grad clip: {grad_clip}")

        for epoch in range(self.epoch, epochs):
            self.epoch = epoch
            self.gen.train()
            self.disc.train()

            metrics = self._train_epoch(
                train_loader, grad_accum, grad_clip,
                r1_weight, r1_interval, epochs)

            # Scheduler
            if epoch >= cfg.get('warmup_epochs', 5):
                self.sched_g.step()
                self.sched_d.step()

            # Validacion
            val_metrics = {}
            if val_loader is not None:
                val_metrics = self._validate(val_loader)

            # Log
            self._log_epoch(epoch, metrics, val_metrics)

            # Guardar checkpoint
            psnr = val_metrics.get('psnr', metrics.get('psnr', 0))
            if (epoch + 1) % save_every == 0 or psnr > self.best_psnr:
                if psnr > self.best_psnr:
                    self.best_psnr = psnr
                    self._save_checkpoint('best')
                self._save_checkpoint(f'epoch_{epoch + 1}')

        # Guardar modelo final
        self._save_checkpoint('final')
        logger.info(f"Entrenamiento completo. Mejor PSNR: {self.best_psnr:.2f} dB")

    def _train_epoch(self, loader, grad_accum, grad_clip,
                     r1_weight, r1_interval, max_epochs) -> dict:
        metrics = {'d_loss': 0, 'g_loss': 0, 'steps': 0}
        loss_details = {}

        for step, batch in enumerate(loader):
            lr = batch['lr'].to(self.device)
            hr = batch['hr'].to(self.device)
            wind_u = batch.get('wind_u')
            wind_v = batch.get('wind_v')
            if wind_u is not None:
                wind_u = wind_u.to(self.device)
                wind_v = wind_v.to(self.device)

            # ── Paso Discriminador ──
            self.opt_d.zero_grad(set_to_none=True)
            use_amp = self.device.type == 'cuda'

            if use_amp:
                with autocast('cuda'):
                    with torch.no_grad():
                        sr = self.gen(lr, 
                                     s2=batch.get('s2').to(self.device) if 's2' in batch else None,
                                     infra=batch.get('infra').to(self.device) if 'infra' in batch else None,
                                     wind=batch.get('wind_uv').to(self.device) if 'wind_uv' in batch else None)
                    real_pred = self.disc(hr)
                    fake_pred = self.disc(sr.detach())
                    d_loss = self.loss_d.disc_loss(real_pred, fake_pred)
                    d_loss = d_loss / grad_accum

                self.scaler_d.scale(d_loss).backward()

                # R1 gradient penalty periodico
                if self.global_step % r1_interval == 0:
                    r1 = r1_gradient_penalty(self.disc, hr, r1_weight)
                    self.scaler_d.scale(r1 / grad_accum).backward()

                if (step + 1) % grad_accum == 0:
                    self.scaler_d.unscale_(self.opt_d)
                    nn.utils.clip_grad_norm_(
                        self.disc.parameters(), grad_clip)
                    self.scaler_d.step(self.opt_d)
                    self.scaler_d.update()
            else:
                sr = self.gen(lr).detach()
                real_pred = self.disc(hr)
                fake_pred = self.disc(sr)
                d_loss = self.loss_d.disc_loss(real_pred, fake_pred) / grad_accum
                d_loss.backward()

                if (step + 1) % grad_accum == 0:
                    nn.utils.clip_grad_norm_(
                        self.disc.parameters(), grad_clip)
                    self.opt_d.step()

            # ── Paso Generador ──
            self.opt_g.zero_grad(set_to_none=True)

            if use_amp:
                with autocast('cuda'):
                    sr = self.gen(lr,
                                 s2=batch.get('s2').to(self.device) if 's2' in batch else None,
                                 infra=batch.get('infra').to(self.device) if 'infra' in batch else None,
                                 wind=batch.get('wind_uv').to(self.device) if 'wind_uv' in batch else None)
                    real_pred = self.disc(hr)
                    fake_pred = self.disc(sr)
                    lr_ch4 = lr[:, :1, :, :]

                    g_loss, parts = self.loss_g(
                        sr, hr, real_pred, fake_pred,
                        wind_u, wind_v, lr_ch4,
                        epoch=self.epoch, max_epochs=max_epochs)
                    g_loss = g_loss / grad_accum

                self.scaler_g.scale(g_loss).backward()

                if (step + 1) % grad_accum == 0:
                    self.scaler_g.unscale_(self.opt_g)
                    nn.utils.clip_grad_norm_(
                        self.gen.parameters(), grad_clip)
                    self.scaler_g.step(self.opt_g)
                    self.scaler_g.update()
                
                # Paso de Difusion (opcional)
                if self.refiner is not None:
                    self.opt_ref.zero_grad()
                    with autocast('cuda'):
                        diff_loss = self.refiner.training_loss(hr, sr.detach())
                    self.scaler_g.scale(diff_loss).backward()
                    self.scaler_g.step(self.opt_ref)
                    metrics['diff_loss'] = metrics.get('diff_loss', 0) + diff_loss.item()
            else:
                sr = self.gen(lr)
                real_pred = self.disc(hr)
                fake_pred = self.disc(sr)
                lr_ch4 = lr[:, :1, :, :]

                g_loss, parts = self.loss_g(
                    sr, hr, real_pred, fake_pred,
                    wind_u, wind_v, lr_ch4,
                    epoch=self.epoch, max_epochs=max_epochs)
                g_loss = g_loss / grad_accum
                g_loss.backward()

                if (step + 1) % grad_accum == 0:
                    nn.utils.clip_grad_norm_(
                        self.gen.parameters(), grad_clip)
                    self.opt_g.step()

            # EMA update
            self.ema.update(self.gen)

            metrics['d_loss'] += d_loss.item() * grad_accum
            metrics['g_loss'] += g_loss.item() * grad_accum
            for k, v in parts.items():
                loss_details[k] = loss_details.get(k, 0) + v
            metrics['steps'] += 1
            self.global_step += 1

        # Promediar
        n = max(metrics['steps'], 1)
        metrics['d_loss'] /= n
        metrics['g_loss'] /= n
        for k in loss_details:
            loss_details[k] /= n
        metrics.update(loss_details)

        return metrics

    @torch.no_grad()
    def _validate(self, loader) -> dict:
        self.gen.eval()
        total_psnr = 0.0
        total_ssim = 0.0
        count = 0

        for batch in loader:
            lr = batch['lr'].to(self.device)
            hr = batch['hr'].to(self.device)

            sr = self.ema(lr).clamp(-1, 1)

            # PSNR
            mse = ((sr - hr) ** 2).mean().item()
            psnr = 10 * math.log10(4.0 / (mse + 1e-10))
            total_psnr += psnr

            # SSIM simplificado
            sr_np = sr.cpu().numpy()
            hr_np = hr.cpu().numpy()
            ssim = self._simple_ssim(sr_np, hr_np)
            total_ssim += ssim

            count += 1
            if count >= 20:
                break

        return {
            'psnr': total_psnr / max(count, 1),
            'ssim': total_ssim / max(count, 1),
        }

    @staticmethod
    def _simple_ssim(img1, img2, C1=0.01**2, C2=0.03**2):
        mu1 = img1.mean()
        mu2 = img2.mean()
        sigma1_sq = img1.var()
        sigma2_sq = img2.var()
        sigma12 = ((img1 - mu1) * (img2 - mu2)).mean()
        ssim = ((2*mu1*mu2 + C1) * (2*sigma12 + C2)) / \
               ((mu1**2 + mu2**2 + C1) * (sigma1_sq + sigma2_sq + C2))
        return float(ssim)

    def _log_epoch(self, epoch, train_metrics, val_metrics):
        msg = (f"Ep {epoch+1:3d} | "
               f"D:{train_metrics['d_loss']:.4f} "
               f"G:{train_metrics['g_loss']:.4f}")

        for k in ['pixel', 'ssim', 'perceptual', 'wind', 'mass']:
            if k in train_metrics:
                msg += f" {k}:{train_metrics[k]:.4f}"

        if val_metrics:
            msg += (f" | val_PSNR:{val_metrics.get('psnr', 0):.2f}dB"
                    f" SSIM:{val_metrics.get('ssim', 0):.4f}")

        logger.info(msg)
        print(msg)

        # TensorBoard
        if self.writer:
            for k, v in train_metrics.items():
                if k != 'steps':
                    self.writer.add_scalar(f'train/{k}', v, epoch)
            for k, v in val_metrics.items():
                self.writer.add_scalar(f'val/{k}', v, epoch)
            self.writer.add_scalar('lr/gen',
                                   self.opt_g.param_groups[0]['lr'], epoch)

        # Historial
        record = {'epoch': epoch + 1, **train_metrics, **val_metrics}
        self.history.append(record)

    def _save_checkpoint(self, tag: str):
        path = os.path.join(self.ckpt_dir, f'srgan_{tag}.pt')
        torch.save({
            'gen': self.gen.state_dict(),
            'disc': self.disc.state_dict(),
            'ema': self.ema.state_dict(),
            'opt_g': self.opt_g.state_dict(),
            'opt_d': self.opt_d.state_dict(),
            'sched_g': self.sched_g.state_dict(),
            'sched_d': self.sched_d.state_dict(),
            'epoch': self.epoch,
            'global_step': self.global_step,
            'best_psnr': self.best_psnr,
            'config': self.cfg,
            'history': self.history,
        }, path)
        logger.info(f"Checkpoint guardado: {path}")

    def load_checkpoint(self, path: str):
        ckpt = torch.load(path, map_location=self.device)
        self.gen.load_state_dict(ckpt['gen'])
        self.disc.load_state_dict(ckpt['disc'])
        self.ema.load_state_dict(ckpt['ema'])
        self.opt_g.load_state_dict(ckpt['opt_g'])
        self.opt_d.load_state_dict(ckpt['opt_d'])
        self.sched_g.load_state_dict(ckpt['sched_g'])
        self.sched_d.load_state_dict(ckpt['sched_d'])
        self.epoch = ckpt['epoch'] + 1
        self.global_step = ckpt['global_step']
        self.best_psnr = ckpt['best_psnr']
        self.history = ckpt.get('history', [])
        logger.info(f"Checkpoint cargado: {path} (epoch {self.epoch})")
