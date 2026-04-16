"""
Data Augmentation avanzado y fisicamente coherente.

A diferencia del augmentation generico (flip, rotate), estas
transformaciones respetan la FISICA de la pluma de gas:

1. Wind-Consistent Rotation: rotar pluma Y viento juntos
2. Concentration Scaling: escalar concentracion de forma realista
3. Plume Injection: inyectar plumas sinteticas en escenas limpias
4. Atmospheric Perturbation: simular condiciones atmosfericas
5. Sensor Noise: simular degradacion del sensor Sentinel-5P
6. CutMix adaptado para plumas de gas
"""

import numpy as np
import torch
from typing import Dict, Optional, Tuple
import math


class PhysicsAwareAugmentation:
    """
    Suite de augmentation fisicamente coherente.
    Cada transformacion mantiene la consistencia fisica.
    """
    def __init__(self, scale: int = 8, p_each: float = 0.3):
        self.scale = scale
        self.p = p_each

    def __call__(self, sample: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        """
        Aplica augmentations al sample del dataset.
        sample debe tener: 'lr', 'hr', opcionalmente 'wind_u', 'wind_v'
        """
        if np.random.random() < self.p:
            sample = self.wind_consistent_rotation(sample)

        if np.random.random() < self.p:
            sample = self.concentration_scaling(sample)

        if np.random.random() < self.p:
            sample = self.atmospheric_perturbation(sample)

        if np.random.random() < self.p:
            sample = self.sensor_noise(sample)

        if np.random.random() < self.p * 0.5:
            sample = self.plume_injection(sample)

        return sample

    def wind_consistent_rotation(self, sample: Dict) -> Dict:
        """
        Rota la escena Y el campo de viento de forma coherente.
        Angulo: multiplos de 90 grados (para mantener grilla).
        """
        k = np.random.choice([1, 2, 3])  # 90, 180, 270 grados
        angle_rad = k * np.pi / 2

        for key in ['lr', 'hr']:
            if key in sample and sample[key] is not None:
                sample[key] = np.rot90(sample[key], k, axes=(-2, -1)).copy()

        # Rotar viento
        if 'wind_u' in sample and sample['wind_u'] is not None:
            wu = sample['wind_u'].copy()
            wv = sample['wind_v'].copy()
            cos_a = np.cos(angle_rad)
            sin_a = np.sin(angle_rad)
            sample['wind_u'] = (cos_a * wu - sin_a * wv)
            sample['wind_v'] = (sin_a * wu + cos_a * wv)
            sample['wind_u'] = np.rot90(sample['wind_u'], k, axes=(-2, -1)).copy()
            sample['wind_v'] = np.rot90(sample['wind_v'], k, axes=(-2, -1)).copy()

        return sample

    def concentration_scaling(self, sample: Dict) -> Dict:
        """
        Escala la concentracion de CH4 de forma realista.
        Simula emisiones mas fuertes o mas debiles.
        Factor: 0.5x a 2.0x sobre el EXCESO (no el fondo).
        """
        factor = np.random.uniform(0.5, 2.0)

        for key in ['lr', 'hr']:
            if key in sample and sample[key] is not None:
                data = sample[key]
                ch4 = data[0:1] if data.ndim == 3 else data

                # Separar fondo de exceso
                background = np.median(ch4)
                excess = ch4 - background
                # Escalar solo el exceso
                ch4_new = background + excess * factor

                if data.ndim == 3:
                    sample[key][0:1] = ch4_new
                else:
                    sample[key] = ch4_new

        return sample

    def atmospheric_perturbation(self, sample: Dict) -> Dict:
        """
        Simula perturbaciones atmosfericas:
        - Variacion en el aerosol optical depth
        - Columna de vapor de agua variable
        - Efecto: multiplicador aleatorio suave espacialmente
        """
        for key in ['lr', 'hr']:
            if key in sample and sample[key] is not None:
                data = sample[key]
                H, W = data.shape[-2:]

                # Generar campo de perturbacion suave
                # Baja frecuencia: representando variacion atmosferica
                from scipy.ndimage import gaussian_filter
                noise = np.random.randn(H, W) * 0.1
                smooth_noise = gaussian_filter(noise, sigma=max(H // 4, 2))

                # Multiplicador: centrado en 1.0
                multiplier = 1.0 + smooth_noise

                if data.ndim == 3:
                    sample[key][0:1] *= multiplier[np.newaxis, ...]
                else:
                    sample[key] *= multiplier

        return sample

    def sensor_noise(self, sample: Dict) -> Dict:
        """
        Simula ruido del sensor Sentinel-5P TROPOMI.
        - Ruido Gaussiano dependiente de la senal
        - Pixeles defectuosos aleatorios
        - Striping (artefacto comun en sensores push-broom)
        """
        if 'lr' in sample and sample['lr'] is not None:
            data = sample['lr']
            H, W = data.shape[-2:]

            # Ruido dependiente de senal (shot noise)
            signal_std = np.abs(data[0:1]).clip(min=1e-8)
            noise_std = signal_std * np.random.uniform(0.01, 0.05)
            noise = np.random.randn(*data[0:1].shape) * noise_std
            data[0:1] += noise

            # Pixeles defectuosos (< 1%)
            if np.random.random() < 0.5:
                n_bad = max(1, int(0.005 * H * W))
                bad_y = np.random.randint(0, H, n_bad)
                bad_x = np.random.randint(0, W, n_bad)
                data[0, bad_y, bad_x] = np.nan

                # Rellenar NaN con media local
                from scipy.ndimage import uniform_filter
                mean_val = uniform_filter(
                    np.nan_to_num(data[0], nan=np.nanmean(data[0])), 3)
                mask = np.isnan(data[0])
                data[0][mask] = mean_val[mask]

            # Striping sutil
            if np.random.random() < 0.3:
                stripe = np.random.randn(1, W) * 0.01 * data[0:1].std()
                data[0:1] += stripe

            sample['lr'] = data

        return sample

    def plume_injection(self, sample: Dict) -> Dict:
        """
        Inyecta una pluma sintetica Gaussiana en la escena.
        Util para aumentar la diversidad de plumas en el dataset.
        La pluma sigue modelo Pasquill-Gifford.
        """
        if 'hr' in sample and sample['hr'] is not None:
            hr = sample['hr']
            C, H, W = hr.shape if hr.ndim == 3 else (1, *hr.shape)
            if hr.ndim == 2:
                hr = hr[np.newaxis, ...]

            # Parametros aleatorios de la pluma
            src_y = np.random.randint(H // 4, 3 * H // 4)
            src_x = np.random.randint(W // 4, 3 * W // 4)
            angle = np.random.uniform(0, 2 * np.pi)
            intensity = np.random.uniform(0.1, 0.5) * hr[0].std()
            sigma_cross = np.random.uniform(2, 8)

            # Generar pluma Gaussiana orientada
            yy, xx = np.meshgrid(np.arange(H), np.arange(W), indexing='ij')
            dx = xx - src_x
            dy = yy - src_y
            # Rotacion al frame del viento
            x_down = dx * np.cos(angle) + dy * np.sin(angle)
            y_cross = -dx * np.sin(angle) + dy * np.cos(angle)
            # Solo downwind
            downwind_mask = x_down > 0
            # Sigma aumenta con distancia (dispersion)
            sigma_y = sigma_cross * (1 + 0.1 * np.abs(x_down))

            plume = np.exp(-0.5 * (y_cross ** 2) / (sigma_y ** 2 + 1e-6))
            plume *= downwind_mask
            plume *= intensity / (plume.max() + 1e-8) * intensity

            hr[0] += plume
            sample['hr'] = hr

        return sample

    def cutmix_plume(self, sample1: Dict, sample2: Dict) -> Dict:
        """
        CutMix adaptado para plumas de gas.
        Corta la region de pluma de sample2 y la pega en sample1.
        """
        if 'hr' not in sample1 or 'hr' not in sample2:
            return sample1

        hr1 = sample1['hr'].copy()
        hr2 = sample2['hr'].copy()
        H, W = hr1.shape[-2:]

        # Encontrar region de pluma en sample2
        ch4_2 = hr2[0] if hr2.ndim == 3 else hr2
        threshold = ch4_2.mean() + 2 * ch4_2.std()
        plume_mask = ch4_2 > threshold

        if plume_mask.any():
            # Copiar region de pluma
            if hr1.ndim == 3:
                hr1[0][plume_mask] = ch4_2[plume_mask]
            else:
                hr1[plume_mask] = ch4_2[plume_mask]

        sample1['hr'] = hr1
        return sample1


class RandomDegradation:
    """
    Pipeline de degradacion realista para generar pares LR-HR.
    Simula la cadena de degradacion completa del sensor Sentinel-5P.
    """
    def __init__(self, scale: int = 8):
        self.scale = scale

    def __call__(self, hr: np.ndarray) -> np.ndarray:
        """
        hr: [C, H, W] imagen HR
        Returns: [C+1, H//scale, W//scale] imagen LR (CH4 + QA)
        """
        from scipy.ndimage import gaussian_filter

        C, H, W = hr.shape if hr.ndim == 3 else (1, *hr.shape)
        if hr.ndim == 2:
            hr = hr[np.newaxis, ...]

        h_lr = max(H // self.scale, 1)
        w_lr = max(W // self.scale, 1)

        lr_channels = []
        for c in range(min(C, 1)):
            ch = hr[c].copy()

            # 1. PSF blur (Point Spread Function del sensor)
            psf_sigma = self.scale / 3.0 + np.random.uniform(-0.5, 0.5)
            ch = gaussian_filter(ch, sigma=max(psf_sigma, 0.5))

            # 2. Downsample (simula resolucion del sensor)
            ch = ch[::self.scale, ::self.scale]

            # 3. Ruido del detector
            noise_level = np.random.uniform(0.01, 0.04) * ch.std()
            ch += np.random.randn(*ch.shape) * noise_level

            # 4. Cuantizacion (precision finita del ADC)
            n_bits = np.random.choice([12, 14, 16])
            ch_range = ch.max() - ch.min()
            if ch_range > 1e-8:
                levels = 2 ** n_bits
                ch = np.round((ch - ch.min()) / ch_range * levels) / levels * ch_range + ch.min()

            lr_channels.append(ch)

        lr = np.stack(lr_channels, axis=0)

        # Agregar canal QA
        qa = np.ones((1, h_lr, w_lr), dtype=np.float32)
        qa *= np.random.uniform(0.6, 1.0)
        # Simular pixeles de mala calidad
        if np.random.random() < 0.3:
            n_bad = int(0.1 * h_lr * w_lr)
            bad_y = np.random.randint(0, h_lr, n_bad)
            bad_x = np.random.randint(0, w_lr, n_bad)
            qa[0, bad_y, bad_x] = np.random.uniform(0, 0.3)

        lr = np.concatenate([lr, qa], axis=0).astype(np.float32)
        return lr
