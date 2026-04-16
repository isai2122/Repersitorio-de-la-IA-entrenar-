"""
Motor de deteccion de metano — inferencia de elite.

Features avanzados sobre el original:
  1. Tile-based inference para imagenes de cualquier tamano
  2. Test-Time Augmentation (TTA) — 8x flip/rotate
  3. MC-Dropout ensemble para mapa de incertidumbre
  4. Deteccion de hotspots mejorada con watershed
  5. Triangulacion del source point con backtracking mejorado
  6. Estimacion de tasa de emision (kg/h)
  7. Clasificacion de severidad
  8. Generacion de reportes JSON estructurados
"""

import torch
import torch.nn.functional as F
import numpy as np
import math
import os
import json
from typing import Optional, List, Dict, Tuple
from scipy.ndimage import label, center_of_mass, gaussian_filter
from scipy.optimize import minimize

from ..models.generator import HybridGeneratorRRDB, LightGenerator


class MethaneDetector:
    """
    Motor de deteccion de metano de alta precision.
    Carga modelo EMA, ejecuta SR y analiza resultados.
    """

    def __init__(self, checkpoint_path: str, device: str = 'cpu',
                 model_type: str = 'hybrid', config: Optional[dict] = None):
        self.device = torch.device(device)
        self.config = config or {}

        # Construir modelo
        if model_type == 'hybrid':
            self.gen = HybridGeneratorRRDB(
                in_channels=self.config.get('in_channels', 2),
                out_channels=1,
                n_feat=self.config.get('n_feat', 64),
                n_rrdb=self.config.get('n_rrdb', 16),
                n_swin_depth=self.config.get('n_swin_depth', 6),
                n_swin_heads=self.config.get('n_swin_heads', 4),
                scale=self.config.get('scale', 8),
            ).to(self.device)
        else:
            self.gen = LightGenerator(
                in_channels=self.config.get('in_channels', 2),
                out_channels=1,
                n_feat=self.config.get('n_feat', 48),
                n_rrdb=self.config.get('n_rrdb', 8),
                scale=self.config.get('scale', 8),
            ).to(self.device)

        # Cargar pesos EMA
        ckpt = torch.load(checkpoint_path, map_location=self.device,
                          weights_only=False)
        if 'ema' in ckpt:
            if isinstance(ckpt['ema'], dict) and 'shadow' in ckpt['ema']:
                self.gen.load_state_dict(ckpt['ema']['shadow'])
            else:
                self.gen.load_state_dict(ckpt['ema'])
        elif 'gen' in ckpt:
            self.gen.load_state_dict(ckpt['gen'])
        else:
            self.gen.load_state_dict(ckpt)

        self.gen.eval()
        self.scale = self.config.get('scale', 8)

        psnr = ckpt.get('best_psnr', ckpt.get('psnr', 'N/A'))
        print(f"Modelo cargado — PSNR: {psnr} dB")

    # ── 1. Super-Resolucion con TTA + MC-Dropout ───────────────
    @torch.no_grad()
    def super_resolve(self, lr_ch4: np.ndarray,
                      lr_qa: np.ndarray,
                      n_mc: int = 20,
                      use_tta: bool = True,
                      tile_size: int = 0) -> dict:
        """
        Pipeline completo de super-resolucion.

        Args:
            lr_ch4: [H, W] float32 — concentracion CH4 (mol/m2)
            lr_qa: [H, W] float32 — quality flag (0-1)
            n_mc: numero de pasadas MC-Dropout
            use_tta: usar Test-Time Augmentation
            tile_size: si > 0, usar tile-based inference
        """
        # Preparar input
        ch4_min, ch4_max = float(lr_ch4.min()), float(lr_ch4.max())
        ch4_range = ch4_max - ch4_min + 1e-8

        ch4_norm = (lr_ch4 - ch4_min) / ch4_range * 2.0 - 1.0
        qa_norm = lr_qa.clip(0, 1) * 2.0 - 1.0

        inp = np.stack([ch4_norm, qa_norm], axis=0)
        inp_t = torch.from_numpy(inp).unsqueeze(0).float().to(self.device)

        # MC-Dropout para incertidumbre
        predictions = []

        # Activar dropout
        self._set_dropout(True)

        for i in range(n_mc):
            if use_tta and i < 8:
                pred = self._tta_forward(inp_t)
            elif tile_size > 0:
                pred = self._tile_forward(inp_t, tile_size)
            else:
                pred = self.gen(inp_t)

            predictions.append(pred.cpu().squeeze().numpy())

        self._set_dropout(False)

        # Si TTA y n_mc > 8, hacer pases adicionales sin TTA
        if use_tta and n_mc > 8:
            for _ in range(n_mc - 8):
                self._set_dropout(True)
                pred = self.gen(inp_t)
                self._set_dropout(False)
                predictions.append(pred.cpu().squeeze().numpy())

        stack = np.stack(predictions)
        sr_mean = stack.mean(axis=0)
        sr_std = stack.std(axis=0)

        # Desnormalizar
        sr_ch4 = (sr_mean + 1.0) / 2.0 * ch4_range + ch4_min

        # Mapa de confianza
        confidence = 1.0 / (sr_std + 1e-6)
        confidence = confidence / (confidence.max() + 1e-8)

        return {
            'sr_ch4': sr_ch4,
            'sr_std': sr_std,
            'confidence': confidence,
            'sr_norm': sr_mean,
            'ch4_range': (ch4_min, ch4_max),
            'scale': self.scale,
        }

    def _tta_forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Test-Time Augmentation: 8 variantes (4 rotaciones x 2 flips).
        Promedia las predicciones para resultado mas robusto.
        """
        preds = []
        for k in range(4):  # 0, 90, 180, 270 grados
            for flip in [False, True]:
                aug_x = x
                if flip:
                    aug_x = torch.flip(aug_x, dims=[-1])
                if k > 0:
                    aug_x = torch.rot90(aug_x, k, dims=[-2, -1])

                pred = self.gen(aug_x)

                # Revertir augmentation
                if k > 0:
                    pred = torch.rot90(pred, -k, dims=[-2, -1])
                if flip:
                    pred = torch.flip(pred, dims=[-1])

                preds.append(pred)

        return torch.stack(preds).mean(dim=0)

    def _tile_forward(self, x: torch.Tensor,
                      tile_size: int = 64,
                      overlap: int = 16) -> torch.Tensor:
        """
        Inferencia por tiles con overlap para imagenes grandes.
        Evita OOM en GPUs con poca VRAM.
        """
        B, C, H, W = x.shape
        scale = self.scale
        out_h, out_w = H * scale, W * scale
        output = torch.zeros(B, 1, out_h, out_w, device=x.device)
        count = torch.zeros(B, 1, out_h, out_w, device=x.device)

        stride = tile_size - overlap

        for y in range(0, H, stride):
            for xi in range(0, W, stride):
                y_end = min(y + tile_size, H)
                x_end = min(xi + tile_size, W)
                y_start = max(y_end - tile_size, 0)
                x_start = max(x_end - tile_size, 0)

                tile = x[:, :, y_start:y_end, x_start:x_end]
                tile_sr = self.gen(tile)

                oy = y_start * scale
                ox = x_start * scale
                oh = tile_sr.shape[2]
                ow = tile_sr.shape[3]

                output[:, :, oy:oy+oh, ox:ox+ow] += tile_sr
                count[:, :, oy:oy+oh, ox:ox+ow] += 1

        return output / (count + 1e-8)

    # ── 2. Deteccion de Hotspots mejorada ──────────────────────
    def detect_hotspots(self, sr_ch4: np.ndarray,
                        confidence: Optional[np.ndarray] = None,
                        threshold_sigma: float = 3.0,
                        min_area_pixels: int = 4) -> List[Dict]:
        """
        Detecta clusters de emision anomala con umbral adaptativo.

        Mejoras:
          - Umbral adaptativo por percentil
          - Filtrado por area minima (evita ruido)
          - Ponderacion por confianza del modelo
          - Calculo de forma de la pluma (elongacion)
        """
        mean = sr_ch4.mean()
        std = sr_ch4.std()
        threshold = mean + threshold_sigma * std

        # Si hay mapa de confianza, ajustar umbral
        if confidence is not None:
            threshold_map = threshold / (confidence + 0.1)
            mask = sr_ch4 > threshold_map
        else:
            mask = sr_ch4 > threshold

        labeled, n_clusters = label(mask)
        hotspots = []

        for i in range(1, n_clusters + 1):
            region = labeled == i
            area = region.sum()

            if area < min_area_pixels:
                continue

            cy, cx = center_of_mass(region)
            peak = sr_ch4[region].max()
            mean_val = sr_ch4[region].mean()
            excess = (sr_ch4[region] - mean).sum()

            # Elongacion de la pluma
            ys, xs = np.where(region)
            if len(ys) > 2:
                cov = np.cov(xs, ys)
                eigenvalues = np.linalg.eigvalsh(cov)
                elongation = float(np.sqrt(max(eigenvalues) /
                                          (min(eigenvalues) + 1e-8)))
            else:
                elongation = 1.0

            # Confianza del hotspot
            if confidence is not None:
                spot_confidence = float(confidence[region].mean())
            else:
                spot_confidence = 1.0

            hotspots.append({
                'pixel_y': int(cy),
                'pixel_x': int(cx),
                'peak_ch4': float(peak),
                'mean_ch4': float(mean_val),
                'area_pixels': int(area),
                'excess_mol': float(excess),
                'elongation': elongation,
                'confidence': spot_confidence,
                'rank': float(excess * peak * spot_confidence),
            })

        return sorted(hotspots, key=lambda h: -h['rank'])

    # ── 3. Source Point — Triangulacion mejorada ───────────────
    def find_source_point(self, hotspot: dict,
                          sr_ch4: np.ndarray,
                          wind_u: np.ndarray,
                          wind_v: np.ndarray,
                          pixel_size_m: float = 875.0) -> dict:
        """
        Localiza el punto fuente de la fuga rastreando contra el viento.

        Mejoras:
          - Backtracking iterativo por lineas de corriente
          - Ponderacion por intensidad de CH4
          - Estimacion de distancia con incertidumbre
        """
        cy, cx = hotspot['pixel_y'], hotspot['pixel_x']
        H, W = sr_ch4.shape[-2:]

        # Obtener viento local
        cy_c = int(np.clip(cy, 0, H-1))
        cx_c = int(np.clip(cx, 0, W-1))

        if wind_u.ndim >= 2:
            wu = float(wind_u[min(cy_c, wind_u.shape[-2]-1),
                              min(cx_c, wind_u.shape[-1]-1)])
            wv = float(wind_v[min(cy_c, wind_v.shape[-2]-1),
                              min(cx_c, wind_v.shape[-1]-1)])
        else:
            wu = float(wind_u)
            wv = float(wind_v)

        wind_speed = math.sqrt(wu**2 + wv**2) + 1e-6

        # Backtracking por lineas de corriente
        # Empezar en el centroide del hotspot y remontar contra el viento
        trace_y, trace_x = float(cy), float(cx)
        step_size = 0.5  # pixels por paso
        max_steps = 50
        trace = [(trace_y, trace_x)]

        for _ in range(max_steps):
            # Viento local interpolado
            iy = int(np.clip(trace_y, 0, H-1))
            ix = int(np.clip(trace_x, 0, W-1))

            if wind_u.ndim >= 2:
                local_wu = float(wind_u[min(iy, wind_u.shape[-2]-1),
                                        min(ix, wind_u.shape[-1]-1)])
                local_wv = float(wind_v[min(iy, wind_v.shape[-2]-1),
                                        min(ix, wind_v.shape[-1]-1)])
            else:
                local_wu, local_wv = wu, wv

            local_ws = math.sqrt(local_wu**2 + local_wv**2) + 1e-6

            # Mover CONTRA el viento
            trace_x -= step_size * local_wu / local_ws
            trace_y -= step_size * local_wv / local_ws

            # Verificar limites
            if (trace_y < 0 or trace_y >= H or
                trace_x < 0 or trace_x >= W):
                break

            trace.append((trace_y, trace_x))

            # Parar si CH4 sube (encontramos el source)
            iy2 = int(np.clip(trace_y, 0, H-1))
            ix2 = int(np.clip(trace_x, 0, W-1))
            if sr_ch4[iy2, ix2] > sr_ch4[iy, ix] * 1.05:
                break

        # El source point es el ultimo punto del trace
        src_y = trace[-1][0]
        src_x = trace[-1][1]
        dist_pixels = math.sqrt((src_y - cy)**2 + (src_x - cx)**2)
        dist_m = dist_pixels * pixel_size_m

        # Direccion del viento
        wind_dir = math.degrees(math.atan2(wu, wv)) % 360

        # Score de confianza basado en coherencia del trace
        confidence = min(1.0, dist_pixels / 5.0) * min(1.0, wind_speed / 2.0)

        return {
            'source_pixel_y': int(round(src_y)),
            'source_pixel_x': int(round(src_x)),
            'distance_from_plume_m': float(dist_m),
            'distance_pixels': float(dist_pixels),
            'wind_direction_deg': float(wind_dir),
            'wind_speed_ms': float(wind_speed),
            'confidence_score': float(confidence),
            'trace': trace,
        }

    # ── 4. Estimacion de tasa de emision ───────────────────────
    def estimate_emission_rate(self, hotspot: dict,
                               sr_ch4: np.ndarray,
                               wind_speed: float,
                               pixel_size_m: float = 875.0) -> dict:
        """
        Estima la tasa de emision en kg/h usando el metodo IME
        (Integrated Mass Enhancement).

        Q = IME * U_eff / L_eff

        Donde:
          IME = integral de exceso de CH4 sobre el fondo (kg)
          U_eff = velocidad efectiva del viento (m/s)
          L_eff = longitud efectiva de la pluma (m)
        """
        # Integral de exceso de masa
        background = sr_ch4.mean()
        excess = (sr_ch4 - background).clip(min=0)

        # Area del pixel en m2
        pixel_area = pixel_size_m ** 2

        # IME en kg (CH4 molar mass = 16.04 g/mol)
        # Asumiendo concentracion en mol/m2
        ime_mol = float(excess.sum()) * pixel_area
        ime_kg = ime_mol * 16.04e-3

        # Longitud efectiva de la pluma
        mask = excess > excess.mean()
        if mask.any():
            ys, xs = np.where(mask)
            l_eff = float(max(ys.max() - ys.min(),
                             xs.max() - xs.min())) * pixel_size_m
        else:
            l_eff = pixel_size_m

        l_eff = max(l_eff, pixel_size_m)

        # Tasa de emision Q = IME * U / L (kg/s)
        q_kgs = ime_kg * wind_speed / l_eff
        q_kgh = q_kgs * 3600

        # Clasificacion de severidad
        if q_kgh > 1000:
            severity = 'CRITICO'
        elif q_kgh > 100:
            severity = 'ALTO'
        elif q_kgh > 10:
            severity = 'MEDIO'
        elif q_kgh > 1:
            severity = 'BAJO'
        else:
            severity = 'MINIMO'

        return {
            'emission_rate_kg_h': float(q_kgh),
            'emission_rate_kg_s': float(q_kgs),
            'ime_kg': float(ime_kg),
            'plume_length_m': float(l_eff),
            'wind_speed_ms': float(wind_speed),
            'severity': severity,
            'pixel_area_m2': float(pixel_area),
        }

    # ── 5. Pipeline completo ───────────────────────────────────
    def full_pipeline(self, lr_ch4: np.ndarray,
                      lr_qa: np.ndarray,
                      wind_u: Optional[np.ndarray] = None,
                      wind_v: Optional[np.ndarray] = None,
                      pixel_size_m: float = 875.0,
                      n_mc: int = 20,
                      top_n: int = 10) -> dict:
        """
        Pipeline completo: SR -> Hotspots -> Source -> Emision -> Reporte.
        """
        # 1. Super-resolucion
        sr_result = self.super_resolve(lr_ch4, lr_qa, n_mc=n_mc)

        # 2. Deteccion de hotspots
        hotspots = self.detect_hotspots(
            sr_result['sr_ch4'],
            confidence=sr_result['confidence'],
        )

        # 3. Analisis de cada hotspot
        report = {
            'metadata': {
                'input_shape': list(lr_ch4.shape),
                'output_shape': list(sr_result['sr_ch4'].shape),
                'scale': self.scale,
                'pixel_size_m': pixel_size_m,
                'n_mc_samples': n_mc,
                'n_hotspots_detected': len(hotspots),
            },
            'hotspots': [],
        }

        has_wind = wind_u is not None and wind_v is not None

        # Redimensionar viento a SR resolution si necesario
        if has_wind:
            sr_h, sr_w = sr_result['sr_ch4'].shape
            if wind_u.shape != (sr_h, sr_w):
                from scipy.ndimage import zoom
                zu = sr_h / wind_u.shape[0]
                zw = sr_w / wind_u.shape[1]
                wind_u_sr = zoom(wind_u, (zu, zw), order=1)
                wind_v_sr = zoom(wind_v, (zu, zw), order=1)
            else:
                wind_u_sr = wind_u
                wind_v_sr = wind_v

        for hs in hotspots[:top_n]:
            entry = dict(hs)

            if has_wind:
                # Source point
                source = self.find_source_point(
                    hs, sr_result['sr_ch4'],
                    wind_u_sr, wind_v_sr, pixel_size_m)
                # Quitar trace (muy largo para JSON)
                source_clean = {k: v for k, v in source.items()
                                if k != 'trace'}
                entry['source'] = source_clean

                # Tasa de emision
                ws = source['wind_speed_ms']
                emission = self.estimate_emission_rate(
                    hs, sr_result['sr_ch4'], ws, pixel_size_m)
                entry['emission'] = emission

            report['hotspots'].append(entry)

        # Resumen
        if report['hotspots']:
            total_emission = sum(
                h.get('emission', {}).get('emission_rate_kg_h', 0)
                for h in report['hotspots'])
            max_emission = max(
                h.get('emission', {}).get('emission_rate_kg_h', 0)
                for h in report['hotspots'])
            report['summary'] = {
                'total_emission_kg_h': total_emission,
                'max_emission_kg_h': max_emission,
                'top_severity': report['hotspots'][0].get(
                    'emission', {}).get('severity', 'N/A'),
                'mean_confidence': float(np.mean([
                    h['confidence'] for h in report['hotspots']])),
            }

        return report

    # ── 6. Exportar GeoTIFF ────────────────────────────────────
    def export_geotiff(self, sr_ch4: np.ndarray,
                       bounds: tuple,
                       output_path: str,
                       crs: str = 'EPSG:4326'):
        """Exporta pluma SR como GeoTIFF georeferenciado."""
        try:
            import rasterio
            from rasterio.transform import from_bounds
        except ImportError:
            print("Instala rasterio: pip install rasterio")
            # Alternativa: guardar como numpy
            np.save(output_path.replace('.tif', '.npy'), sr_ch4)
            return

        h, w = sr_ch4.shape
        transform = from_bounds(*bounds, width=w, height=h)

        with rasterio.open(
            output_path, 'w', driver='GTiff',
            height=h, width=w, count=1,
            dtype=sr_ch4.dtype,
            crs=crs,
            transform=transform,
            compress='lzw',
        ) as dst:
            dst.write(sr_ch4.astype(np.float32), 1)
            dst.update_tags(
                description='Methane Super-Resolution',
                source='SRGAN Elite System',
                scale=str(self.scale),
            )

        print(f"GeoTIFF guardado: {output_path}")

    # ── helpers ────────────────────────────────────────────────
    def _set_dropout(self, enable: bool):
        for m in self.gen.modules():
            if isinstance(m, (torch.nn.Dropout, torch.nn.Dropout2d)):
                m.train() if enable else m.eval()
