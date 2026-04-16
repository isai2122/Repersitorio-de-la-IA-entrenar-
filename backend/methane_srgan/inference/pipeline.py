"""
Pipeline automatizado de monitoreo de metano.

Flujo completo automatico:
  1. Descargar datos Sentinel-5P del ultimo dia/semana
  2. Pre-procesar y preparar input
  3. Ejecutar super-resolucion
  4. Detectar hotspots y source points
  5. Generar reporte
  6. Alertas si se detectan super-emisores
  7. Guardar historial en base de datos

Este pipeline permite MONITOREO CONTINUO automatico.
Puede correrse como cron job diario.
"""

import os
import sys
import json
import time
import logging
import numpy as np
from datetime import datetime, timedelta
from typing import Optional, Dict, List

logger = logging.getLogger(__name__)


class MonitoringPipeline:
    """
    Pipeline de monitoreo automatico de metano.
    """
    def __init__(self, config: dict):
        self.config = config
        self.output_dir = config.get('output_dir', 'monitoring')
        self.history_file = os.path.join(self.output_dir, 'history.json')
        self.alert_threshold_kg_h = config.get('alert_threshold', 100.0)

        os.makedirs(self.output_dir, exist_ok=True)

        # Cargar historial
        self.history = self._load_history()

    def run(self, input_data: Dict, date_str: Optional[str] = None) -> Dict:
        """
        Ejecutar pipeline completo para una escena.

        input_data debe contener:
          - 'ch4': np.ndarray [H, W] — concentracion CH4
          - 'qa': np.ndarray [H, W] — quality flag
          - 'wind_u': np.ndarray (opcional)
          - 'wind_v': np.ndarray (opcional)
          - 'bounds': tuple (lon_min, lat_min, lon_max, lat_max) (opcional)

        Returns: reporte completo
        """
        if date_str is None:
            date_str = datetime.now().strftime('%Y-%m-%d')

        logger.info(f"Pipeline ejecutandose para {date_str}")
        start_time = time.time()

        # 1. Preparar detector
        from ..inference.detector import MethaneDetector
        detector = MethaneDetector(
            self.config['checkpoint'],
            device=self.config.get('device', 'cpu'),
            model_type=self.config.get('model_type', 'hybrid'),
            config=self.config,
        )

        # 2. Ejecutar pipeline de deteccion
        ch4 = input_data['ch4']
        qa = input_data.get('qa', np.ones_like(ch4) * 0.8)
        wind_u = input_data.get('wind_u')
        wind_v = input_data.get('wind_v')

        report = detector.full_pipeline(
            ch4, qa, wind_u, wind_v,
            pixel_size_m=self.config.get('pixel_size_m', 875.0),
            n_mc=self.config.get('n_mc_samples', 20),
            top_n=self.config.get('top_n', 20),
        )

        # 3. Agregar metadata temporal
        report['date'] = date_str
        report['processing_time_s'] = time.time() - start_time

        # 4. Comparar con historial (detectar cambios)
        if self.history:
            changes = self._detect_changes(report)
            report['changes'] = changes

        # 5. Generar alertas
        alerts = self._generate_alerts(report)
        report['alerts'] = alerts

        # 6. Clasificar emisores
        report['classification'] = self._classify_emitters(report)

        # 7. Guardar
        self._save_report(report, date_str)
        self._update_history(report)

        # 8. Log resumen
        n_hot = report['metadata']['n_hotspots_detected']
        n_alerts = len(alerts)
        proc_time = report['processing_time_s']
        logger.info(f"Pipeline completo: {n_hot} hotspots, "
                     f"{n_alerts} alertas, {proc_time:.1f}s")

        return report

    def _detect_changes(self, current: Dict) -> Dict:
        """
        Compara detecciones actuales con historicas.
        Detecta: nuevas fugas, fugas desaparecidas, fugas que empeoran.
        """
        prev = self.history[-1] if self.history else None
        if prev is None:
            return {'status': 'first_observation', 'new': [], 'gone': [], 'worsened': []}

        curr_spots = {(h['pixel_y'], h['pixel_x']): h
                      for h in current.get('hotspots', [])}
        prev_spots = {(h['pixel_y'], h['pixel_x']): h
                      for h in prev.get('hotspots', [])}

        # Tolerance en pixels para matching
        tol = 15

        new_leaks = []
        gone_leaks = []
        worsened = []

        for (cy, cx), curr_h in curr_spots.items():
            # Buscar match en previo
            matched = False
            for (py, px), prev_h in prev_spots.items():
                if abs(cy - py) < tol and abs(cx - px) < tol:
                    matched = True
                    # Comparar emision
                    curr_em = curr_h.get('emission', {}).get('emission_rate_kg_h', 0)
                    prev_em = prev_h.get('emission', {}).get('emission_rate_kg_h', 0)
                    if curr_em > prev_em * 1.5:
                        worsened.append({
                            'pixel': (cy, cx),
                            'prev_emission': prev_em,
                            'curr_emission': curr_em,
                            'increase_pct': (curr_em - prev_em) / (prev_em + 1e-8) * 100,
                        })
                    break
            if not matched:
                new_leaks.append({'pixel': (cy, cx), 'hotspot': curr_h})

        for (py, px), prev_h in prev_spots.items():
            matched = any(abs(cy - py) < tol and abs(cx - px) < tol
                          for cy, cx in curr_spots.keys())
            if not matched:
                gone_leaks.append({'pixel': (py, px), 'prev_hotspot': prev_h})

        return {
            'new_leaks': len(new_leaks),
            'gone_leaks': len(gone_leaks),
            'worsened_leaks': len(worsened),
            'details': {
                'new': new_leaks,
                'gone': gone_leaks,
                'worsened': worsened,
            }
        }

    def _generate_alerts(self, report: Dict) -> List[Dict]:
        """Genera alertas para emisiones que superan umbrales."""
        alerts = []

        for i, hs in enumerate(report.get('hotspots', [])):
            emission = hs.get('emission', {})
            rate = emission.get('emission_rate_kg_h', 0)
            severity = emission.get('severity', 'N/A')

            if rate > self.alert_threshold_kg_h:
                alerts.append({
                    'type': 'SUPER_EMITTER',
                    'priority': 'CRITICO' if rate > 1000 else 'ALTO',
                    'hotspot_index': i,
                    'pixel': (hs['pixel_y'], hs['pixel_x']),
                    'emission_rate_kg_h': rate,
                    'severity': severity,
                    'confidence': hs.get('confidence', 0),
                    'message': (f"Super-emisor detectado: {rate:.0f} kg/h "
                                f"en pixel ({hs['pixel_y']}, {hs['pixel_x']}). "
                                f"Severidad: {severity}"),
                })

        # Alerta por cambios
        changes = report.get('changes', {})
        if changes.get('new_leaks', 0) > 0:
            alerts.append({
                'type': 'NEW_LEAK',
                'priority': 'ALTO',
                'message': f"{changes['new_leaks']} nueva(s) fuga(s) detectada(s)",
            })

        if changes.get('worsened_leaks', 0) > 0:
            alerts.append({
                'type': 'WORSENING',
                'priority': 'ALTO',
                'message': f"{changes['worsened_leaks']} fuga(s) empeorando",
            })

        return alerts

    def _classify_emitters(self, report: Dict) -> Dict:
        """
        Clasificacion OGMP 2.0 de emisores.
        Categorias basadas en estándares de la industria.
        """
        categories = {
            'super_emitters': [],     # > 1000 kg/h
            'major_emitters': [],     # 100-1000 kg/h
            'moderate_emitters': [],  # 10-100 kg/h
            'minor_emitters': [],     # < 10 kg/h
        }

        for i, hs in enumerate(report.get('hotspots', [])):
            rate = hs.get('emission', {}).get('emission_rate_kg_h', 0)
            entry = {
                'index': i,
                'pixel': (hs['pixel_y'], hs['pixel_x']),
                'rate_kg_h': rate,
                'confidence': hs.get('confidence', 0),
            }
            if rate > 1000:
                categories['super_emitters'].append(entry)
            elif rate > 100:
                categories['major_emitters'].append(entry)
            elif rate > 10:
                categories['moderate_emitters'].append(entry)
            else:
                categories['minor_emitters'].append(entry)

        return {
            'standard': 'OGMP 2.0',
            'categories': categories,
            'total_emissions_kg_h': sum(
                h.get('emission', {}).get('emission_rate_kg_h', 0)
                for h in report.get('hotspots', [])
            ),
        }

    def _save_report(self, report: Dict, date_str: str):
        """Guardar reporte diario."""
        date_dir = os.path.join(self.output_dir, date_str)
        os.makedirs(date_dir, exist_ok=True)

        report_path = os.path.join(date_dir, 'report.json')
        with open(report_path, 'w') as f:
            json.dump(report, f, indent=2, default=str)
        logger.info(f"Reporte guardado: {report_path}")

    def _load_history(self) -> list:
        if os.path.exists(self.history_file):
            with open(self.history_file, 'r') as f:
                return json.load(f)
        return []

    def _update_history(self, report: Dict):
        # Solo guardar resumen en historial
        summary = {
            'date': report.get('date'),
            'n_hotspots': report['metadata']['n_hotspots_detected'],
            'hotspots': report.get('hotspots', [])[:5],
            'alerts': len(report.get('alerts', [])),
            'total_emission': report.get('classification', {}).get(
                'total_emissions_kg_h', 0),
        }
        self.history.append(summary)
        # Mantener solo ultimos 365 dias
        self.history = self.history[-365:]
        with open(self.history_file, 'w') as f:
            json.dump(self.history, f, indent=2, default=str)


class TrendAnalyzer:
    """
    Analiza tendencias temporales de emisiones.
    Responde: las emisiones estan subiendo o bajando?
    """
    def __init__(self, history: list):
        self.history = history

    def analyze(self) -> Dict:
        if len(self.history) < 2:
            return {'status': 'insufficient_data'}

        emissions = [h.get('total_emission', 0) for h in self.history]
        dates = [h.get('date', '') for h in self.history]

        # Tendencia simple (regresion lineal)
        x = np.arange(len(emissions), dtype=float)
        y = np.array(emissions, dtype=float)

        if len(x) > 1 and y.std() > 0:
            slope = np.polyfit(x, y, 1)[0]
            trend = 'increasing' if slope > 0.1 else \
                    'decreasing' if slope < -0.1 else 'stable'
        else:
            slope = 0
            trend = 'stable'

        # Promedio movil
        window = min(7, len(emissions))
        moving_avg = np.convolve(y, np.ones(window) / window, mode='valid')

        return {
            'trend': trend,
            'slope_kg_h_per_day': float(slope),
            'current_avg': float(y[-window:].mean()),
            'peak_emission': float(y.max()),
            'peak_date': dates[int(y.argmax())] if dates else 'N/A',
            'n_observations': len(emissions),
        }
