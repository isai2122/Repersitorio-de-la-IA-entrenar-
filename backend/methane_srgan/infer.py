#!/usr/bin/env python3
"""
Script principal de inferencia — Methane SRGAN Elite.

Uso:
  # Inferencia basica
  python infer.py --input data/sentinel5p_ch4.tif --checkpoint checkpoints/best.pt

  # Con datos de viento
  python infer.py --input data/ch4.tif --wind-u data/wind_u.npy --wind-v data/wind_v.npy \
                  --checkpoint checkpoints/best.pt --output output/

  # Con alta precision (mas MC-Dropout samples)
  python infer.py --input data/ch4.tif --checkpoint checkpoints/best.pt \
                  --mc-samples 50 --tta
"""

import argparse
import os
import sys
import json
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from methane_srgan.config import load_config, get_config
from methane_srgan.inference.detector import MethaneDetector


def load_input(path: str):
    """Carga archivo de entrada (GeoTIFF, NPY, o NetCDF)."""
    ext = os.path.splitext(path)[1].lower()

    if ext == '.npy':
        data = np.load(path)
        if data.ndim == 2:
            return data, np.ones_like(data) * 0.8, None
        elif data.ndim == 3:
            ch4 = data[0]
            qa = data[1] if data.shape[0] > 1 else np.ones_like(ch4) * 0.8
            return ch4, qa, None
    elif ext in ('.tif', '.tiff'):
        try:
            import rasterio
            with rasterio.open(path) as src:
                ch4 = src.read(1).astype(np.float32)
                qa = src.read(2).astype(np.float32) if src.count > 1 \
                    else np.ones_like(ch4) * 0.8
                bounds = (src.bounds.left, src.bounds.bottom,
                          src.bounds.right, src.bounds.top)
                return ch4, qa, bounds
        except ImportError:
            print("Instala rasterio: pip install rasterio")
            sys.exit(1)
    elif ext in ('.nc', '.nc4'):
        try:
            import netCDF4 as nc
            ds = nc.Dataset(path)
            for var in ['CH4', 'ch4_column', 'methane_mixing_ratio',
                        'methane_mixing_ratio_bias_corrected']:
                if var in ds.variables:
                    ch4 = ds.variables[var][:].data.astype(np.float32)
                    break
            else:
                ch4 = list(ds.variables.values())[-1][:].data.astype(np.float32)

            qa = None
            for qvar in ['qa_value', 'QA']:
                if qvar in ds.variables:
                    qa = ds.variables[qvar][:].data.astype(np.float32)
                    break
            if qa is None:
                qa = np.ones_like(ch4) * 0.5

            ds.close()
            if ch4.ndim > 2:
                ch4 = ch4.squeeze()
            if qa.ndim > 2:
                qa = qa.squeeze()
            return ch4, qa, None
        except ImportError:
            print("Instala netCDF4: pip install netCDF4")
            sys.exit(1)
    else:
        print(f"Formato no soportado: {ext}")
        print("Formatos soportados: .npy, .tif, .tiff, .nc, .nc4")
        sys.exit(1)


def main():
    parser = argparse.ArgumentParser(
        description='Inferencia SRGAN para deteccion de metano')

    parser.add_argument('--input', type=str, required=True,
                        help='Archivo de entrada (GeoTIFF, NPY, NetCDF)')
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path al checkpoint del modelo')
    parser.add_argument('--config', type=str, default=None,
                        help='Config YAML/JSON (auto-detecta del checkpoint)')
    parser.add_argument('--wind-u', type=str, default=None,
                        help='Campo de viento U (.npy)')
    parser.add_argument('--wind-v', type=str, default=None,
                        help='Campo de viento V (.npy)')
    parser.add_argument('--output', type=str, default='output',
                        help='Directorio de salida')
    parser.add_argument('--mc-samples', type=int, default=20,
                        help='Numero de muestras MC-Dropout')
    parser.add_argument('--tta', action='store_true',
                        help='Usar Test-Time Augmentation')
    parser.add_argument('--tile-size', type=int, default=0,
                        help='Tamano de tile (0=sin tiling)')
    parser.add_argument('--top-n', type=int, default=10,
                        help='Top N hotspots a reportar')
    parser.add_argument('--device', type=str, default='auto')

    args = parser.parse_args()

    # Config
    if args.config:
        config = load_config(args.config)
    else:
        # Intentar cargar del checkpoint
        import torch
        ckpt = torch.load(args.checkpoint, map_location='cpu',
                          weights_only=False)
        config = ckpt.get('config', get_config())

    if args.device != 'auto':
        config['device'] = args.device
    elif config.get('device', 'auto') == 'auto':
        import torch
        config['device'] = 'cuda' if torch.cuda.is_available() else 'cpu'

    os.makedirs(args.output, exist_ok=True)

    # Cargar datos
    print(f"Cargando: {args.input}")
    ch4, qa, bounds = load_input(args.input)
    print(f"  Shape: {ch4.shape}, CH4 range: [{ch4.min():.4f}, {ch4.max():.4f}]")

    # Cargar viento (opcional)
    wind_u, wind_v = None, None
    if args.wind_u and args.wind_v:
        wind_u = np.load(args.wind_u).astype(np.float32)
        wind_v = np.load(args.wind_v).astype(np.float32)
        if wind_u.ndim > 2:
            wind_u = wind_u.squeeze()
            wind_v = wind_v.squeeze()
        print(f"  Viento cargado: U shape {wind_u.shape}")

    # Detector
    print(f"Cargando modelo...")
    detector = MethaneDetector(
        args.checkpoint,
        device=config['device'],
        model_type=config.get('model_type', 'hybrid'),
        config=config,
    )

    # Pipeline completo
    print(f"Ejecutando pipeline (MC={args.mc_samples}, TTA={args.tta})...")
    report = detector.full_pipeline(
        ch4, qa, wind_u, wind_v,
        pixel_size_m=config.get('pixel_size_m', 875.0),
        n_mc=args.mc_samples,
        top_n=args.top_n,
    )

    # Exportar resultados
    # 1. Reporte JSON
    report_path = os.path.join(args.output, 'leak_report.json')
    with open(report_path, 'w') as f:
        json.dump(report, f, indent=2, default=str)
    print(f"Reporte: {report_path}")

    # 2. SR como NPY
    sr_result = detector.super_resolve(ch4, qa, n_mc=args.mc_samples,
                                        use_tta=args.tta)
    sr_path = os.path.join(args.output, 'sr_ch4.npy')
    np.save(sr_path, sr_result['sr_ch4'])
    print(f"SR guardado: {sr_path}")

    # 3. Mapa de confianza
    conf_path = os.path.join(args.output, 'confidence.npy')
    np.save(conf_path, sr_result['confidence'])

    # 4. GeoTIFF si hay bounds
    if bounds:
        tiff_path = os.path.join(args.output, 'sr_ch4.tif')
        detector.export_geotiff(sr_result['sr_ch4'], bounds, tiff_path)

    # Imprimir resumen
    print("\n" + "=" * 60)
    print("  RESULTADOS DE DETECCION")
    print("=" * 60)

    n_hot = report['metadata']['n_hotspots_detected']
    print(f"Hotspots detectados: {n_hot}")

    if 'summary' in report:
        s = report['summary']
        print(f"Emision total: {s.get('total_emission_kg_h', 0):.1f} kg/h")
        print(f"Emision maxima: {s.get('max_emission_kg_h', 0):.1f} kg/h")
        print(f"Severidad top: {s.get('top_severity', 'N/A')}")
        print(f"Confianza media: {s.get('mean_confidence', 0):.2f}")

    if report['hotspots']:
        print(f"\nTop {min(5, len(report['hotspots']))} fugas:")
        for i, hs in enumerate(report['hotspots'][:5]):
            emr = hs.get('emission', {}).get('emission_rate_kg_h', 0)
            sev = hs.get('emission', {}).get('severity', 'N/A')
            print(f"  {i+1}. Pixel ({hs['pixel_y']},{hs['pixel_x']}) — "
                  f"{emr:.1f} kg/h [{sev}] conf:{hs['confidence']:.2f}")

    print("=" * 60)


if __name__ == '__main__':
    main()
