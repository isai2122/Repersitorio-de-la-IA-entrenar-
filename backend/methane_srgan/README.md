# Methane SRGAN Elite — Sistema de Super-Resolucion para Deteccion de Metano

## Descripcion

Sistema de IA de super-resolucion que convierte imagenes satelitales de baja resolucion
(Sentinel-5P, ~7km) en mapas de alta resolucion (~875m) para detectar fugas de metano
con precision sub-kilometrica.

**Objetivo**: Superar las capacidades de deteccion de NASA/TROPOMI y competidores
mediante una arquitectura hibrida CNN-Transformer con perdidas basadas en fisica.

## Arquitectura

```
Input (Sentinel-5P, 7km)
    |
    v
[Head: AdaptiveConv]
    |
    +---> [RRDB Body x16] -----> Features locales (texturas)
    |                              |
    +---> [Swin Transformer x6] -> Features globales (contexto pluma)
    |                              |
    v                              v
[Fusion Conv] <-------- Concatenacion
    |
[Plume-Aware Attention]
[Spectral Attention (FFT)]
    |
[Progressive Upsampling x8]
  (PixelShuffle x2, x2, x2)
    |
[Tail Conv]
    |
    v
Output (SR, ~875m)
```

## Innovaciones Unicas

1. **Perdida de Fisica de Viento**: La pluma SR debe alinearse con el campo de viento
2. **Conservacion de Masa**: La integral de CH4 se preserva entre LR y SR
3. **Modelo Gaussiano de Pluma**: Prior fisico Pasquill-Gifford como regularizador
4. **Continuidad de Pluma**: Suavidad espacial dentro de la pluma
5. **Atencion para Plumas**: Modulo CBAM guiado por gradientes de concentracion
6. **Atencion Espectral**: Filtrado aprendido en dominio de frecuencia

## Estructura del Proyecto

```
methane_srgan/
├── models/
│   ├── generator.py       # Generador hibrido RRDB + Swin
│   ├── discriminator.py   # U-Net + Multi-Scale discriminadores
│   ├── attention.py       # CBAM, Linear, Cross-Scale, Spectral, Plume
│   └── blocks.py          # RRDB, SwinBlock, ECA, AdaptiveConv
├── losses/
│   ├── adversarial.py     # RaGAN, Hinge, R1 penalty
│   ├── perceptual.py      # VGG19, FFT, Gradient, SSIM
│   ├── physics.py         # Wind, Mass, Continuity, Gaussian Plume
│   └── total.py           # Combinacion con curriculum learning
├── data/
│   ├── dataset.py         # MethaneSRDataset, Sentinel5PDataset
│   └── download_sentinel.py # Scripts de descarga de datos reales
├── training/
│   ├── trainer.py         # Motor de entrenamiento completo
│   └── ema.py             # EMA con decay dinamico
├── inference/
│   └── detector.py        # Pipeline: SR -> Hotspots -> Source -> Emision
├── evaluation/
│   └── metrics.py         # PSNR, SSIM, Detection P/R, Physical Consistency
├── config.py              # Configuracion y presets
├── train.py               # Script de entrenamiento
├── infer.py               # Script de inferencia
├── validate.py            # Validacion del sistema
└── requirements_ml.txt    # Dependencias ML
```

## Inicio Rapido

### 1. Instalar dependencias
```bash
pip install -r requirements_ml.txt
```

### 2. Validar instalacion
```bash
python validate.py --verbose --save-test-data
```

### 3. Descargar datos reales
```bash
# Ver guia de descarga
python -m methane_srgan.data.download_sentinel --action guide

# Crear estructura de directorios
python -m methane_srgan.data.download_sentinel --action structure --output data

# Descargar via Google Earth Engine (requiere autenticacion)
python -m methane_srgan.data.download_sentinel --action gee --bbox magdalena \
    --start 2024-01-01 --end 2024-12-31 --output data
```

### 4. Entrenar
```bash
# Google Colab (T4 gratis)
python train.py --data data/ --preset colab --epochs 100

# GPU potente (A100, 4090)
python train.py --data data/ --preset elite --batch 8

# Resumir entrenamiento
python train.py --data data/ --resume checkpoints/srgan_epoch_50.pt
```

### 5. Inferencia
```bash
python infer.py --input data/sentinel5p_ch4.tif \
    --checkpoint checkpoints/best.pt \
    --wind-u data/wind_u.npy --wind-v data/wind_v.npy \
    --output output/ --mc-samples 20 --tta
```

## Presets de Configuracion

| Preset    | GPU           | VRAM  | Params | Batch | Epocas |
|-----------|---------------|-------|--------|-------|--------|
| `elite`   | A100, 4090    | 24GB+ | ~50M   | 8     | 300    |
| `standard`| 3060-3080     | 8-12GB| ~25M   | 4     | 200    |
| `light`   | T4, 2060      | 4-8GB | ~8M    | 2     | 150    |
| `colab`   | Colab T4      | 15GB  | ~20M   | 2     | 100    |
| `kaggle`  | Kaggle P100   | 16GB  | ~25M   | 4     | 200    |

## Fuentes de Datos Gratuitas

1. **Sentinel-5P TROPOMI CH4**: https://dataspace.copernicus.eu/
2. **Google Earth Engine**: https://earthengine.google.com/
3. **S5P-PAL**: https://maps.s5p-pal.com/ch4/
4. **Viento GFS/NOAA**: https://nomads.ncep.noaa.gov/

## Comparacion con la Competencia

| Feature                    | NASA/TROPOMI | GHGSat | Este Sistema |
|----------------------------|:---:|:---:|:---:|
| Resolucion base            | 7km | 25m | 7km input    |
| Resolucion final           | 7km | 25m | ~875m        |
| Perdidas de fisica         | No  | No  | Si (5 tipos) |
| Incertidumbre (MC-Dropout) | No  | No  | Si           |
| Source triangulation       | No  | Si  | Si           |
| Tasa de emision            | Si  | Si  | Si           |
| Modelo de pluma fisico     | No  | No  | Si           |
| Datos gratis               | Si  | No  | Si           |
| Open source                | Parcial | No | Si       |

## Honestidad Tecnica

Este sistema tiene un enfoque innovador con perdidas basadas en fisica y arquitectura
hibrida. Sin embargo, para superar realmente a NASA y GHGSat se necesita:

1. **Datos de entrenamiento de calidad**: Ground truth de alta resolucion
2. **Validacion con mediciones in-situ**: Comparar con sensores de campo
3. **Compute significativo**: 50-200 horas de GPU para training completo
4. **Iteracion**: Ajustar hiperparametros con datos reales

La arquitectura esta disenada para alcanzar y superar el estado del arte
**cuando se entrena correctamente con buenos datos**.
