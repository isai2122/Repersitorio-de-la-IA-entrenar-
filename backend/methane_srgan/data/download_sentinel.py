"""
Script para descargar datos REALES de Sentinel-5P (CH4) y viento (GFS).

Fuentes de datos 100% gratuitas:
  1. Sentinel-5P TROPOMI CH4 — Copernicus / S5P-PAL / Google Earth Engine
  2. Viento GFS — NOAA (gratis, global)
  3. Sentinel-2 RGB — para referencia visual

INSTRUCCIONES:
  Este script descarga datos reales de la zona de Cartagena/Colombia
  y los prepara en el formato que el Dataset espera.

REQUISITOS:
  pip install earthengine-api netCDF4 cdsapi requests xarray
"""

import os
import sys
import json
import numpy as np
from datetime import datetime, timedelta
from typing import Tuple, Optional


# ================================================================
#  Configuracion de la zona de interes
# ================================================================
# Cartagena de Indias y alrededores
CARTAGENA_BBOX = {
    'lon_min': -76.2,
    'lat_min': 10.0,
    'lon_max': -75.3,
    'lat_max': 10.8,
    'name': 'Cartagena_Colombia'
}

# Magdalena Medio (zona petrolera principal)
MAGDALENA_MEDIO_BBOX = {
    'lon_min': -74.8,
    'lat_min': 6.5,
    'lon_max': -73.5,
    'lat_max': 7.8,
    'name': 'Magdalena_Medio'
}

# Barrancabermeja (refineria principal)
BARRANCABERMEJA_BBOX = {
    'lon_min': -73.95,
    'lat_min': 6.95,
    'lon_max': -73.70,
    'lat_max': 7.15,
    'name': 'Barrancabermeja'
}


def download_via_gee(bbox: dict, start_date: str, end_date: str,
                     output_dir: str):
    """
    Descarga datos de Sentinel-5P CH4 via Google Earth Engine.

    Prerequisito: Autenticarte con GEE
      1. Instalar: pip install earthengine-api
      2. Autenticar: earthengine authenticate
      3. Crear proyecto en https://console.cloud.google.com
    """
    try:
        import ee
    except ImportError:
        print("Instala earthengine-api: pip install earthengine-api")
        return

    # Inicializar GEE
    try:
        ee.Initialize()
    except Exception:
        print("Necesitas autenticarte primero:")
        print("  earthengine authenticate")
        print("  Luego configura tu proyecto de GCloud")
        return

    os.makedirs(output_dir, exist_ok=True)

    # Definir region de interes
    roi = ee.Geometry.Rectangle([
        bbox['lon_min'], bbox['lat_min'],
        bbox['lon_max'], bbox['lat_max']
    ])

    # Coleccion Sentinel-5P CH4
    collection = (ee.ImageCollection('COPERNICUS/S5P/OFFL/L3_CH4')
                  .filterDate(start_date, end_date)
                  .filterBounds(roi)
                  .select(['CH4_column_volume_mixing_ratio_dry_air']))

    # Obtener lista de imagenes
    img_list = collection.toList(collection.size())
    n_images = img_list.size().getInfo()
    print(f"Encontradas {n_images} imagenes de CH4 en el periodo")

    for i in range(min(n_images, 100)):
        img = ee.Image(img_list.get(i))
        date = img.date().format('YYYY-MM-dd').getInfo()
        print(f"  Descargando {date}...")

        # Exportar a numpy via getDownloadURL
        try:
            url = img.clip(roi).getDownloadURL({
                'scale': 1113,  # Resolucion nativa S5P
                'region': roi,
                'format': 'NPY',
            })
            import urllib.request
            filename = os.path.join(output_dir, f"s5p_ch4_{date}.npy")
            urllib.request.urlretrieve(url, filename)
            print(f"    Guardado: {filename}")
        except Exception as e:
            print(f"    Error: {e}")
            # Alternativa: exportar como GeoTIFF
            try:
                url = img.clip(roi).getDownloadURL({
                    'scale': 1113,
                    'region': roi,
                    'format': 'GEO_TIFF',
                })
                filename = os.path.join(output_dir, f"s5p_ch4_{date}.tif")
                urllib.request.urlretrieve(url, filename)
                print(f"    Guardado (GeoTIFF): {filename}")
            except Exception as e2:
                print(f"    Tambien fallo GeoTIFF: {e2}")


def download_via_copernicus_api(bbox: dict, start_date: str,
                                 end_date: str, output_dir: str):
    """
    Descarga directa desde Copernicus Data Space Ecosystem.
    API gratuita, requiere registro en:
      https://dataspace.copernicus.eu/

    Producto: Sentinel-5P Level 2 CH4
    """
    import requests

    os.makedirs(output_dir, exist_ok=True)

    # URL de busqueda del catalogo ODATA
    search_url = "https://catalogue.dataspace.copernicus.eu/odata/v1/Products"
    params = {
        "$filter": (
            f"Collection/Name eq 'SENTINEL-5P' and "
            f"contains(Name,'L2__CH4') and "
            f"ContentDate/Start gt {start_date}T00:00:00.000Z and "
            f"ContentDate/Start lt {end_date}T23:59:59.999Z and "
            f"OData.CSC.Intersects(area=geography'SRID=4326;POLYGON(("
            f"{bbox['lon_min']} {bbox['lat_min']},"
            f"{bbox['lon_max']} {bbox['lat_min']},"
            f"{bbox['lon_max']} {bbox['lat_max']},"
            f"{bbox['lon_min']} {bbox['lat_max']},"
            f"{bbox['lon_min']} {bbox['lat_min']}))')"
        ),
        "$orderby": "ContentDate/Start desc",
        "$top": 50,
    }

    print(f"Buscando productos S5P CH4 en {bbox['name']}...")
    try:
        resp = requests.get(search_url, params=params, timeout=30)
        resp.raise_for_status()
        data = resp.json()
        products = data.get('value', [])
        print(f"Encontrados {len(products)} productos")

        for p in products[:10]:
            print(f"  ID: {p['Id']}")
            print(f"  Nombre: {p['Name']}")
            print(f"  Fecha: {p['ContentDate']['Start']}")
            print(f"  Para descargar, necesitas token de Copernicus")
            print()

    except Exception as e:
        print(f"Error en busqueda: {e}")
        print("Registrate en https://dataspace.copernicus.eu/ para obtener acceso")


def download_s5p_pal(bbox: dict, output_dir: str):
    """
    Descarga datos pre-procesados de S5P-PAL (Level 3, promediados semanales).
    URL: https://maps.s5p-pal.com/ch4/

    Estos ya estan como mapas gridded, mas faciles de usar.
    """
    import requests

    os.makedirs(output_dir, exist_ok=True)

    print("S5P-PAL proporciona mapas interactivos de CH4.")
    print("Para descargar datos gridded:")
    print("  1. Ve a https://maps.s5p-pal.com/ch4/")
    print("  2. Selecciona la semana deseada")
    print("  3. Descarga el mapa en la zona de interes")
    print()
    print("Alternativamente, usa el catalogo de datos:")
    print("  https://data-portal.s5p-pal.com/")


def download_wind_gfs(bbox: dict, date: str,
                      output_dir: str):
    """
    Descarga datos de viento del GFS (Global Forecast System) de NOAA.
    100% gratuito, global, cada 3 horas.

    URL: https://nomads.ncep.noaa.gov/
    """
    import requests

    os.makedirs(output_dir, exist_ok=True)

    # NOMADS GFS 0.25 degree
    date_obj = datetime.strptime(date, '%Y-%m-%d')
    gfs_date = date_obj.strftime('%Y%m%d')

    base_url = (f"https://nomads.ncep.noaa.gov/cgi-bin/filter_gfs_0p25.pl?"
                f"dir=%2Fgfs.{gfs_date}%2F00%2Fatmos&"
                f"file=gfs.t00z.pgrb2.0p25.f000&"
                f"var_UGRD=on&var_VGRD=on&"
                f"lev_10_m_above_ground=on&"
                f"subregion=&"
                f"toplat={bbox['lat_max']}&"
                f"leftlon={bbox['lon_min']}&"
                f"rightlon={bbox['lon_max']}&"
                f"bottomlat={bbox['lat_min']}")

    print(f"Descargando viento GFS para {date}...")
    try:
        resp = requests.get(base_url, timeout=60)
        if resp.status_code == 200:
            filename = os.path.join(output_dir, f"wind_{gfs_date}.grib2")
            with open(filename, 'wb') as f:
                f.write(resp.content)
            print(f"  Guardado: {filename}")
            print("  Para leer: pip install cfgrib xarray")
            print("  ds = xr.open_dataset(filename, engine='cfgrib')")
        else:
            print(f"  Error {resp.status_code}")
            print(f"  URL: {base_url}")
    except Exception as e:
        print(f"  Error: {e}")


def create_data_structure(base_dir: str):
    """
    Crea la estructura de directorios esperada por el Dataset.
    """
    dirs = [
        os.path.join(base_dir, 'lr'),
        os.path.join(base_dir, 'hr'),
        os.path.join(base_dir, 'wind'),
        os.path.join(base_dir, 'raw', 'sentinel5p'),
        os.path.join(base_dir, 'raw', 'sentinel2'),
        os.path.join(base_dir, 'raw', 'wind'),
    ]
    for d in dirs:
        os.makedirs(d, exist_ok=True)
    print(f"Estructura de datos creada en {base_dir}")
    print("Subdirectorios:")
    for d in dirs:
        print(f"  {d}")


def convert_geotiff_to_numpy(tiff_path: str, output_path: str):
    """
    Convierte un GeoTIFF a formato numpy (.npy).
    Preserva la georeferencia en un JSON auxiliar.
    """
    try:
        import rasterio
    except ImportError:
        print("Instala rasterio: pip install rasterio")
        return

    with rasterio.open(tiff_path) as src:
        data = src.read().astype(np.float32)
        bounds = src.bounds
        crs = str(src.crs)

    np.save(output_path, data)

    # Guardar metadatos
    meta = {
        'bounds': {
            'left': bounds.left, 'bottom': bounds.bottom,
            'right': bounds.right, 'top': bounds.top
        },
        'crs': crs,
        'shape': list(data.shape),
        'source': os.path.basename(tiff_path),
    }
    meta_path = output_path.replace('.npy', '_meta.json')
    with open(meta_path, 'w') as f:
        json.dump(meta, f, indent=2)

    print(f"Convertido: {tiff_path} -> {output_path}")
    print(f"  Shape: {data.shape}, Bounds: {bounds}")


# ================================================================
#  GUIA RAPIDA DE DESCARGA
# ================================================================
def print_download_guide():
    """Imprime guia completa de como obtener los datos."""
    guide = """
    ================================================================
     GUIA DE DESCARGA DE DATOS REALES PARA ENTRENAMIENTO
    ================================================================

    OPCION 1: Google Earth Engine (RECOMENDADO)
    ─────────────────────────────────────────────
    Ventajas: API Python, gratis, datos pre-procesados
    Pasos:
      1. Registrarse: https://earthengine.google.com/
      2. pip install earthengine-api
      3. earthengine authenticate
      4. Ejecutar: download_via_gee(MAGDALENA_MEDIO_BBOX,
                     '2024-01-01', '2024-12-31', 'data/raw/sentinel5p')

    OPCION 2: Copernicus Data Space (OFICIAL)
    ──────────────────────────────────────────
    Ventajas: Datos oficiales ESA, Level 2
    Pasos:
      1. Registrarse: https://dataspace.copernicus.eu/
      2. Buscar "Sentinel-5P" > "L2 CH4"
      3. Filtrar por zona (Colombia) y fecha
      4. Descargar .nc (NetCDF)
      5. Usar convert_geotiff_to_numpy() para convertir

    OPCION 3: Google Colab (gratis, con GPU)
    ──────────────────────────────────────────
    Notebook: Puedes usar este mismo codigo en Colab
    con acceso a GPU T4 gratuita para entrenar.

    DATOS DE VIENTO (GFS/NOAA):
    ───────────────────────────
      - URL: https://nomads.ncep.noaa.gov/
      - Ejecutar: download_wind_gfs(MAGDALENA_MEDIO_BBOX,
                    '2024-06-15', 'data/raw/wind')

    SENTINEL-2 (alta resolucion, para ground truth):
    ────────────────────────────────────────────────
      - Copernicus Open Access Hub
      - Google Earth Engine: 'COPERNICUS/S2_SR_HARMONIZED'
      - Resolucion: 10m (vs 7km de S5P)

    ================================================================
    """
    print(guide)


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(
        description='Descarga datos Sentinel-5P CH4 para entrenamiento')
    parser.add_argument('--action', type=str, default='guide',
                        choices=['guide', 'gee', 'copernicus', 'wind',
                                 'structure', 'convert'],
                        help='Accion a ejecutar')
    parser.add_argument('--bbox', type=str, default='magdalena',
                        choices=['cartagena', 'magdalena', 'barrancabermeja'])
    parser.add_argument('--start', type=str, default='2024-01-01')
    parser.add_argument('--end', type=str, default='2024-12-31')
    parser.add_argument('--output', type=str, default='data')
    parser.add_argument('--input-tiff', type=str, default=None)

    args = parser.parse_args()

    bbox_map = {
        'cartagena': CARTAGENA_BBOX,
        'magdalena': MAGDALENA_MEDIO_BBOX,
        'barrancabermeja': BARRANCABERMEJA_BBOX,
    }
    bbox = bbox_map[args.bbox]

    if args.action == 'guide':
        print_download_guide()
    elif args.action == 'gee':
        download_via_gee(bbox, args.start, args.end,
                         os.path.join(args.output, 'raw', 'sentinel5p'))
    elif args.action == 'copernicus':
        download_via_copernicus_api(bbox, args.start, args.end,
                                    os.path.join(args.output, 'raw', 'sentinel5p'))
    elif args.action == 'wind':
        download_wind_gfs(bbox, args.start,
                          os.path.join(args.output, 'raw', 'wind'))
    elif args.action == 'structure':
        create_data_structure(args.output)
    elif args.action == 'convert':
        if args.input_tiff:
            out = args.input_tiff.replace('.tif', '.npy')
            convert_geotiff_to_numpy(args.input_tiff, out)
        else:
            print("Especifica --input-tiff")
