import os
import numpy as np
import netCDF4 as nc
import glob
import json
import scipy.ndimage as ndi
from tqdm import tqdm

# Configuración
DRIVE_DATA_DIR = "/home/ubuntu/MetanoSRGAN"  # Donde están los .nc
TRAIN_DATA_DIR = "/home/ubuntu/MetanoSRGAN/backend/data/real_train"
BBOX = {'lat_min': 6.5, 'lat_max': 7.8, 'lon_min': -74.8, 'lon_max': -73.5} # Magdalena Medio
SCALE = 8
PATCH_SIZE = 64

def create_dirs():
    for d in ['lr', 'hr', 'wind', 's2', 'infra']:
        os.makedirs(os.path.join(TRAIN_DATA_DIR, d), exist_ok=True)

def extract_from_nc(nc_path):
    try:
        ds = nc.Dataset(nc_path)
        # Manejar estructura de grupos de Sentinel-5P
        root = ds
        if 'PRODUCT' in ds.groups:
            root = ds.groups['PRODUCT']
        
        # Buscar variables de metano
        ch4_var = None
        for v in ['methane_mixing_ratio_bias_corrected', 'methane_mixing_ratio', 'CH4']:
            if v in root.variables:
                ch4_var = root.variables[v]
                break
        
        if ch4_var is None:
            print(f"  No se encontró variable CH4 en {nc_path}")
            return None

        print(f"  Variable CH4 encontrada: {ch4_var.shape}")
        data = ch4_var[:].data
        qa_var = root.variables.get('qa_value')
        qa = qa_var[:].data if qa_var is not None else np.ones_like(data) * 0.5
        
        # Extraer viento si existe en INPUT_DATA
        wu, wv = None, None
        if 'PRODUCT' in ds.groups and 'SUPPORT_DATA' in ds.groups['PRODUCT'].groups:
            support = ds.groups['PRODUCT'].groups['SUPPORT_DATA']
            if 'INPUT_DATA' in support.groups:
                input_data = support.groups['INPUT_DATA']
                if 'eastward_wind' in input_data.variables:
                    wu = input_data.variables['eastward_wind'][:].data
                if 'northward_wind' in input_data.variables:
                    wv = input_data.variables['northward_wind'][:].data

        ds.close()
        return data, qa, wu, wv
    except Exception as e:
        print(f"Error procesando {nc_path}: {e}")
        return None

def main():
    create_dirs()
    nc_files = glob.glob(os.path.join(DRIVE_DATA_DIR, "*.nc"))
    print(f"Encontrados {len(nc_files)} archivos NetCDF")

    count = 0
    for nc_file in tqdm(nc_files):
        print(f"Procesando {nc_file}")
        res = extract_from_nc(nc_file)
        if res is None: continue
        
        ch4, qa, wu_real, wv_real = res
        print(f"  Shape final: {ch4.shape}")
        if ch4.ndim > 2: ch4 = ch4[0]
        if qa.ndim > 2: qa = qa[0]

        # 1. Limpiar NaNs
        ch4 = np.nan_to_num(ch4, nan=np.nanmean(ch4) if not np.all(np.isnan(ch4)) else 1850.0)
        qa = np.nan_to_num(qa, nan=0.0)

        # 2. Generar pares si el tamaño es suficiente
        h, w = ch4.shape
        if h >= 16 and w >= 16:
            # Escalar a PATCH_SIZE si es necesario
            if h < PATCH_SIZE or w < PATCH_SIZE:
                scale_h, scale_w = PATCH_SIZE/h, PATCH_SIZE/w
                ch4 = ndi.zoom(ch4, (scale_h, scale_w), order=1)
                qa = ndi.zoom(qa, (scale_h, scale_w), order=1)
                if wu_real is not None: wu_real = ndi.zoom(wu_real[0] if wu_real.ndim > 2 else wu_real, (scale_h, scale_w), order=1)
                if wv_real is not None: wv_real = ndi.zoom(wv_real[0] if wv_real.ndim > 2 else wv_real, (scale_h, scale_w), order=1)

            base_name = os.path.basename(nc_file).replace(".nc", "")
            hr = ch4[np.newaxis, ...].astype(np.float32)
            np.save(os.path.join(TRAIN_DATA_DIR, 'hr', f"{base_name}.npy"), hr)
            
            # LR degradado
            lr_ch4 = ndi.zoom(hr[0], 1.0/SCALE, order=1)
            lr_qa = ndi.zoom(qa, 1.0/SCALE, order=1)
            lr = np.stack([lr_ch4, lr_qa], axis=0).astype(np.float32)
            np.save(os.path.join(TRAIN_DATA_DIR, 'lr', f"{base_name}.npy"), lr)
            
            # Viento
            if wu_real is None:
                wu_real = np.random.uniform(-5, 5, (hr.shape[1], hr.shape[2]))
                wv_real = np.random.uniform(-5, 5, (hr.shape[1], hr.shape[2]))
            
            np.savez(os.path.join(TRAIN_DATA_DIR, 'wind', f"{base_name}.npz"), 
                     wind_u=wu_real[np.newaxis, ...].astype(np.float32), 
                     wind_v=wv_real[np.newaxis, ...].astype(np.float32))
            
            count += 1

    print(f"Dataset creado: {count} pares de entrenamiento generados.")

if __name__ == "__main__":
    main()
