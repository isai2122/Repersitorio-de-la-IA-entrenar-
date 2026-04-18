"""
Dataset para super-resolucion de metano con Sentinel-5P.

Soporta:
  - Datos Sentinel-5P (NetCDF / GeoTIFF)
  - Datos de viento GFS/NOAA
  - Pares LR-HR sinteticos para entrenamiento
  - Augmentation fisicamente coherente
"""

import torch
from torch.utils.data import Dataset
import numpy as np
import os
import glob
from typing import Optional, Tuple, Dict


class MethaneSRDataset(Dataset):
    """
    Dataset para entrenamiento de super-resolucion de metano.

    Estructura de datos esperada:
    data_dir/
      ├── lr/          # Imagenes LR (Sentinel-5P, ~7km)
      │   ├── scene_001.npy   # [2, H, W] — CH4 + QA
      │   ├── scene_002.npy
      │   └── ...
      ├── hr/          # Imagenes HR (ground truth o Sentinel-2 derivado)
      │   ├── scene_001.npy   # [1, H_hr, W_hr]
      │   └── ...
      └── wind/        # Campo de viento (opcional)
          ├── scene_001.npz   # wind_u, wind_v
          └── ...

    Si solo tienes HR, el LR se genera automaticamente por downsampling.
    """
    def __init__(
        self,
        data_dir: str,
        scale: int = 8,
        patch_size: int = 64,
        augment: bool = True,
        mode: str = 'train',
    ):
        super().__init__()
        self.data_dir = data_dir
        self.scale = scale
        self.patch_size = patch_size
        self.augment = augment and (mode == 'train')
        self.mode = mode

        # Buscar archivos
        self.lr_dir = os.path.join(data_dir, 'lr')
        self.hr_dir = os.path.join(data_dir, 'hr')
        self.wind_dir = os.path.join(data_dir, 'wind')
        self.s2_dir = os.path.join(data_dir, 's2')
        self.infra_dir = os.path.join(data_dir, 'infra')

        # Determinar modo: paired (LR+HR) o single (solo HR)
        if os.path.exists(self.hr_dir):
            self.hr_files = sorted(glob.glob(os.path.join(self.hr_dir, '*.npy')))
        else:
            self.hr_files = []

        if os.path.exists(self.lr_dir):
            self.lr_files = sorted(glob.glob(os.path.join(self.lr_dir, '*.npy')))
        else:
            self.lr_files = []

        self.has_wind = os.path.exists(self.wind_dir)
        self.has_s2 = os.path.exists(self.s2_dir)
        self.has_infra = os.path.exists(self.infra_dir)
        self.paired = len(self.lr_files) > 0 and len(self.hr_files) > 0

        if len(self.hr_files) == 0 and len(self.lr_files) == 0:
            raise ValueError(f"No se encontraron datos en {data_dir}. "
                             f"Necesitas al menos archivos .npy en hr/ o lr/")

        self.n_samples = max(len(self.hr_files), len(self.lr_files))

    def __len__(self) -> int:
        return self.n_samples

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        result = {}

        if self.paired:
            # Modo paired: LR y HR disponibles
            lr = np.load(self.lr_files[idx % len(self.lr_files)])
            hr = np.load(self.hr_files[idx % len(self.hr_files)])
        elif len(self.hr_files) > 0:
            # Solo HR: generar LR por degradacion
            hr = np.load(self.hr_files[idx])
            lr = self._degrade(hr)
        else:
            # Solo LR: no hay HR (modo inferencia)
            lr = np.load(self.lr_files[idx])
            hr = None

        # Asegurar dimensiones correctas
        lr = self._ensure_dims(lr, min_channels=2)
        if hr is not None:
            hr = self._ensure_dims(hr, min_channels=1)

        # Recortar patch aleatorio en training
        if self.mode == 'train' and hr is not None:
            lr, hr = self._random_crop(lr, hr)

        # Augmentation
        if self.augment:
            lr, hr = self._augment(lr, hr)

        # Normalizar
        lr = self._normalize(lr)
        if hr is not None:
            hr = self._normalize(hr)

        result['lr'] = torch.from_numpy(lr.copy()).float()
        if hr is not None:
            result['hr'] = torch.from_numpy(hr.copy()).float()

        # Cargar viento si existe
        if self.has_wind:
            wind_file = os.path.join(
                self.wind_dir,
                os.path.basename(self.hr_files[idx % len(self.hr_files)]
                                 ).replace('.npy', '.npz'))
            if os.path.exists(wind_file):
                wind = np.load(wind_file)
                wu = wind.get('wind_u', np.zeros((1, 1)))
                wv = wind.get('wind_v', np.zeros((1, 1)))
                if hr is not None:
                    wu = self._resize_to(wu, hr.shape[-2], hr.shape[-1])
                    wv = self._resize_to(wv, hr.shape[-2], hr.shape[-1])
                result['wind_u'] = torch.from_numpy(wu.copy()).float()
                result['wind_v'] = torch.from_numpy(wv.copy()).float()
                # Para el generador unificado
                result['wind_uv'] = torch.cat([result['wind_u'], result['wind_v']], dim=0)

        # Cargar Sentinel-2 si existe
        if self.has_s2:
            s2_file = os.path.join(self.s2_dir, os.path.basename(self.hr_files[idx % len(self.hr_files)]))
            if os.path.exists(s2_file):
                s2 = np.load(s2_file)
                if hr is not None:
                    s2 = self._resize_to(s2, hr.shape[-2], hr.shape[-1])
                result['s2'] = torch.from_numpy(s2.copy()).float()

        # Cargar Infraestructura si existe
        if self.has_infra:
            infra_file = os.path.join(self.infra_dir, os.path.basename(self.hr_files[idx % len(self.hr_files)]))
            if os.path.exists(infra_file):
                infra = np.load(infra_file)
                if hr is not None:
                    infra = self._resize_to(infra, hr.shape[-2], hr.shape[-1])
                result['infra'] = torch.from_numpy(infra.copy()).float()

        return result

    def _ensure_dims(self, arr: np.ndarray,
                     min_channels: int) -> np.ndarray:
        if arr.ndim == 2:
            arr = arr[np.newaxis, ...]
        if arr.shape[0] < min_channels:
            # Padear con zeros
            pad = np.zeros((min_channels - arr.shape[0],
                            arr.shape[1], arr.shape[2]),
                           dtype=arr.dtype)
            arr = np.concatenate([arr, pad], axis=0)
        return arr

    def _degrade(self, hr: np.ndarray) -> np.ndarray:
        """Genera LR sintetico desde HR por degradacion realista."""
        if hr.ndim == 2:
            hr = hr[np.newaxis, ...]
        C, H, W = hr.shape
        h_lr = max(H // self.scale, 1)
        w_lr = max(W // self.scale, 1)

        # Degradacion: blur + downsample + ruido
        import scipy.ndimage as ndi
        lr_channels = []
        for c in range(C):
            # Blur Gaussiano (simula PSF del sensor)
            blurred = ndi.gaussian_filter(hr[c], sigma=self.scale / 3.0)
            # Downsample
            downsampled = blurred[::self.scale, ::self.scale]
            # Agregar ruido del sensor
            noise = np.random.normal(0, 0.02 * downsampled.std(),
                                     downsampled.shape)
            lr_channels.append(downsampled + noise)

        lr = np.stack(lr_channels, axis=0)
        # Agregar canal QA (calidad, 0-1)
        if lr.shape[0] == 1:
            qa = np.ones_like(lr[0:1]) * 0.8
            qa += np.random.uniform(-0.2, 0.0, qa.shape)
            lr = np.concatenate([lr, qa.clip(0, 1)], axis=0)

        return lr.astype(np.float32)

    def _random_crop(self, lr: np.ndarray,
                     hr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Recorta patch aleatorio manteniendo correspondencia LR-HR."""
        hr_ps = self.patch_size
        lr_ps = self.patch_size // self.scale

        _, h_lr, w_lr = lr.shape
        _, h_hr, w_hr = hr.shape

        if h_lr < lr_ps or w_lr < lr_ps:
            return lr, hr

        y_lr = np.random.randint(0, max(h_lr - lr_ps, 1))
        x_lr = np.random.randint(0, max(w_lr - lr_ps, 1))
        y_hr = y_lr * self.scale
        x_hr = x_lr * self.scale

        lr_crop = lr[:, y_lr:y_lr + lr_ps, x_lr:x_lr + lr_ps]
        hr_crop = hr[:, y_hr:y_hr + hr_ps, x_hr:x_hr + hr_ps]

        return lr_crop, hr_crop

    def _augment(self, lr: np.ndarray,
                 hr: Optional[np.ndarray]) -> Tuple:
        """Data augmentation coherente LR-HR."""
        # Flip horizontal
        if np.random.random() < 0.5:
            lr = lr[:, :, ::-1].copy()
            if hr is not None:
                hr = hr[:, :, ::-1].copy()

        # Flip vertical
        if np.random.random() < 0.5:
            lr = lr[:, ::-1, :].copy()
            if hr is not None:
                hr = hr[:, ::-1, :].copy()

        # Rotacion 90 grados
        k = np.random.randint(0, 4)
        if k > 0:
            lr = np.rot90(lr, k, axes=(1, 2)).copy()
            if hr is not None:
                hr = np.rot90(hr, k, axes=(1, 2)).copy()

        return lr, hr

    @staticmethod
    def _normalize(arr: np.ndarray) -> np.ndarray:
        """Normaliza a [-1, 1]."""
        vmin = arr.min()
        vmax = arr.max()
        if vmax - vmin > 1e-8:
            return (arr - vmin) / (vmax - vmin) * 2.0 - 1.0
        return arr * 0.0

    @staticmethod
    def _resize_to(arr: np.ndarray, h: int, w: int) -> np.ndarray:
        """Redimensiona array a (C, h, w)."""
        if arr.ndim == 2:
            arr = arr[np.newaxis, ...]
        
        # Manejar casos donde arr tiene mas de 3 dimensiones (ej. [1, 1, H, W])
        if arr.ndim > 3:
            arr = arr.reshape(-1, arr.shape[-2], arr.shape[-1])
            
        C, h_in, w_in = arr.shape
        result = np.zeros((C, h, w), dtype=arr.dtype)
        import scipy.ndimage as ndi
        for c in range(C):
            zoom_h = h / h_in
            zoom_w = w / w_in
            result[c] = ndi.zoom(arr[c], (zoom_h, zoom_w), order=1)
        return result


class Sentinel5PDataset(Dataset):
    """
    Dataset directo para archivos NetCDF de Sentinel-5P.
    Usa la libreria netCDF4 para leer los archivos descargados.
    """
    def __init__(self, nc_files: list, variable: str = 'methane_mixing_ratio'):
        self.files = nc_files
        self.variable = variable

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        try:
            import netCDF4 as nc
            ds = nc.Dataset(self.files[idx])

            # Intentar diferentes nombres de variable
            var_names = [self.variable, 'CH4', 'ch4_column',
                         'methane_mixing_ratio_bias_corrected']
            ch4 = None
            for vn in var_names:
                if vn in ds.variables:
                    ch4 = ds.variables[vn][:].data
                    break

            if ch4 is None:
                ch4 = np.zeros((1, 64, 64), dtype=np.float32)

            # QA value
            qa = None
            for qn in ['qa_value', 'QA', 'quality_flag']:
                if qn in ds.variables:
                    qa = ds.variables[qn][:].data
                    break

            if qa is None:
                qa = np.ones_like(ch4) * 0.5

            ds.close()

            # Construir input [2, H, W]
            if ch4.ndim == 2:
                ch4 = ch4[np.newaxis, ...]
            if qa.ndim == 2:
                qa = qa[np.newaxis, ...]

            # Alinear dimensiones
            if qa.shape[-2:] != ch4.shape[-2:]:
                import scipy.ndimage as ndi
                qa_resized = np.zeros_like(ch4[:1])
                zoom_h = ch4.shape[-2] / qa.shape[-2]
                zoom_w = ch4.shape[-1] / qa.shape[-1]
                qa_resized[0] = ndi.zoom(qa[0], (zoom_h, zoom_w), order=1)
                qa = qa_resized

            lr = np.concatenate([ch4[:1], qa[:1]], axis=0).astype(np.float32)

            # Manejar NaN
            lr = np.nan_to_num(lr, nan=0.0, posinf=0.0, neginf=0.0)

            return {'lr': torch.from_numpy(lr).float(),
                    'filename': os.path.basename(self.files[idx])}

        except Exception as e:
            print(f"Error leyendo {self.files[idx]}: {e}")
            return {'lr': torch.zeros(2, 64, 64),
                    'filename': 'error'}
