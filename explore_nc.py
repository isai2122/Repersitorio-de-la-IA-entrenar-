import netCDF4 as nc
import numpy as np
import json

# Abrir el archivo NetCDF
try:
    ds = nc.Dataset('/home/ubuntu/MetanoSRGAN/sample_offl.nc', 'r')
    print("Variables disponibles:")
    for var in ds.variables:
        v = ds.variables[var]
        print(f"  {var}: shape={v.shape}, dtype={v.dtype}")
    
    # Intentar acceder a los datos de metano
    # En Sentinel-5P, el metano está en /PRODUCT/methane_mixing_ratio_bias_corrected
    if 'PRODUCT' in ds.groups:
        prod = ds.groups['PRODUCT']
        print("\nVariables en PRODUCT:")
        for var in prod.variables:
            v = prod.variables[var]
            print(f"  {var}: shape={v.shape}")
        
        # Extraer metano
        if 'methane_mixing_ratio_bias_corrected' in prod.variables:
            ch4 = prod.variables['methane_mixing_ratio_bias_corrected'][:]
            lat = prod.variables['latitude'][:]
            lon = prod.variables['longitude'][:]
            qa = prod.variables['qa_value'][:]
            
            print(f"\nCH4 shape: {ch4.shape}")
            print(f"CH4 range: {np.nanmin(ch4):.1f} - {np.nanmax(ch4):.1f} ppb")
            print(f"Lat range: {np.nanmin(lat):.2f} - {np.nanmax(lat):.2f}")
            print(f"Lon range: {np.nanmin(lon):.2f} - {np.nanmax(lon):.2f}")
            
            # Filtrar por calidad y zona Magdalena Medio
            # Bbox: lat 4-9, lon -76 a -72
            mask = (qa >= 0.5) & (lat >= 4) & (lat <= 9) & (lon >= -76) & (lon <= -72)
            mask = mask & ~ch4.mask if hasattr(ch4, 'mask') else mask
            
            ch4_vals = ch4.data[mask] if hasattr(ch4, 'data') else ch4[mask]
            lat_vals = lat.data[mask] if hasattr(lat, 'data') else lat[mask]
            lon_vals = lon.data[mask] if hasattr(lon, 'data') else lon[mask]
            qa_vals = qa.data[mask] if hasattr(qa, 'data') else qa[mask]
            
            print(f"\nPuntos en Magdalena Medio (QA>=0.5): {len(ch4_vals)}")
            if len(ch4_vals) > 0:
                print(f"CH4 en zona: {np.nanmin(ch4_vals):.1f} - {np.nanmax(ch4_vals):.1f} ppb")
                
                # Guardar datos como JSON
                data_points = []
                for i in range(len(ch4_vals)):
                    data_points.append({
                        'lat': float(lat_vals[i]),
                        'lon': float(lon_vals[i]),
                        'ch4': float(ch4_vals[i]),
                        'qa': float(qa_vals[i])
                    })
                
                with open('/home/ubuntu/MetanoSRGAN/sample_data.json', 'w') as f:
                    json.dump(data_points[:200], f, indent=2)
                print(f"Guardados {min(len(data_points), 200)} puntos en sample_data.json")
    
    ds.close()
except Exception as e:
    print(f"Error: {e}")
    import traceback
    traceback.print_exc()
