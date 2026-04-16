"""
Export y optimizacion para deployment en produccion.

Soporta:
  - ONNX export (portable, interoperable)
  - TorchScript (JIT compilation)
  - Cuantizacion INT8/FP16
  - Benchmarking de latencia

Para deploy en:
  - GPU cloud (A100, T4) via TensorRT
  - Edge (Jetson) via ONNX Runtime
  - CPU via PyTorch JIT o ONNX
"""

import torch
import torch.nn as nn
import os
import time
import json
from typing import Optional


def export_onnx(model: nn.Module,
                input_shape: tuple = (1, 2, 32, 32),
                output_path: str = 'model.onnx',
                opset_version: int = 17,
                dynamic_batch: bool = True) -> str:
    """
    Exportar modelo a ONNX.

    Args:
        model: generador entrenado
        input_shape: (B, C, H, W) del input
        output_path: path de salida
        opset_version: version de ONNX opset
        dynamic_batch: permitir batch size variable

    Returns: path del archivo ONNX
    """
    model.eval()
    device = next(model.parameters()).device
    dummy = torch.randn(*input_shape, device=device)

    dynamic_axes = {}
    if dynamic_batch:
        dynamic_axes = {
            'input': {0: 'batch_size'},
            'output': {0: 'batch_size'},
        }

    torch.onnx.export(
        model, dummy, output_path,
        input_names=['input'],
        output_names=['output'],
        dynamic_axes=dynamic_axes,
        opset_version=opset_version,
        do_constant_folding=True,
    )

    # Verificar
    file_size = os.path.getsize(output_path) / 1e6
    print(f"ONNX exportado: {output_path} ({file_size:.1f} MB)")

    # Validar con ONNX Runtime si disponible
    try:
        import onnxruntime as ort
        sess = ort.InferenceSession(output_path)
        ort_output = sess.run(None, {'input': dummy.cpu().numpy()})
        torch_output = model(dummy).detach().cpu().numpy()

        import numpy as np
        max_diff = np.abs(ort_output[0] - torch_output).max()
        print(f"  Validacion ONNX: max diff = {max_diff:.6f}")
        if max_diff < 0.01:
            print("  [OK] ONNX export validado correctamente")
        else:
            print("  [WARN] Diferencia significativa, revisar operaciones")
    except ImportError:
        print("  onnxruntime no instalado, skipping validacion")

    return output_path


def export_torchscript(model: nn.Module,
                       input_shape: tuple = (1, 2, 32, 32),
                       output_path: str = 'model.pt',
                       method: str = 'trace') -> str:
    """
    Exportar modelo como TorchScript (JIT).

    Args:
        model: generador
        input_shape: shape del input
        output_path: path de salida
        method: 'trace' (mas compatible) o 'script' (mas flexible)
    """
    model.eval()
    device = next(model.parameters()).device
    dummy = torch.randn(*input_shape, device=device)

    if method == 'trace':
        scripted = torch.jit.trace(model, dummy)
    else:
        scripted = torch.jit.script(model)

    scripted.save(output_path)
    file_size = os.path.getsize(output_path) / 1e6
    print(f"TorchScript exportado: {output_path} ({file_size:.1f} MB)")

    # Validar
    loaded = torch.jit.load(output_path, map_location=device)
    out_orig = model(dummy)
    out_jit = loaded(dummy)
    max_diff = (out_orig - out_jit).abs().max().item()
    print(f"  Validacion: max diff = {max_diff:.6f}")

    return output_path


def quantize_dynamic(model: nn.Module,
                     output_path: str = 'model_quantized.pt') -> nn.Module:
    """
    Cuantizacion dinamica INT8 (solo pesos).
    Reduce tamano del modelo ~4x sin cambiar arquitectura.
    """
    model.eval()
    model_cpu = model.cpu()

    quantized = torch.ao.quantization.quantize_dynamic(
        model_cpu,
        {nn.Linear, nn.Conv2d},
        dtype=torch.qint8,
    )

    torch.save(quantized.state_dict(), output_path)
    print(f"Modelo cuantizado guardado: {output_path}")

    return quantized


def benchmark(model: nn.Module,
              input_shape: tuple = (1, 2, 32, 32),
              n_warmup: int = 5,
              n_runs: int = 50,
              device: str = 'cpu') -> dict:
    """
    Benchmark de latencia del modelo.

    Returns dict con:
      - mean_ms: latencia promedio en milisegundos
      - std_ms: desviacion estandar
      - fps: frames por segundo
      - memory_mb: VRAM usada (GPU) o RAM (CPU)
    """
    model.eval()
    dev = torch.device(device)
    model = model.to(dev)
    dummy = torch.randn(*input_shape, device=dev)

    # Warmup
    with torch.no_grad():
        for _ in range(n_warmup):
            _ = model(dummy)

    if dev.type == 'cuda':
        torch.cuda.synchronize()

    # Benchmark
    times = []
    with torch.no_grad():
        for _ in range(n_runs):
            if dev.type == 'cuda':
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            _ = model(dummy)
            if dev.type == 'cuda':
                torch.cuda.synchronize()
            t1 = time.perf_counter()
            times.append((t1 - t0) * 1000)

    import numpy as np
    times = np.array(times)
    mean_ms = times.mean()
    std_ms = times.std()
    fps = 1000.0 / mean_ms

    # Memoria
    memory_mb = 0
    if dev.type == 'cuda':
        memory_mb = torch.cuda.max_memory_allocated(dev) / 1e6
    else:
        try:
            import psutil
            memory_mb = psutil.Process().memory_info().rss / 1e6
        except ImportError:
            memory_mb = 0

    result = {
        'device': device,
        'input_shape': list(input_shape),
        'mean_ms': float(mean_ms),
        'std_ms': float(std_ms),
        'fps': float(fps),
        'memory_mb': float(memory_mb),
        'n_params_M': sum(p.numel() for p in model.parameters()) / 1e6,
    }

    print(f"Benchmark ({device}):")
    print(f"  Latencia: {mean_ms:.1f} +/- {std_ms:.1f} ms")
    print(f"  FPS: {fps:.1f}")
    print(f"  Memoria: {memory_mb:.1f} MB")
    print(f"  Params: {result['n_params_M']:.2f}M")

    return result


def full_export(model: nn.Module,
                config: dict,
                output_dir: str = 'export') -> dict:
    """
    Pipeline completo de export: ONNX + TorchScript + Benchmark.
    """
    os.makedirs(output_dir, exist_ok=True)

    scale = config.get('scale', 8)
    in_c = config.get('in_channels', 2)
    input_shape = (1, in_c, 32, 32)

    results = {}

    # ONNX
    try:
        onnx_path = export_onnx(
            model, input_shape,
            os.path.join(output_dir, 'generator.onnx'))
        results['onnx'] = onnx_path
    except Exception as e:
        print(f"ONNX export fallo: {e}")

    # TorchScript
    try:
        jit_path = export_torchscript(
            model, input_shape,
            os.path.join(output_dir, 'generator_jit.pt'))
        results['torchscript'] = jit_path
    except Exception as e:
        print(f"TorchScript export fallo: {e}")

    # Benchmark
    device = config.get('device', 'cpu')
    bench = benchmark(model, input_shape, device=device)
    results['benchmark'] = bench

    # Guardar info
    with open(os.path.join(output_dir, 'export_info.json'), 'w') as f:
        json.dump(results, f, indent=2, default=str)

    return results
