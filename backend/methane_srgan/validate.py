#!/usr/bin/env python3
"""
Script de validacion — verifica que toda la arquitectura funciona correctamente.

Ejecuta tests unitarios de cada componente sin necesidad de datos reales.
Crea datos sinteticos de prueba para validar el pipeline completo.

Uso:
    python validate.py
    python validate.py --verbose
    python validate.py --save-test-data
"""

import sys
import os
import time
import argparse
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
import numpy as np


def test_section(name: str):
    print(f"\n{'='*60}")
    print(f"  TEST: {name}")
    print(f"{'='*60}")


def ok(msg: str):
    print(f"  [OK] {msg}")


def fail(msg: str, e: Exception = None):
    print(f"  [FAIL] {msg}")
    if e:
        print(f"         {e}")


def test_blocks():
    test_section("Bloques fundamentales")
    from methane_srgan.models.blocks import (
        DenseLayer, RDB, RRDB, ECA,
        SwinTransformerBlock, SwinStage, SubPixelUpsample, AdaptiveConv2d
    )

    x = torch.randn(1, 64, 16, 16)

    # DenseLayer
    dl = DenseLayer(64, 32)
    out = dl(x)
    assert out.shape == (1, 96, 16, 16), f"DenseLayer shape: {out.shape}"
    ok(f"DenseLayer: {x.shape} -> {out.shape}")

    # RDB
    rdb = RDB(64, 32)
    out = rdb(x)
    assert out.shape == x.shape
    ok(f"RDB: {x.shape} -> {out.shape}")

    # RRDB
    rrdb = RRDB(64, 32, use_eca=True)
    out = rrdb(x)
    assert out.shape == x.shape
    ok(f"RRDB+ECA: {x.shape} -> {out.shape}")

    # ECA
    eca = ECA(64)
    out = eca(x)
    assert out.shape == x.shape
    ok(f"ECA: {x.shape} -> {out.shape}")

    # SwinTransformerBlock
    B, C, H, W = 1, 64, 16, 16
    x_flat = x.flatten(2).transpose(1, 2)
    stb = SwinTransformerBlock(64, num_heads=4, window_size=8)
    out = stb(x_flat, H, W)
    assert out.shape == x_flat.shape
    ok(f"SwinTransformerBlock: {x_flat.shape} -> {out.shape}")

    # SwinStage
    stage = SwinStage(64, depth=2, num_heads=4, window_size=8)
    out = stage(x_flat, H, W)
    assert out.shape == x_flat.shape
    ok(f"SwinStage: {x_flat.shape} -> {out.shape}")

    # SubPixelUpsample
    spu = SubPixelUpsample(64, scale=2)
    out = spu(x)
    assert out.shape == (1, 64, 32, 32)
    ok(f"SubPixelUpsample x2: {x.shape} -> {out.shape}")

    # AdaptiveConv2d
    ac = AdaptiveConv2d(64, 64)
    out = ac(x)
    assert out.shape == x.shape
    ok(f"AdaptiveConv2d: {x.shape} -> {out.shape}")


def test_attention():
    test_section("Modulos de atencion")
    from methane_srgan.models.attention import (
        ChannelAttention, SpatialAttention, CBAM,
        LinearAttention, CrossScaleAttention,
        SpectralAttention, PlumeAwareAttention
    )

    x = torch.randn(1, 64, 16, 16)

    for name, module in [
        ('ChannelAttention', ChannelAttention(64)),
        ('SpatialAttention', SpatialAttention()),
        ('CBAM', CBAM(64)),
        ('LinearAttention', LinearAttention(64)),
        ('SpectralAttention', SpectralAttention(64)),
        ('PlumeAwareAttention', PlumeAwareAttention(64)),
    ]:
        out = module(x)
        assert out.shape == x.shape, f"{name}: {out.shape} != {x.shape}"
        ok(f"{name}: {x.shape} -> {out.shape}")

    # CrossScaleAttention
    x_hi = torch.randn(1, 64, 16, 16)
    x_lo = torch.randn(1, 64, 8, 8)
    csa = CrossScaleAttention(64)
    out = csa(x_hi, x_lo)
    assert out.shape == x_hi.shape
    ok(f"CrossScaleAttention: hi{x_hi.shape} + lo{x_lo.shape} -> {out.shape}")


def test_generator():
    test_section("Generador")
    from methane_srgan.models.generator import HybridGeneratorRRDB, LightGenerator

    scale = 8
    x = torch.randn(1, 2, 8, 8)  # Input LR [B, 2, H, W]

    # HybridGenerator (version reducida para test)
    gen = HybridGeneratorRRDB(
        in_channels=2, out_channels=1,
        n_feat=32, n_rrdb=2, n_swin_depth=2,
        n_swin_heads=4, swin_window=8,
        scale=scale, dropout=0.1
    )
    t0 = time.time()
    out = gen(x)
    t1 = time.time()
    expected = (1, 1, 8 * scale, 8 * scale)
    assert out.shape == expected, f"HybridGen: {out.shape} != {expected}"
    n_params = sum(p.numel() for p in gen.parameters()) / 1e6
    ok(f"HybridGenerator: {x.shape} -> {out.shape} ({n_params:.2f}M params, {t1-t0:.2f}s)")

    # LightGenerator
    gen_light = LightGenerator(
        in_channels=2, out_channels=1,
        n_feat=32, n_rrdb=2, scale=scale
    )
    out = gen_light(x)
    assert out.shape == expected
    n_params = sum(p.numel() for p in gen_light.parameters()) / 1e6
    ok(f"LightGenerator: {x.shape} -> {out.shape} ({n_params:.2f}M params)")


def test_discriminator():
    test_section("Discriminador")
    from methane_srgan.models.discriminator import (
        UNetDiscriminator, MultiScaleDiscriminator, DualDiscriminator
    )

    x = torch.randn(2, 1, 64, 64)  # SR/HR image

    # UNetDiscriminator
    unet_d = UNetDiscriminator(in_channels=1, base_channels=32)
    out = unet_d(x)
    ok(f"UNetDiscriminator: {x.shape} -> {out.shape}")

    # MultiScaleDiscriminator
    ms_d = MultiScaleDiscriminator(in_channels=1)
    out = ms_d(x)
    assert isinstance(out, list) and len(out) == 3
    ok(f"MultiScaleDiscriminator: {x.shape} -> {len(out)} scales "
       f"[{', '.join(str(o.shape) for o in out)}]")

    # DualDiscriminator
    dual_d = DualDiscriminator(in_channels=1)
    out = dual_d(x)
    assert 'unet' in out and 'multi_scale' in out
    ok(f"DualDiscriminator: unet{out['unet'].shape} + "
       f"{len(out['multi_scale'])} MS scales")


def test_losses():
    test_section("Funciones de perdida")

    sr = torch.randn(1, 1, 64, 64)
    hr = torch.randn(1, 1, 64, 64)

    # Pixel losses
    from methane_srgan.losses.perceptual import (
        PerceptualLoss, FFTLoss, GradientLoss, SSIMLoss
    )
    for name, loss_fn in [
        ('FFTLoss', FFTLoss()),
        ('GradientLoss', GradientLoss()),
        ('SSIMLoss', SSIMLoss()),
    ]:
        val = loss_fn(sr, hr)
        ok(f"{name}: {val.item():.6f}")

    # VGG Perceptual (may fail without pretrained weights)
    try:
        pl = PerceptualLoss()
        val = pl(sr, hr)
        ok(f"PerceptualLoss (VGG19): {val.item():.6f}")
    except Exception as e:
        fail("PerceptualLoss (VGG19 no disponible, normal en CPU)", e)

    # Physics losses
    from methane_srgan.losses.physics import (
        WindPhysicsLoss, MassConservationLoss,
        PlumeContinuityLoss, GaussianPlumeModelLoss
    )

    wind_u = torch.randn(1, 1, 64, 64) * 5
    wind_v = torch.randn(1, 1, 64, 64) * 3
    lr = torch.randn(1, 1, 8, 8)

    for name, loss_fn, args in [
        ('WindPhysicsLoss', WindPhysicsLoss(), (sr, wind_u, wind_v)),
        ('MassConservation', MassConservationLoss(8), (sr, lr)),
        ('PlumeContinuity', PlumeContinuityLoss(), (sr,)),
        ('GaussianPlume', GaussianPlumeModelLoss(), (sr, wind_u, wind_v)),
    ]:
        val = loss_fn(*args)
        ok(f"{name}: {val.item():.6f}")

    # Adversarial losses
    from methane_srgan.losses.adversarial import RelativisticGANLoss, HingeLoss
    real = [torch.randn(1, 1, 8, 8)]
    fake = [torch.randn(1, 1, 8, 8)]
    for name, loss_fn in [
        ('RaGAN', RelativisticGANLoss()),
        ('Hinge', HingeLoss()),
    ]:
        d = loss_fn.disc_loss(real, fake)
        g = loss_fn.gen_loss(real, fake)
        ok(f"{name}: D={d.item():.4f}, G={g.item():.4f}")


def test_total_loss():
    test_section("Perdida total con curriculum")
    from methane_srgan.losses.total import TotalGeneratorLoss

    sr = torch.randn(1, 1, 64, 64)
    hr = torch.randn(1, 1, 64, 64)
    real_preds = [torch.randn(1, 1, 8, 8)]
    fake_preds = [torch.randn(1, 1, 8, 8)]

    loss_fn = TotalGeneratorLoss(scale=8)

    for epoch, desc in [(0, "Warm-up"), (30, "Perceptual"),
                        (60, "+Adversarial"), (100, "+Fisica")]:
        total, parts = loss_fn(
            sr, hr, real_preds, fake_preds,
            wind_u=torch.randn(1, 1, 64, 64),
            wind_v=torch.randn(1, 1, 64, 64),
            lr_ch4=torch.randn(1, 1, 8, 8),
            epoch=epoch, max_epochs=200,
        )
        active = [k for k, v in parts.items() if v > 0 and k != 'total']
        ok(f"Epoch {epoch:3d} ({desc}): total={total.item():.4f} "
           f"active=[{', '.join(active)}]")


def test_inference():
    test_section("Motor de inferencia")
    from methane_srgan.models.generator import LightGenerator
    from methane_srgan.inference.detector import MethaneDetector

    # Crear modelo temporal
    gen = LightGenerator(in_channels=2, out_channels=1,
                         n_feat=32, n_rrdb=2, scale=8)
    os.makedirs('/tmp/test_ckpt', exist_ok=True)
    ckpt_path = '/tmp/test_ckpt/test.pt'
    torch.save({
        'ema': {'shadow': gen.state_dict()},
        'gen': gen.state_dict(),
        'best_psnr': 25.0,
        'config': {'in_channels': 2, 'n_feat': 32, 'n_rrdb': 2, 'scale': 8},
    }, ckpt_path)

    # Crear detector
    detector = MethaneDetector(
        ckpt_path, device='cpu', model_type='light',
        config={'in_channels': 2, 'n_feat': 32, 'n_rrdb': 2, 'scale': 8}
    )
    ok("MethaneDetector cargado")

    # Datos sinteticos
    ch4 = np.random.randn(8, 8).astype(np.float32) * 1e-3 + 1.87e-3
    qa = np.ones((8, 8), dtype=np.float32) * 0.8
    wind_u = np.ones((64, 64), dtype=np.float32) * 5.0
    wind_v = np.ones((64, 64), dtype=np.float32) * 2.0

    # Super-resolucion
    sr = detector.super_resolve(ch4, qa, n_mc=3, use_tta=False)
    ok(f"Super-resolve: {ch4.shape} -> {sr['sr_ch4'].shape}")

    # Hotspots
    hotspots = detector.detect_hotspots(sr['sr_ch4'], sr['confidence'])
    ok(f"Hotspots detectados: {len(hotspots)}")

    # Pipeline completo
    report = detector.full_pipeline(ch4, qa, wind_u, wind_v, n_mc=3, top_n=5)
    ok(f"Pipeline completo: {report['metadata']['n_hotspots_detected']} hotspots")

    # Emision
    if hotspots:
        emission = detector.estimate_emission_rate(
            hotspots[0], sr['sr_ch4'], 5.0)
        ok(f"Emision estimada: {emission['emission_rate_kg_h']:.2f} kg/h "
           f"[{emission['severity']}]")

    # Limpiar
    os.remove(ckpt_path)


def test_metrics():
    test_section("Metricas de evaluacion")
    from methane_srgan.evaluation.metrics import (
        psnr, ssim, detection_metrics, physical_consistency
    )

    sr = np.random.randn(64, 64).astype(np.float32)
    hr = sr + np.random.randn(64, 64).astype(np.float32) * 0.1
    lr = np.random.randn(8, 8).astype(np.float32)

    p = psnr(sr, hr)
    ok(f"PSNR: {p:.2f} dB")

    s = ssim(sr, hr)
    ok(f"SSIM: {s:.4f}")

    det = detection_metrics(sr, hr)
    ok(f"Detection: P={det['precision']:.2f} R={det['recall']:.2f} "
       f"F1={det['f1']:.2f}")

    phys = physical_consistency(sr, lr, scale=8)
    ok(f"Physical: mass_err={phys['mass_conservation_error']:.4f} "
       f"smooth={phys['smoothness']:.4f}")


def test_config():
    test_section("Configuracion")
    from methane_srgan.config import get_config, PRESETS

    for preset in ['elite', 'standard', 'light', 'colab', 'kaggle']:
        cfg = get_config(preset)
        ok(f"Preset '{preset}': model={cfg['model_type']}, "
           f"feat={cfg['n_feat']}, batch={cfg['batch_size']}")


def create_test_data(output_dir: str = 'test_data'):
    """Crea datos de prueba sinteticos para validacion."""
    test_section(f"Creando datos de prueba en {output_dir}/")

    os.makedirs(os.path.join(output_dir, 'hr'), exist_ok=True)
    os.makedirs(os.path.join(output_dir, 'wind'), exist_ok=True)

    for i in range(5):
        # Crear pluma sintetica HR
        H, W = 64, 64
        yy, xx = np.meshgrid(np.arange(H), np.arange(W), indexing='ij')
        # Pluma Gaussiana con source aleatorio
        sy, sx = np.random.randint(10, 54), np.random.randint(10, 54)
        sigma_y = np.random.uniform(5, 15)
        sigma_x = np.random.uniform(3, 8)
        angle = np.random.uniform(0, 2 * np.pi)
        dx = (xx - sx) * np.cos(angle) + (yy - sy) * np.sin(angle)
        dy = -(xx - sx) * np.sin(angle) + (yy - sy) * np.cos(angle)
        plume = np.exp(-dx**2 / (2*sigma_x**2) - dy**2 / (2*sigma_y**2))
        # Escalar a mol/m2
        background = 1.87e-3
        plume = background + plume * 0.5e-3
        plume += np.random.randn(H, W) * 0.02e-3

        hr = plume.astype(np.float32)[np.newaxis, ...]
        np.save(os.path.join(output_dir, 'hr', f'scene_{i:03d}.npy'), hr)

        # Viento
        wind_u = np.ones((H, W), dtype=np.float32) * np.cos(angle) * 5
        wind_v = np.ones((H, W), dtype=np.float32) * np.sin(angle) * 5
        np.savez(os.path.join(output_dir, 'wind', f'scene_{i:03d}.npz'),
                 wind_u=wind_u[np.newaxis], wind_v=wind_v[np.newaxis])

    ok(f"5 escenas sinteticas creadas en {output_dir}/")
    ok("NOTA: Estos son datos sinteticos solo para validar el pipeline.")
    ok("Para entrenamiento real, descarga datos de Sentinel-5P.")


def main():
    parser = argparse.ArgumentParser(description='Validar sistema SRGAN')
    parser.add_argument('--verbose', action='store_true')
    parser.add_argument('--save-test-data', action='store_true',
                        help='Crear datos sinteticos de prueba')
    args = parser.parse_args()

    print("\n" + "=" * 60)
    print("  METHANE SRGAN ELITE — VALIDACION DEL SISTEMA")
    print("=" * 60)
    print(f"  PyTorch: {torch.__version__}")
    print(f"  CUDA: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"  GPU: {torch.cuda.get_device_name(0)}")

    tests = [
        test_config,
        test_blocks,
        test_attention,
        test_generator,
        test_discriminator,
        test_losses,
        test_total_loss,
        test_inference,
        test_metrics,
    ]

    passed = 0
    failed = 0

    for test_fn in tests:
        try:
            test_fn()
            passed += 1
        except Exception as e:
            failed += 1
            fail(f"TEST FALLO: {test_fn.__name__}", e)
            if args.verbose:
                traceback.print_exc()

    if args.save_test_data:
        create_test_data()

    print(f"\n{'='*60}")
    print(f"  RESULTADO: {passed}/{passed+failed} tests pasados")
    if failed > 0:
        print(f"  {failed} tests fallaron")
    else:
        print("  TODOS LOS TESTS PASARON!")
    print(f"{'='*60}")

    return 0 if failed == 0 else 1


if __name__ == '__main__':
    sys.exit(main())
