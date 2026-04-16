#!/usr/bin/env python3
"""
Additional specific component tests for Methane SRGAN
"""

import sys
import torch
import numpy as np

sys.path.insert(0, '/app/backend')

def test_attention_modules():
    """Test all attention modules work correctly"""
    print("🔍 Testing Attention Modules...")
    
    from methane_srgan.models.attention import (
        ChannelAttention, SpatialAttention, CBAM,
        LinearAttention, CrossScaleAttention,
        SpectralAttention, PlumeAwareAttention
    )
    
    x = torch.randn(2, 64, 16, 16)
    
    modules = [
        ('ChannelAttention', ChannelAttention(64)),
        ('SpatialAttention', SpatialAttention()),
        ('CBAM', CBAM(64)),
        ('LinearAttention', LinearAttention(64)),
        ('SpectralAttention', SpectralAttention(64)),
        ('PlumeAwareAttention', PlumeAwareAttention(64)),
    ]
    
    for name, module in modules:
        out = module(x)
        assert out.shape == x.shape, f"{name} shape mismatch: {out.shape} != {x.shape}"
        print(f"  ✅ {name}: {x.shape} -> {out.shape}")
    
    # Test CrossScaleAttention with different scales
    x_hi = torch.randn(2, 64, 16, 16)
    x_lo = torch.randn(2, 64, 8, 8)
    csa = CrossScaleAttention(64)
    out = csa(x_hi, x_lo)
    assert out.shape == x_hi.shape
    print(f"  ✅ CrossScaleAttention: hi{x_hi.shape} + lo{x_lo.shape} -> {out.shape}")

def test_blocks():
    """Test fundamental building blocks"""
    print("\n🔍 Testing Building Blocks...")
    
    from methane_srgan.models.blocks import (
        DenseLayer, RDB, RRDB, ECA,
        SwinTransformerBlock, SwinStage, SubPixelUpsample, AdaptiveConv2d
    )
    
    x = torch.randn(2, 64, 16, 16)
    
    # Test basic blocks
    blocks = [
        ('DenseLayer', DenseLayer(64, 32), (2, 96, 16, 16)),
        ('RDB', RDB(64, 32), (2, 64, 16, 16)),
        ('RRDB', RRDB(64, 32, use_eca=True), (2, 64, 16, 16)),
        ('ECA', ECA(64), (2, 64, 16, 16)),
        ('AdaptiveConv2d', AdaptiveConv2d(64, 64), (2, 64, 16, 16)),
    ]
    
    for name, block, expected_shape in blocks:
        out = block(x)
        assert out.shape == expected_shape, f"{name} shape: {out.shape} != {expected_shape}"
        print(f"  ✅ {name}: {x.shape} -> {out.shape}")
    
    # Test upsampling
    spu = SubPixelUpsample(64, scale=2)
    out = spu(x)
    assert out.shape == (2, 64, 32, 32)
    print(f"  ✅ SubPixelUpsample x2: {x.shape} -> {out.shape}")
    
    # Test Swin Transformer blocks
    B, C, H, W = 2, 64, 16, 16
    x_flat = x.flatten(2).transpose(1, 2)  # [B, H*W, C]
    
    stb = SwinTransformerBlock(64, num_heads=4, window_size=8)
    out = stb(x_flat, H, W)
    assert out.shape == x_flat.shape
    print(f"  ✅ SwinTransformerBlock: {x_flat.shape} -> {out.shape}")
    
    stage = SwinStage(64, depth=2, num_heads=4, window_size=8)
    out = stage(x_flat, H, W)
    assert out.shape == x_flat.shape
    print(f"  ✅ SwinStage: {x_flat.shape} -> {out.shape}")

def test_physics_losses():
    """Test physics-based loss functions"""
    print("\n🔍 Testing Physics Losses...")
    
    from methane_srgan.losses.physics import (
        WindPhysicsLoss, MassConservationLoss,
        PlumeContinuityLoss, GaussianPlumeModelLoss
    )
    
    sr = torch.randn(2, 1, 64, 64)
    wind_u = torch.randn(2, 1, 64, 64) * 5
    wind_v = torch.randn(2, 1, 64, 64) * 3
    lr = torch.randn(2, 1, 8, 8)
    
    losses = [
        ('WindPhysicsLoss', WindPhysicsLoss(), (sr, wind_u, wind_v)),
        ('MassConservationLoss', MassConservationLoss(8), (sr, lr)),
        ('PlumeContinuityLoss', PlumeContinuityLoss(), (sr,)),
        ('GaussianPlumeModelLoss', GaussianPlumeModelLoss(), (sr, wind_u, wind_v)),
    ]
    
    for name, loss_fn, args in losses:
        val = loss_fn(*args)
        assert val.item() >= 0, f"{name} returned negative value: {val.item()}"
        print(f"  ✅ {name}: {val.item():.6f}")

def test_curriculum_learning():
    """Test curriculum learning in total loss"""
    print("\n🔍 Testing Curriculum Learning...")
    
    from methane_srgan.losses.total import TotalGeneratorLoss
    
    sr = torch.randn(1, 1, 64, 64)
    hr = torch.randn(1, 1, 64, 64)
    real_preds = [torch.randn(1, 1, 8, 8)]
    fake_preds = [torch.randn(1, 1, 8, 8)]
    
    loss_fn = TotalGeneratorLoss(scale=8)
    
    epochs_to_test = [0, 30, 60, 100, 150]
    max_epochs = 200
    
    for epoch in epochs_to_test:
        total, parts = loss_fn(
            sr, hr, real_preds, fake_preds,
            wind_u=torch.randn(1, 1, 64, 64),
            wind_v=torch.randn(1, 1, 64, 64),
            lr_ch4=torch.randn(1, 1, 8, 8),
            epoch=epoch, max_epochs=max_epochs,
        )
        
        active_losses = [k for k, v in parts.items() if v > 0 and k != 'total']
        print(f"  ✅ Epoch {epoch:3d}: total={total.item():.4f}, active={active_losses}")
        
        # Verify curriculum progression
        if epoch == 0:
            # Early stage should only have pixel and ssim
            assert 'pixel' in active_losses
            assert 'ssim' in active_losses
        elif epoch >= 100:
            # Late stage should have physics losses
            assert any(loss in active_losses for loss in ['wind', 'mass', 'continuity', 'plume_model'])

def test_model_configs():
    """Test different model configurations"""
    print("\n🔍 Testing Model Configurations...")
    
    from methane_srgan.models.generator import HybridGeneratorRRDB, LightGenerator
    from methane_srgan.config import get_config
    
    configs = ['elite', 'standard', 'light', 'colab', 'kaggle']
    
    for preset in configs:
        cfg = get_config(preset)
        print(f"  🔧 Testing {preset} config...")
        
        if cfg['model_type'] == 'hybrid':
            gen = HybridGeneratorRRDB(
                in_channels=cfg['in_channels'],
                out_channels=cfg['out_channels'],
                n_feat=cfg['n_feat'],
                n_rrdb=min(cfg['n_rrdb'], 4),  # Reduce for testing
                n_swin_depth=min(cfg['n_swin_depth'], 2),  # Reduce for testing
                n_swin_heads=cfg['n_swin_heads'],
                swin_window=cfg['swin_window'],
                scale=cfg['scale']
            )
        else:
            gen = LightGenerator(
                in_channels=cfg['in_channels'],
                out_channels=cfg['out_channels'],
                n_feat=cfg['n_feat'],
                n_rrdb=min(cfg['n_rrdb'], 4),  # Reduce for testing
                scale=cfg['scale']
            )
        
        # Test forward pass
        x = torch.randn(1, cfg['in_channels'], 8, 8)
        out = gen(x)
        expected_shape = (1, cfg['out_channels'], 8 * cfg['scale'], 8 * cfg['scale'])
        assert out.shape == expected_shape
        
        n_params = sum(p.numel() for p in gen.parameters()) / 1e6
        print(f"    ✅ {preset}: {x.shape} -> {out.shape} ({n_params:.2f}M params)")

def main():
    print("🚀 Running Additional Component Tests...")
    print("=" * 60)
    
    try:
        test_attention_modules()
        test_blocks()
        test_physics_losses()
        test_curriculum_learning()
        test_model_configs()
        
        print("\n" + "=" * 60)
        print("🎉 ALL ADDITIONAL TESTS PASSED!")
        print("=" * 60)
        return 0
        
    except Exception as e:
        print(f"\n❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
        return 1

if __name__ == '__main__':
    sys.exit(main())