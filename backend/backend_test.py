#!/usr/bin/env python3
"""
Comprehensive backend testing for Methane SRGAN system.
Tests all components individually and integration.
"""

import sys
import os
import time
import traceback
import numpy as np
import torch

# Add the methane_srgan module to path
sys.path.insert(0, '/app/backend')

class MethaneBackendTester:
    def __init__(self):
        self.tests_run = 0
        self.tests_passed = 0
        self.failed_tests = []
        
    def run_test(self, test_name, test_func):
        """Run a single test and track results"""
        self.tests_run += 1
        print(f"\n🔍 Testing {test_name}...")
        
        try:
            test_func()
            self.tests_passed += 1
            print(f"✅ {test_name} - PASSED")
            return True
        except Exception as e:
            self.failed_tests.append({
                'name': test_name,
                'error': str(e),
                'traceback': traceback.format_exc()
            })
            print(f"❌ {test_name} - FAILED: {str(e)}")
            return False

    def test_model_instantiation(self):
        """Test that all models can be instantiated correctly"""
        from methane_srgan.models.generator import HybridGeneratorRRDB, LightGenerator
        from methane_srgan.models.discriminator import UNetDiscriminator, MultiScaleDiscriminator, DualDiscriminator
        
        # Test generators
        hybrid_gen = HybridGeneratorRRDB(
            in_channels=2, out_channels=1, n_feat=32, n_rrdb=2, 
            n_swin_depth=2, n_swin_heads=4, swin_window=8, scale=8
        )
        assert hybrid_gen is not None
        
        light_gen = LightGenerator(
            in_channels=2, out_channels=1, n_feat=32, n_rrdb=2, scale=8
        )
        assert light_gen is not None
        
        # Test discriminators
        unet_disc = UNetDiscriminator(in_channels=1, base_channels=32)
        assert unet_disc is not None
        
        ms_disc = MultiScaleDiscriminator(in_channels=1)
        assert ms_disc is not None
        
        dual_disc = DualDiscriminator(in_channels=1)
        assert dual_disc is not None

    def test_forward_pass(self):
        """Test forward pass through all models"""
        from methane_srgan.models.generator import LightGenerator
        from methane_srgan.models.discriminator import UNetDiscriminator
        
        # Test generator forward pass
        gen = LightGenerator(in_channels=2, out_channels=1, n_feat=32, n_rrdb=2, scale=8)
        x = torch.randn(1, 2, 8, 8)
        sr = gen(x)
        assert sr.shape == (1, 1, 64, 64)
        
        # Test discriminator forward pass
        disc = UNetDiscriminator(in_channels=1, base_channels=32)
        hr = torch.randn(1, 1, 64, 64)
        pred = disc(hr)
        assert pred.shape[0] == 1 and pred.shape[1] == 1

    def test_loss_functions(self):
        """Test all loss functions compute correctly"""
        from methane_srgan.losses.perceptual import FFTLoss, GradientLoss, SSIMLoss
        from methane_srgan.losses.physics import WindPhysicsLoss, MassConservationLoss
        from methane_srgan.losses.adversarial import RelativisticGANLoss
        from methane_srgan.losses.total import TotalGeneratorLoss
        
        sr = torch.randn(1, 1, 64, 64)
        hr = torch.randn(1, 1, 64, 64)
        
        # Test perceptual losses
        fft_loss = FFTLoss()
        fft_val = fft_loss(sr, hr)
        assert fft_val.item() > 0
        
        grad_loss = GradientLoss()
        grad_val = grad_loss(sr, hr)
        assert grad_val.item() > 0
        
        ssim_loss = SSIMLoss()
        ssim_val = ssim_loss(sr, hr)
        assert ssim_val.item() >= 0
        
        # Test physics losses
        wind_u = torch.randn(1, 1, 64, 64) * 5
        wind_v = torch.randn(1, 1, 64, 64) * 3
        
        wind_loss = WindPhysicsLoss()
        wind_val = wind_loss(sr, wind_u, wind_v)
        assert wind_val.item() >= 0
        
        mass_loss = MassConservationLoss(scale=8)
        lr = torch.randn(1, 1, 8, 8)
        mass_val = mass_loss(sr, lr)
        assert mass_val.item() >= 0
        
        # Test adversarial loss
        adv_loss = RelativisticGANLoss()
        real_preds = [torch.randn(1, 1, 8, 8)]
        fake_preds = [torch.randn(1, 1, 8, 8)]
        
        d_loss = adv_loss.disc_loss(real_preds, fake_preds)
        g_loss = adv_loss.gen_loss(real_preds, fake_preds)
        assert d_loss.item() is not None
        assert g_loss.item() is not None
        
        # Test total loss
        total_loss = TotalGeneratorLoss(scale=8)
        total_val, parts = total_loss(
            sr, hr, real_preds, fake_preds,
            wind_u=wind_u, wind_v=wind_v, lr_ch4=lr,
            epoch=50, max_epochs=200
        )
        assert total_val.item() > 0
        assert isinstance(parts, dict)

    def test_inference_pipeline(self):
        """Test the complete inference pipeline"""
        from methane_srgan.models.generator import LightGenerator
        from methane_srgan.inference.detector import MethaneDetector
        
        # Create a temporary model
        gen = LightGenerator(in_channels=2, out_channels=1, n_feat=32, n_rrdb=2, scale=8)
        
        # Save temporary checkpoint
        os.makedirs('/tmp/test_ckpt', exist_ok=True)
        ckpt_path = '/tmp/test_ckpt/test_model.pt'
        torch.save({
            'ema': {'shadow': gen.state_dict()},
            'gen': gen.state_dict(),
            'best_psnr': 25.0,
            'config': {'in_channels': 2, 'n_feat': 32, 'n_rrdb': 2, 'scale': 8},
        }, ckpt_path)
        
        # Test detector
        detector = MethaneDetector(
            ckpt_path, device='cpu', model_type='light',
            config={'in_channels': 2, 'n_feat': 32, 'n_rrdb': 2, 'scale': 8}
        )
        
        # Test with synthetic data
        ch4 = np.random.randn(8, 8).astype(np.float32) * 1e-3 + 1.87e-3
        qa = np.ones((8, 8), dtype=np.float32) * 0.8
        wind_u = np.ones((64, 64), dtype=np.float32) * 5.0
        wind_v = np.ones((64, 64), dtype=np.float32) * 2.0
        
        # Test super-resolution
        sr_result = detector.super_resolve(ch4, qa, n_mc=3, use_tta=False)
        assert 'sr_ch4' in sr_result
        assert sr_result['sr_ch4'].shape == (64, 64)
        
        # Test hotspot detection
        hotspots = detector.detect_hotspots(sr_result['sr_ch4'], sr_result['confidence'])
        assert isinstance(hotspots, list)
        
        # Test full pipeline
        report = detector.full_pipeline(ch4, qa, wind_u, wind_v, n_mc=3, top_n=5)
        assert 'metadata' in report
        assert 'n_hotspots_detected' in report['metadata']
        
        # Cleanup
        os.remove(ckpt_path)

    def test_evaluation_metrics(self):
        """Test evaluation metrics"""
        from methane_srgan.evaluation.metrics import psnr, ssim, detection_metrics, physical_consistency
        
        sr = np.random.randn(64, 64).astype(np.float32)
        hr = sr + np.random.randn(64, 64).astype(np.float32) * 0.1
        lr = np.random.randn(8, 8).astype(np.float32)
        
        # Test PSNR
        psnr_val = psnr(sr, hr)
        assert psnr_val > 0
        
        # Test SSIM
        ssim_val = ssim(sr, hr)
        assert 0 <= ssim_val <= 1
        
        # Test detection metrics
        det_metrics = detection_metrics(sr, hr)
        assert 'precision' in det_metrics
        assert 'recall' in det_metrics
        assert 'f1' in det_metrics
        
        # Test physical consistency
        phys_metrics = physical_consistency(sr, lr, scale=8)
        assert 'mass_conservation_error' in phys_metrics
        assert 'smoothness' in phys_metrics

    def test_config_system(self):
        """Test configuration system"""
        from methane_srgan.config import get_config, PRESETS
        
        # Test all presets
        for preset in ['elite', 'standard', 'light', 'colab', 'kaggle']:
            config = get_config(preset)
            assert isinstance(config, dict)
            assert 'model_type' in config
            assert 'n_feat' in config
            assert 'batch_size' in config
        
        # Test custom overrides
        config = get_config('standard', epochs=100, batch_size=2)
        assert config['epochs'] == 100
        assert config['batch_size'] == 2

    def test_data_structures(self):
        """Test data loading structures"""
        from methane_srgan.data.dataset import MethaneSRDataset
        
        # Test dataset can be instantiated (even without real data)
        try:
            dataset = MethaneSRDataset(
                data_dir='/tmp/nonexistent',
                patch_size=64,
                scale=8,
                augment=False
            )
            # This should not fail even if directory doesn't exist
            # as long as the class is properly defined
        except (FileNotFoundError, ValueError) as e:
            # Expected if no data directory exists or no data files found
            if "No se encontraron datos" in str(e) or "not found" in str(e).lower():
                # This is expected behavior - the class is working correctly
                pass
            else:
                raise e
        except Exception as e:
            # Any other error indicates a problem with the class definition
            raise e

    def run_all_tests(self):
        """Run all tests and return summary"""
        print("🚀 Starting Methane SRGAN Backend Testing...")
        print("=" * 60)
        
        test_suite = [
            ("Model Instantiation", self.test_model_instantiation),
            ("Forward Pass", self.test_forward_pass),
            ("Loss Functions", self.test_loss_functions),
            ("Inference Pipeline", self.test_inference_pipeline),
            ("Evaluation Metrics", self.test_evaluation_metrics),
            ("Config System", self.test_config_system),
            ("Data Structures", self.test_data_structures),
        ]
        
        for test_name, test_func in test_suite:
            self.run_test(test_name, test_func)
        
        # Print summary
        print("\n" + "=" * 60)
        print(f"📊 TEST SUMMARY")
        print("=" * 60)
        print(f"✅ Passed: {self.tests_passed}/{self.tests_run}")
        print(f"❌ Failed: {len(self.failed_tests)}/{self.tests_run}")
        
        if self.failed_tests:
            print("\n🔍 FAILED TESTS:")
            for failed in self.failed_tests:
                print(f"  - {failed['name']}: {failed['error']}")
        else:
            print("\n🎉 ALL TESTS PASSED!")
        
        return {
            'total': self.tests_run,
            'passed': self.tests_passed,
            'failed': len(self.failed_tests),
            'failed_tests': self.failed_tests,
            'success_rate': (self.tests_passed / self.tests_run) * 100 if self.tests_run > 0 else 0
        }

def main():
    tester = MethaneBackendTester()
    results = tester.run_all_tests()
    
    # Return appropriate exit code
    return 0 if results['failed'] == 0 else 1

if __name__ == '__main__':
    sys.exit(main())