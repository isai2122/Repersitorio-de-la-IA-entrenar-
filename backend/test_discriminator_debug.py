#!/usr/bin/env python3
"""
Debug script to test discriminator issue
"""
import torch
from methane_srgan.models.discriminator import MultiScaleDiscriminator

# Test with the exact same input as in validate.py
x = torch.randn(2, 1, 64, 64)  # SR/HR image
print(f"Input shape: {x.shape}")

ms_d = MultiScaleDiscriminator(in_channels=1)

# Test each scale separately
x2 = torch.nn.AvgPool2d(2, stride=2)(x)
x4 = torch.nn.AvgPool2d(2, stride=2)(x2)

print(f"Scale 1 (full): {x.shape}")
print(f"Scale 2 (x2): {x2.shape}")
print(f"Scale 3 (x4): {x4.shape}")

# Test each discriminator separately
try:
    out1 = ms_d.disc1(x)
    print(f"Disc1 output: {out1.shape}")
except Exception as e:
    print(f"Disc1 failed: {e}")

try:
    out2 = ms_d.disc2(x2)
    print(f"Disc2 output: {out2.shape}")
except Exception as e:
    print(f"Disc2 failed: {e}")

try:
    out3 = ms_d.disc3(x4)
    print(f"Disc3 output: {out3.shape}")
except Exception as e:
    print(f"Disc3 failed: {e}")