#!/usr/bin/env python3
"""
Debug script to trace discriminator layers step by step
"""
import torch
from methane_srgan.models.discriminator import SNConvBlock
import torch.nn as nn
from torch.nn.utils import spectral_norm

# Test with 16x16 input (the problematic scale)
x = torch.randn(2, 1, 16, 16)
print(f"Input: {x.shape}")

# Trace through each layer
layer1 = SNConvBlock(1, 64, stride=1)
x = layer1(x)
print(f"After layer1 (1->64, s=1): {x.shape}")

layer2 = SNConvBlock(64, 64, stride=2)
x = layer2(x)
print(f"After layer2 (64->64, s=2): {x.shape}")

layer3 = SNConvBlock(64, 128, stride=1)
x = layer3(x)
print(f"After layer3 (64->128, s=1): {x.shape}")

layer4 = SNConvBlock(128, 128, stride=2)
x = layer4(x)
print(f"After layer4 (128->128, s=2): {x.shape}")

layer5 = SNConvBlock(128, 256, stride=1)
x = layer5(x)
print(f"After layer5 (128->256, s=1): {x.shape}")

layer6 = SNConvBlock(256, 256, stride=2)
x = layer6(x)
print(f"After layer6 (256->256, s=2): {x.shape}")

layer7 = SNConvBlock(256, 512, stride=1)
x = layer7(x)
print(f"After layer7 (256->512, s=1): {x.shape}")

# Final layer - this is where it fails
print(f"Trying final conv with kernel=4 on shape: {x.shape}")
try:
    final_layer = spectral_norm(nn.Conv2d(512, 1, 4, padding=1))
    x = final_layer(x)
    print(f"Final layer success: {x.shape}")
except Exception as e:
    print(f"Final layer failed: {e}")

# Try with kernel=3
print(f"Trying final conv with kernel=3 on shape: {x.shape}")
try:
    final_layer = spectral_norm(nn.Conv2d(512, 1, 3, padding=1))
    x = final_layer(x)
    print(f"Final layer with kernel=3 success: {x.shape}")
except Exception as e:
    print(f"Final layer with kernel=3 failed: {e}")