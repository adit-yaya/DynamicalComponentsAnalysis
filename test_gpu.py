#!/usr/bin/env python3
"""
Test script to verify GPU functionality in torchDCA.

This script demonstrates how to use the GPU-enabled torchDCA library
and compares performance between CPU and GPU (if available).
"""

import numpy as np
import torch
import time
from src.dca import DynamicalComponentsAnalysis, get_device_info, print_device_info

def generate_test_data(n_timesteps=1000, n_features=50, noise_level=0.1):
    """Generate synthetic time series data for testing."""
    np.random.seed(42)
    
    # Create some underlying dynamics
    t = np.linspace(0, 10, n_timesteps)
    
    # Generate some sinusoidal signals with different frequencies
    signals = []
    for i in range(3):
        freq = 0.5 + i * 0.3
        phase = i * np.pi / 4
        signal = np.sin(2 * np.pi * freq * t + phase)
        signals.append(signal)
    
    # Create a mixing matrix to create high-dimensional observations
    mixing_matrix = np.random.randn(len(signals), n_features)
    
    # Generate the high-dimensional data
    data = np.zeros((n_timesteps, n_features))
    for i, signal in enumerate(signals):
        data += np.outer(signal, mixing_matrix[i])
    
    # Add noise
    data += noise_level * np.random.randn(n_timesteps, n_features)
    
    return data

def test_device_functionality():
    """Test basic device functionality."""
    print("=" * 60)
    print("DEVICE INFORMATION")
    print("=" * 60)
    print_device_info()
    print()

def test_dca_performance(data, device='auto', verbose=True):
    """Test DCA performance on specified device."""
    print(f"Testing DCA on device: {device}")
    print("-" * 40)
    
    # Create DCA instance
    dca = DynamicalComponentsAnalysis(
        d=3,  # Number of components
        T=10, # Time window
        device=device,
        verbose=verbose
    )
    
    print(f"DCA requested device: {device}")
    
    # Time the fitting process
    start_time = time.time()
    dca.fit(data)
    fit_time = time.time() - start_time
    
    # Show actual device used
    actual_device = getattr(dca, 'actual_device', dca.device)
    print(f"DCA actual device used: {actual_device}")
    
    # Get the learned projection
    projection = dca.transform(data)
    
    # Calculate score
    score = dca.score()
    
    print(f"Fit time: {fit_time:.3f} seconds")
    print(f"Data shape: {data.shape}")
    print(f"Projection shape: {projection.shape}")
    print(f"Score: {score:.6f}")
    print()
    
    return fit_time, score

def main():
    """Main test function."""
    print("GPU-Enabled torchDCA Test")
    print("=" * 60)
    
    # Test device functionality
    test_device_functionality()
    
    # Generate test data
    print("Generating test data...")
    data = generate_test_data(n_timesteps=20000, n_features=200)
    print(f"Generated data with shape: {data.shape}")
    print()
    
    # Test on CPU
    print("TESTING CPU PERFORMANCE")
    print("=" * 60)
    cpu_time, cpu_score = test_dca_performance(data, device='cpu', verbose=False)
    
    # Test on GPU if available
    if torch.cuda.is_available():
        print("TESTING GPU PERFORMANCE")
        print("=" * 60)
        gpu_time, gpu_score = test_dca_performance(data, device='cuda', verbose=False)
        
        print("PERFORMANCE COMPARISON")
        print("=" * 60)
        print(f"CPU Time:  {cpu_time:.3f} seconds")
        print(f"GPU Time:  {gpu_time:.3f} seconds")
        print(f"Speedup:   {cpu_time/gpu_time:.2f}x")
        print(f"CPU Score: {cpu_score:.6f}")
        print(f"GPU Score: {gpu_score:.6f}")
        print(f"Score difference: {abs(cpu_score - gpu_score):.8f}")
    else:
        print("GPU not available. Skipping GPU test.")
        print("To use GPU:")
        print("1. Install PyTorch with CUDA support")
        print("2. Ensure you have a CUDA-compatible GPU")
    
    print()
    print("TESTING AUTO DEVICE SELECTION")
    print("=" * 60)
    auto_time, auto_score = test_dca_performance(data, device='auto', verbose=False)
    
    print("TESTING DIFFERENT DATA SIZES")
    print("=" * 60)
    sizes = [(200, 10), (500, 20), (1000, 50), (2000, 100)]
    
    for n_timesteps, n_features in sizes:
        print(f"\nTesting with {n_timesteps} timesteps, {n_features} features (size: {n_timesteps * n_features})")
        test_data = generate_test_data(n_timesteps, n_features)
        
        # Test with auto device selection to see smart selection in action
        dca_test = DynamicalComponentsAnalysis(d=3, T=8, device='auto', verbose=False)
        start_time = time.time()
        dca_test.fit(test_data)
        test_time = time.time() - start_time
        
        actual_device = getattr(dca_test, 'actual_device', 'unknown')
        print(f"  Auto-selected device: {actual_device}, Time: {test_time:.3f}s")
    
    print("\nTest completed successfully!")
    print()
    print("KEY INSIGHTS:")
    print("=" * 60)
    print("- Small datasets (< 1000 elements) automatically use CPU")
    print("- Large datasets (> 1000 elements) automatically use GPU (if available)")
    print("- You can override with device='cpu' or device='cuda'")
    print("- Smart selection prevents GPU overhead on small data")
    print()
    print("USAGE EXAMPLES:")
    print("=" * 60)
    print("# Automatic device selection (recommended)")
    print("dca = DynamicalComponentsAnalysis(d=3, T=10)")
    print()
    print("# Force CPU usage")
    print("dca = DynamicalComponentsAnalysis(d=3, T=10, device='cpu')")
    print()
    print("# Force GPU usage (if available)")
    print("dca = DynamicalComponentsAnalysis(d=3, T=10, device='cuda')")
    print()
    print("# Use specific GPU")
    print("dca = DynamicalComponentsAnalysis(d=3, T=10, device='cuda:1')")

if __name__ == "__main__":
    main()
