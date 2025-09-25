#!/usr/bin/env python3
"""
Test script to demonstrate GPU-enabled covariance calculation in torchDCA.

This script specifically tests the calc_cross_cov_mats_from_data function
with GPU acceleration and compares performance with CPU.
"""

import numpy as np
import torch
import time
from src.dca import (DynamicalComponentsAnalysis, get_device_info, print_device_info, 
                     calc_cross_cov_mats_from_data_torch)
from src.dca.cov_util import calc_cross_cov_mats_from_data

def generate_test_data(n_timesteps=2000, n_features=100, noise_level=0.1):
    """Generate synthetic time series data for testing."""
    np.random.seed(42)
    
    # Create some underlying dynamics
    t = np.linspace(0, 20, n_timesteps)
    
    # Generate multiple sinusoidal signals with different frequencies
    signals = []
    for i in range(5):
        freq = 0.2 + i * 0.3
        phase = i * np.pi / 6
        signal = np.sin(2 * np.pi * freq * t + phase) + 0.5 * np.cos(2 * np.pi * freq * 2 * t + phase)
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

def test_covariance_performance():
    """Test and compare CPU vs GPU covariance calculation performance."""
    print("=" * 80)
    print("GPU-ENABLED COVARIANCE CALCULATION TEST")
    print("=" * 80)
    
    # Print device info
    print_device_info()
    print()
    
    # Generate test data
    print("Generating test data...")
    data = generate_test_data(n_timesteps=1000, n_features=50)
    T = 15  # Time window
    print(f"Data shape: {data.shape}")
    print(f"Time window T: {T}")
    print()
    
    # Test CPU version
    print("TESTING CPU VERSION")
    print("-" * 40)
    start_time = time.time()
    cross_cov_cpu = calc_cross_cov_mats_from_data(
        data, T, use_torch=False, method='toeplitzify'
    )
    cpu_time = time.time() - start_time
    print(f"CPU time: {cpu_time:.3f} seconds")
    print(f"Output shape: {cross_cov_cpu.shape}")
    print(f"Output type: {type(cross_cov_cpu)}")
    print()
    
    # Test GPU version (if available)
    if torch.cuda.is_available():
        print("TESTING GPU VERSION")
        print("-" * 40)
        
        # Test with automatic device detection
        start_time = time.time()
        cross_cov_gpu = calc_cross_cov_mats_from_data_torch(
            data, T, device='auto', method='toeplitzify'
        )
        gpu_time = time.time() - start_time
        print(f"GPU time: {gpu_time:.3f} seconds")
        print(f"Output shape: {cross_cov_gpu.shape}")
        print(f"Output type: {type(cross_cov_gpu)}")
        print(f"Device: {cross_cov_gpu.device}")
        print()
        
        # Compare results
        print("COMPARING RESULTS")
        print("-" * 40)
        cross_cov_gpu_cpu = cross_cov_gpu.cpu().numpy()
        max_diff = np.max(np.abs(cross_cov_cpu - cross_cov_gpu_cpu))
        mean_diff = np.mean(np.abs(cross_cov_cpu - cross_cov_gpu_cpu))
        
        print(f"CPU time:       {cpu_time:.3f} seconds")
        print(f"GPU time:       {gpu_time:.3f} seconds")
        print(f"Speedup:        {cpu_time/gpu_time:.2f}x")
        print(f"Max difference: {max_diff:.2e}")
        print(f"Mean difference: {mean_diff:.2e}")
        
        if max_diff < 1e-10:
            print("✓ Results are numerically identical")
        elif max_diff < 1e-6:
            print("✓ Results are very close (within numerical precision)")
        else:
            print("⚠ Results differ significantly")
        print()
        
        # Test with torch tensor input
        print("TESTING WITH TORCH TENSOR INPUT")
        print("-" * 40)
        data_torch = torch.tensor(data, dtype=torch.float64)
        
        start_time = time.time()
        cross_cov_torch_input = calc_cross_cov_mats_from_data(
            data_torch, T, use_torch=True, device='auto', method='toeplitzify'
        )
        torch_input_time = time.time() - start_time
        
        print(f"Torch input time: {torch_input_time:.3f} seconds")
        print(f"Input automatically detected as torch tensor: {isinstance(data_torch, torch.Tensor)}")
        print(f"Output device: {cross_cov_torch_input.device}")
        print()
        
    else:
        print("GPU not available. Install PyTorch with CUDA support to test GPU acceleration.")
        print()

def test_dca_with_gpu_covariance():
    """Test DCA with GPU-enabled covariance calculation."""
    print("TESTING DCA WITH GPU-ENABLED COVARIANCE")
    print("=" * 80)
    
    # Generate data
    data = generate_test_data(n_timesteps=800, n_features=30)
    print(f"Data shape: {data.shape}")
    
    # Test DCA with automatic GPU detection
    print("\nCreating DCA with automatic device detection...")
    dca = DynamicalComponentsAnalysis(
        d=3,           # Number of components
        T=10,          # Time window
        device='auto', # Auto-detect GPU
        verbose=True
    )
    
    print(f"DCA device: {dca.device}")
    print(f"DCA dtype: {dca.dtype}")
    
    # Fit the model
    print("\nFitting DCA model...")
    start_time = time.time()
    dca.fit(data)
    fit_time = time.time() - start_time
    
    print(f"Fit time: {fit_time:.3f} seconds")
    print(f"Cross-covariance matrices type: {type(dca.cross_covs)}")
    if hasattr(dca.cross_covs, 'device'):
        print(f"Cross-covariance matrices device: {dca.cross_covs.device}")
    
    # Transform data
    projection = dca.transform(data)
    score = dca.score()
    
    print(f"Projection shape: {projection.shape}")
    print(f"DCA score: {score:.6f}")
    print()

def test_memory_efficiency():
    """Test memory efficiency of GPU vs CPU."""
    if not torch.cuda.is_available():
        print("GPU not available for memory test.")
        return
        
    print("TESTING MEMORY EFFICIENCY")
    print("=" * 80)
    
    # Test with larger data
    sizes = [(500, 20), (1000, 40), (2000, 60)]
    T = 12
    
    for n_timesteps, n_features in sizes:
        print(f"\nTesting with {n_timesteps} timesteps, {n_features} features")
        print("-" * 50)
        
        data = generate_test_data(n_timesteps, n_features)
        
        # GPU version
        torch.cuda.empty_cache()  # Clear GPU memory
        start_mem = torch.cuda.memory_allocated() if torch.cuda.is_available() else 0
        
        start_time = time.time()
        cross_cov_gpu = calc_cross_cov_mats_from_data_torch(
            data, T, device='cuda', dtype=torch.float32  # Use float32 for memory efficiency
        )
        gpu_time = time.time() - start_time
        
        peak_mem = torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0
        gpu_memory = (peak_mem - start_mem) / 1024**2  # Convert to MB
        
        print(f"GPU time: {gpu_time:.3f}s, Memory: {gpu_memory:.1f} MB")
        
        del cross_cov_gpu
        torch.cuda.empty_cache()

def main():
    """Main test function."""
    test_covariance_performance()
    test_dca_with_gpu_covariance()
    test_memory_efficiency()
    
    print("USAGE EXAMPLES")
    print("=" * 80)
    print("# Direct GPU covariance calculation")
    print("from src.dca import calc_cross_cov_mats_from_data_torch")
    print("cross_cov = calc_cross_cov_mats_from_data_torch(data, T=10, device='cuda')")
    print()
    print("# Automatic GPU detection in DCA")
    print("dca = DynamicalComponentsAnalysis(d=3, T=10)  # Uses GPU automatically")
    print()
    print("# Force CPU usage")
    print("dca = DynamicalComponentsAnalysis(d=3, T=10, device='cpu')")
    print()
    print("# Mixed approach: CPU covariance, GPU optimization")
    print("from src.dca.cov_util import calc_cross_cov_mats_from_data")
    print("cross_cov = calc_cross_cov_mats_from_data(data, T=10, use_torch=False)")

if __name__ == "__main__":
    main()
