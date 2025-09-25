# GPU Support in torchDCA

The torchDCA library now supports GPU acceleration for faster computation of Dynamical Components Analysis.

## Features

- **Automatic Device Detection**: The library automatically detects and uses the best available device (GPU if available, otherwise CPU)
- **Manual Device Selection**: You can manually specify which device to use
- **Seamless Tensor Management**: All PyTorch tensors are automatically placed on the correct device
- **Performance Optimization**: GPU acceleration can provide significant speedups for large datasets

## Usage

### Automatic Device Selection (Recommended)

```python
from src.dca import DynamicalComponentsAnalysis

# Automatically uses GPU if available, otherwise CPU
dca = DynamicalComponentsAnalysis(d=3, T=10)
dca.fit(data)
```

### Manual Device Selection

```python
# Force CPU usage
dca = DynamicalComponentsAnalysis(d=3, T=10, device='cpu')

# Force GPU usage (if available)
dca = DynamicalComponentsAnalysis(d=3, T=10, device='cuda')

# Use specific GPU
dca = DynamicalComponentsAnalysis(d=3, T=10, device='cuda:1')
```

### Check Device Information

```python
from src.dca import print_device_info, get_device_info

# Print device information
print_device_info()

# Get device information as dictionary
info = get_device_info()
print(f"CUDA available: {info['cuda_available']}")
print(f"Number of GPUs: {info['cuda_device_count']}")
```

## Device Parameter Options

- `device='auto'` (default): Automatically select the best available device
- `device='cpu'`: Force CPU usage
- `device='cuda'`: Use the default GPU
- `device='cuda:0'`, `device='cuda:1'`, etc.: Use specific GPU by index
- `device=torch.device('cuda:0')`: Use PyTorch device object

## Testing GPU Functionality

Run the test scripts to verify GPU functionality and compare performance:

```bash
# Test overall GPU functionality
python test_gpu.py

# Test GPU-enabled covariance calculation specifically
python test_gpu_covariance.py
```

These scripts will:
- Display device information
- Test DCA performance on CPU and GPU (if available)
- Test GPU-accelerated covariance calculation
- Compare execution times and results
- Show usage examples

## Performance Benefits

GPU acceleration provides the most benefit for:
- Large datasets (high-dimensional time series)
- Long time windows (large T parameter)
- Multiple random restarts (high n_init parameter)
- **Cross-covariance matrix computation** (now GPU-accelerated!)

### GPU-Enabled Covariance Calculation

The library now includes GPU acceleration for the computationally intensive cross-covariance matrix calculation:

```python
from src.dca import calc_cross_cov_mats_from_data_torch

# Direct GPU covariance calculation
cross_cov = calc_cross_cov_mats_from_data_torch(data, T=10, device='cuda')

# DCA automatically uses GPU covariance when available
dca = DynamicalComponentsAnalysis(d=3, T=10)  # Uses GPU automatically
```

Typical speedups range from 2x to 10x depending on:
- Dataset size and dimensionality
- GPU specifications
- Available GPU memory
- Covariance matrix size (scales with T×N)

## Requirements

For GPU support, you need:
1. A CUDA-compatible GPU
2. PyTorch with CUDA support installed
3. Appropriate CUDA drivers

Install PyTorch with CUDA support:
```bash
# For CUDA 11.8 (check your CUDA version)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# For CPU-only (no GPU support)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
```

## Memory Considerations

When using GPU:
- Ensure sufficient GPU memory for your dataset
- For very large datasets, consider using the `chunk_cov_estimate` parameter
- Monitor GPU memory usage with `nvidia-smi`

## Troubleshooting

### Common Issues

1. **CUDA out of memory**: Reduce batch size or use `chunk_cov_estimate`
2. **No GPU detected**: Check CUDA installation and GPU drivers
3. **Slow GPU performance**: Ensure data is large enough to benefit from GPU

### Debugging

```python
import torch

# Check if CUDA is available
print(f"CUDA available: {torch.cuda.is_available()}")

# Check current device
print(f"Current device: {torch.cuda.current_device()}")

# Check GPU memory
if torch.cuda.is_available():
    print(f"GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
```

## Migration from CPU-only Code

Existing code will continue to work without changes. To enable GPU acceleration:

1. **No changes needed**: Use `device='auto'` (default) for automatic GPU detection
2. **Explicit GPU**: Change `device='cpu'` to `device='cuda'` or `device='auto'`
3. **Performance testing**: Use the test script to verify speedups

## API Changes

All classes now accept `device='auto'` as the default instead of `device='cpu'`:

- `DynamicalComponentsAnalysis(device='auto')`
- `DynamicalComponentsAnalysisFFT(device='auto')`
- `GaussianProcessFactorAnalysis(device='auto')`

The change is backward compatible - existing code specifying `device='cpu'` will continue to work.
