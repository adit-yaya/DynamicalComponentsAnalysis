"""Device utilities for GPU/CPU management in torchDCA."""

import torch
import logging

logger = logging.getLogger(__name__)


def get_device(device=None, data_size=None, min_gpu_threshold=1000):
    """Get the appropriate device for computation.
    
    Parameters
    ----------
    device : str, torch.device, or None
        Desired device. If None, will automatically select the best available device.
        Can be 'cpu', 'cuda', 'cuda:0', etc., or 'auto' for automatic selection.
    data_size : int, optional
        Size of data (e.g., num_samples * num_features). Used for smart device selection.
    min_gpu_threshold : int
        Minimum data size to recommend GPU usage.
        
    Returns
    -------
    torch.device
        The device to use for computation.
    """
    if device is None or device == 'auto':
        if torch.cuda.is_available():
            gpu_device = torch.cuda.current_device()
            
            # Smart device selection based on data size
            if data_size is not None and data_size < min_gpu_threshold:
                logger.info(f"Small data size ({data_size}). Using CPU for better performance.")
                return torch.device('cpu')
            
            logger.info(f"GPU detected. Using device: cuda:{gpu_device}")
            return torch.device(f'cuda:{gpu_device}')
        else:
            logger.info("No GPU detected. Using CPU.")
            return torch.device('cpu')
    
    if isinstance(device, str):
        return torch.device(device)
    
    return device


def move_to_device(data, device):
    """Move data to the specified device.
    
    Parameters
    ----------
    data : various types
        Data to move to device. Can be torch.Tensor, list, dict, etc.
    device : torch.device or str
        Target device.
        
    Returns
    -------
    Data moved to the specified device.
    """
    if isinstance(data, torch.Tensor):
        return data.to(device)
    elif isinstance(data, (list, tuple)):
        return type(data)(move_to_device(item, device) for item in data)
    elif isinstance(data, dict):
        return {key: move_to_device(value, device) for key, value in data.items()}
    else:
        # For non-tensor data, return as-is
        return data


def ensure_tensor(data, device=None, dtype=None, **kwargs):
    """Ensure data is a torch tensor on the correct device.
    
    Parameters
    ----------
    data : array-like
        Data to convert to tensor.
    device : torch.device or str, optional
        Target device. If 'auto', will be resolved to actual device.
    dtype : torch.dtype, optional
        Target dtype.
    **kwargs
        Additional arguments passed to torch.tensor().
        
    Returns
    -------
    torch.Tensor
        Tensor on the specified device with specified dtype.
    """
    # Resolve device if it's 'auto'
    if device is not None:
        if isinstance(device, str) and device == 'auto':
            device = get_device('auto')
        elif isinstance(device, str):
            device = torch.device(device)
    
    if not isinstance(data, torch.Tensor):
        tensor = torch.tensor(data, dtype=dtype, **kwargs)
    else:
        tensor = data
        
    if device is not None:
        tensor = tensor.to(device)
        
    if dtype is not None and tensor.dtype != dtype:
        tensor = tensor.to(dtype)
        
    return tensor


def get_device_info():
    """Get information about available devices.
    
    Returns
    -------
    dict
        Dictionary containing device information.
    """
    info = {
        'cuda_available': torch.cuda.is_available(),
        'cuda_device_count': torch.cuda.device_count() if torch.cuda.is_available() else 0,
        'current_device': None,
        'device_names': []
    }
    
    if torch.cuda.is_available():
        info['current_device'] = torch.cuda.current_device()
        info['device_names'] = [torch.cuda.get_device_name(i) 
                               for i in range(torch.cuda.device_count())]
    
    return info


def print_device_info():
    """Print information about available devices."""
    info = get_device_info()
    
    print("Device Information:")
    print(f"  CUDA Available: {info['cuda_available']}")
    
    if info['cuda_available']:
        print(f"  CUDA Device Count: {info['cuda_device_count']}")
        print(f"  Current Device: {info['current_device']}")
        print("  Available GPUs:")
        for i, name in enumerate(info['device_names']):
            print(f"    cuda:{i} - {name}")
    else:
        print("  No CUDA devices available. Using CPU.")
