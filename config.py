"""Device configuration and global constants."""

import torch


def get_device():
    """Get the best available device (MPS for Mac, CUDA for NVIDIA, CPU as fallback)."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    elif torch.cuda.is_available():
        return torch.device("cuda")
    else:
        return torch.device("cpu")


DEVICE = get_device()
