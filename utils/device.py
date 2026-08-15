import torch
import random
import numpy as np

def set_seed(seed: int = 42):
    """Set random seed for reproducibility across torch, numpy, and python."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def get_device(preference: str = "auto") -> torch.device:
    """Return torch device based on preference and hardware availability."""
    if preference == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    elif preference == "cpu":
        return torch.device("cpu")
    else:
        if torch.cuda.is_available():
            return torch.device("cuda")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")

if __name__ == "__main__":
    device = get_device()
    print(f"Selected device: {device}")
    if device.type == "cuda":
        print(f"GPU Name: {torch.cuda.get_device_name(0)}")
