import sys
import psutil
import torch

def get_device_info():
    if torch.cuda.is_available():
         return {"device": "cuda", "vram_gb": torch.cuda.get_device_properties(0).total_memory / (1024**3)}
    else:
         return {"device": "cpu", "ram_gb": psutil.virtual_memory().total / (1024**3)}

def estimate_vram_requirement(model_params_billion: float, qlora: bool = True):
    # Rule of thumb: 1B params ~ 1GB at 8-bit, ~0.6GB for 4-bit
    base = model_params_billion * (0.7 if qlora else 2.0)
    optimizer = base * 0.5 
    activations = 2.0 
    return base + optimizer + activations
