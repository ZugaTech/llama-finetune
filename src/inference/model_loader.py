import torch
import psutil
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

def log_memory(stage=""):
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated() / (1024 ** 3)
        reserved = torch.cuda.memory_reserved() / (1024 ** 3)
        print(f"[{stage}] CUDA Mem: Allocated: {allocated:.2f}GB, Reserved: {reserved:.2f}GB")
    else:
        ram = psutil.virtual_memory().used / (1024 ** 3)
        print(f"[{stage}] RAM Mem: {ram:.2f}GB")

def load_model(base_model_name: str, adapter_path: str = None):
    """Loads a base HF model and optionally attaches a LoRA adapter."""
    log_memory("Before Model Load")
    device_map = "auto" if torch.cuda.is_available() else "cpu"
    
    if device_map == "cpu":
        print("Warning: Loading model on CPU. Inference will be slow.")

    print(f"Loading Base Model: {base_model_name}")
    model = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        device_map=device_map,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        low_cpu_mem_usage=True
    )
    
    tokenizer = AutoTokenizer.from_pretrained(base_model_name)
    tokenizer.pad_token = tokenizer.eos_token

    if adapter_path:
        print(f"Loading LoRA Adapter from: {adapter_path}")
        model = PeftModel.from_pretrained(model, adapter_path)

    log_memory("After Model Load")
    return model, tokenizer
