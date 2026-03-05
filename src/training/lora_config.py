import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

def create_lora_config():
    """Returns the LoRA configuration for fine-tuning CodeLlama."""
    return LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM"
    )
