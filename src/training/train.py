import os
import yaml
import torch
import argparse
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from datasets import load_dataset
from trl import SFTTrainer
from src.training.lora_config import create_lora_config
from src.training.trainer_config import get_training_args

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True, help="Path to config.yaml")
    args = parser.parse_args()

    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)

    model_id = config.get("model_id", "codellama/CodeLlama-7b-hf")
    dataset_path = config.get("dataset_path", "data/processed/train.jsonl")

    # QLoRA configuration
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True
    )

    print(f"Loading Base Model: {model_id}")
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=bnb_config,
        device_map="auto"
    )

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    tokenizer.pad_token = tokenizer.eos_token

    print(f"Loading Dataset: {dataset_path}")
    dataset = load_dataset("json", data_files={"train": dataset_path})["train"]

    lora_config = create_lora_config()
    training_args = get_training_args(config)

    print("Initializing Trainer...")
    trainer = SFTTrainer(
        model=model,
        train_dataset=dataset,
        dataset_text_field="text",
        peft_config=lora_config,
        max_seq_length=config.get("max_seq_length", 1024),
        args=training_args,
        packing=True
    )

    print("Starting Training...")
    trainer.train()
    
    output_dir = os.path.join(training_args.output_dir, "final_adapter")
    trainer.model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    print(f"Model saved to {output_dir}")

if __name__ == "__main__":
    main()
