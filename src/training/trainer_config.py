from transformers import TrainingArguments

def get_training_args(config_dict):
    """Factory to create HuggingFace TrainingArguments from a config dict."""
    return TrainingArguments(
        output_dir=config_dict.get("output_dir", "./outputs"),
        num_train_epochs=config_dict.get("num_epochs", 1),
        per_device_train_batch_size=config_dict.get("batch_size", 1),
        gradient_accumulation_steps=config_dict.get("gradient_accumulation", 8),
        learning_rate=float(config_dict.get("learning_rate", "2e-4")),
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        save_strategy="steps",
        save_steps=100,
        logging_steps=10,
        fp16=True,
        gradient_checkpointing=True,
        optim="paged_adamw_32bit",
        report_to="tensorboard"
    )
