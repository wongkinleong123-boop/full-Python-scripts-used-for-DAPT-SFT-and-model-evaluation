"""
Entry point for the domain-adaptive pretraining (DAPT) job.

This script reads cleaned geotechnical text (`cleandata_test.txt`), attaches a
LoRA adapter on top of the Qwen base model, and launches a causal-language-
modeling Trainer run.  The resulting adapter and tokenizer artifacts are saved
under `geotechnical_model_qwen_lora/final` so that the downstream SFT pipeline
can merge them when training or evaluating.
"""

import os
from pathlib import Path

import torch
from datasets import load_dataset
from peft import LoraConfig, TaskType, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
)


SCRIPT_DIR = Path(__file__).resolve().parent
DATA_FILE = SCRIPT_DIR / "cleandata_test.txt"
OUTPUT_DIR = SCRIPT_DIR / "geotechnical_model_qwen_lora"


def run_domain_adaptive_pretraining() -> None:
    """Runs domain-adaptive pretraining on the geotechnical text data."""
    base_model_name = "Qwen/Qwen3-4B"
    data_file = DATA_FILE
    output_dir = OUTPUT_DIR

    if not data_file.exists():
        print(f"Error: training data file '{data_file}' was not found.")
        print("Please generate it first (e.g. via prepare_data.py).")
        return

    print(f"Loading base model and tokenizer: {base_model_name}")
    tokenizer = AutoTokenizer.from_pretrained(base_model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    torch_dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        trust_remote_code=True,
        torch_dtype=torch_dtype,
    )

    lora_config = LoraConfig(
        r=8,
        lora_alpha=32,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.1,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    print(f"Loading dataset from: {data_file}")
    dataset = load_dataset("text", data_files=str(data_file), split="train")
    dataset = dataset.filter(lambda example: bool(example["text"] and example["text"].strip()))

    def tokenize_function(examples):
        return tokenizer(examples["text"], truncation=True, max_length=512)

    tokenized_dataset = dataset.map(tokenize_function, batched=True, remove_columns=["text"])
    print(f"Prepared {len(tokenized_dataset)} samples for training.")

    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    use_cuda = torch.cuda.is_available()
    if not use_cuda:
        print("CUDA unavailable, training will run on CPU (fp16 disabled).")

    training_args = TrainingArguments(
        output_dir=str(output_dir),
        overwrite_output_dir=True,
        num_train_epochs=3,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=16,
        save_steps=500,
        save_total_limit=2,
        prediction_loss_only=True,
        logging_steps=50,
        fp16=use_cuda,
        dataloader_num_workers=(min(4, os.cpu_count() or 1) if use_cuda else 0),
        dataloader_pin_memory=use_cuda,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        data_collator=data_collator,
        train_dataset=tokenized_dataset,
    )

    print("Starting domain-adaptive pretraining...")
    trainer.train()
    print("Training finished.")

    final_model_path = output_dir / "final"
    trainer.save_model(str(final_model_path))
    tokenizer.save_pretrained(str(final_model_path))
    print(f"Adapter and tokenizer saved to: {final_model_path}")


if __name__ == "__main__":
    run_domain_adaptive_pretraining()
