#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Supervised fine-tuning (SFT) pipeline for the geotechnical QA dataset.

The JSON dataset is expected to contain `instruction`/`input`/`output` fields,
and the script tokenizes each prompt with the Alpaca-style template declared
below.  Before SFT begins, an optional Domain-Adaptive Pre-Training (DAPT)
adapter can be merged into the base model so that the LoRA layers stack in the
same order used during experimentation.

Command-line flags control common training knobs (data location, base model,
LoRA hyperparameters, Trainer settings, etc.) so this file doubles as both an
executable script and a library of helper utilities.  The resulting adapter and
tokenizer are written to `<output_dir>/final`, and an `sft_config.json` file
summarizes the training metadata for downstream evaluation scripts.
"""

import argparse
import inspect
import json
import math
import os
from pathlib import Path
from typing import Dict, Any, Optional, Tuple

import torch
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
    set_seed,
)
from peft import LoraConfig, PeftConfig, PeftModel, TaskType, get_peft_model

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
DEFAULT_DATA_PATH = SCRIPT_DIR / "geotechnical_qa_dataset.json"
DEFAULT_DAPT_ADAPTER = PROJECT_ROOT / "DAPT" / "geotechnical_model_qwen_lora" / "final"
DEFAULT_OUTPUT_DIR = SCRIPT_DIR / "geotechnical_qa_sft_model"


PROMPT_WITH_ANSWER = (
    "### Instruction:\n{instruction}\n\n"
    "{input_block}"
    "### Answer:\n{answer}\n"
)
PROMPT_PREFIX = (
    "### Instruction:\n{instruction}\n\n"
    "{input_block}"
    "### Answer:\n"
)

DEFAULT_TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run LoRA SFT on QA pairs.")
    parser.add_argument(
        "--data_path",
        type=Path,
        default=DEFAULT_DATA_PATH,
        help="Path to the JSON file that contains QA pairs.",
    )
    parser.add_argument(
        "--base_model_name_or_path",
        type=str,
        default="Qwen/Qwen3-4B",
        help="Hugging Face model name or local path of the base model.",
    )
    parser.add_argument(
        "--dapt_adapter_path",
        type=Path,
        default=DEFAULT_DAPT_ADAPTER,
        help="Optional path to the domain-adaptive LoRA adapter to merge before SFT.",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory where the SFT adapter and tokenizer will be saved.",
    )
    parser.add_argument(
        "--max_length",
        type=int,
        default=1024,
        help="Maximum sequence length for tokenization.",
    )
    parser.add_argument(
        "--eval_fraction",
        type=float,
        default=0.1,
        help="Fraction of data to use for evaluation.",
    )
    parser.add_argument(
        "--per_device_train_batch_size",
        type=int,
        default=1,
        help="Batch size per device during training.",
    )
    parser.add_argument(
        "--per_device_eval_batch_size",
        type=int,
        default=1,
        help="Batch size per device during evaluation.",
    )
    parser.add_argument(
        "--gradient_accumulation_steps",
        type=int,
        default=8,
        help="Gradient accumulation steps to simulate larger batches.",
    )
    parser.add_argument(
        "--num_train_epochs",
        type=float,
        default=5.0,
        help="Number of fine-tuning epochs.",
    )
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=5e-5,
        help="Learning rate for the AdamW optimizer.",
    )
    parser.add_argument(
        "--warmup_ratio",
        type=float,
        default=0.05,
        help="Linear warmup ratio.",
    )
    parser.add_argument(
        "--weight_decay",
        type=float,
        default=0.01,
        help="Weight decay for AdamW.",
    )
    parser.add_argument(
        "--lora_r",
        type=int,
        default=32,
        help="LoRA rank.",
    )
    parser.add_argument(
        "--lora_alpha",
        type=int,
        default=128,
        help="LoRA alpha.",
    )
    parser.add_argument(
        "--lora_dropout",
        type=float,
        default=0.05,
        help="LoRA dropout probability.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility.",
    )
    return parser


def format_example(example: Dict[str, Any]) -> Dict[str, Any]:
    """Formats a single QA record into an instruction-style prompt."""
    instruction = (example.get("instruction") or "").strip()
    provided_input = (example.get("input") or "").strip()
    answer = (example.get("output") or "").strip()

    input_block = ""
    if provided_input:
        input_block = f"### Input:\n{provided_input}\n\n"

    example["text"] = PROMPT_WITH_ANSWER.format(
        instruction=instruction,
        input_block=input_block,
        answer=answer,
    )
    return example


def _resolve_path(path: Path) -> Path:
    try:
        return path.resolve()
    except FileNotFoundError:
        return path


def _paths_match(path_a: Path, path_b: Path) -> bool:
    return _resolve_path(path_a) == _resolve_path(path_b)


def load_base_model(base_model_name_or_path: str) -> Tuple[AutoModelForCausalLM, Optional[Path]]:
    """Loads a base model, optionally merging a LoRA adapter if the path points to one."""
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    from_pretrained_params = set(inspect.signature(AutoModelForCausalLM.from_pretrained).parameters.keys())
    model_dtype_kwargs = {"dtype": dtype} if "dtype" in from_pretrained_params else {"torch_dtype": dtype}
    base_adapter_path: Optional[Path] = None
    base_path = Path(base_model_name_or_path)

    if base_path.exists() and (base_path / "adapter_config.json").exists():
        base_adapter_path = base_path
        print(f"Detected LoRA adapter directory at: {base_path}")
        peft_config = PeftConfig.from_pretrained(str(base_path))
        resolved_base = peft_config.base_model_name_or_path
        print(f"Adapter was trained on base model: {resolved_base}")
        base_model = AutoModelForCausalLM.from_pretrained(
            resolved_base,
            **model_dtype_kwargs,
            trust_remote_code=True,
        )
        print("Merging adapter weights into the base model before new training...")
        merged_model = PeftModel.from_pretrained(base_model, str(base_path)).merge_and_unload()
        torch.cuda.empty_cache()
        return merged_model, base_adapter_path

    print(f"Loading base model from: {base_model_name_or_path}")
    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_name_or_path,
        **model_dtype_kwargs,
        trust_remote_code=True,
    )
    return base_model, base_adapter_path


def prepare_model(
    args: argparse.Namespace,
) -> AutoModelForCausalLM:
    """Loads the base model, optionally merges a DAPT LoRA, then wraps with a new LoRA head."""
    model, base_adapter_path = load_base_model(args.base_model_name_or_path)

    if args.dapt_adapter_path:
        if base_adapter_path and _paths_match(base_adapter_path, args.dapt_adapter_path):
            print("Base model already includes the specified DAPT adapter; skipping merge.")
        elif not args.dapt_adapter_path.exists():
            print(
                f"[Warning] Requested DAPT adapter '{args.dapt_adapter_path}' was not found. "
                "Continuing without merging it."
            )
        else:
            print(f"Merging domain-adaptive adapter from: {args.dapt_adapter_path}")
            dapt_model = PeftModel.from_pretrained(model, str(args.dapt_adapter_path))
            model = dapt_model.merge_and_unload()
            torch.cuda.empty_cache()

    model.config.use_cache = False

    print("Setting up LoRA configuration for SFT...")
    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
        target_modules=DEFAULT_TARGET_MODULES,
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    return model


def build_training_arguments(args: argparse.Namespace, warmup_steps: int) -> TrainingArguments:
    signature_params = set(inspect.signature(TrainingArguments.__init__).parameters.keys())
    candidate_kwargs = {
        "output_dir": str(args.output_dir),
        "per_device_train_batch_size": args.per_device_train_batch_size,
        "per_device_eval_batch_size": args.per_device_eval_batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "eval_strategy": "epoch",
        "save_strategy": "epoch",
        "learning_rate": args.learning_rate,
        "num_train_epochs": args.num_train_epochs,
        "warmup_steps": warmup_steps,
        "weight_decay": args.weight_decay,
        "logging_steps": 20,
        "report_to": "none",
        "fp16": torch.cuda.is_available(),
        "bf16": False,
        "dataloader_num_workers": min(4, os.cpu_count() or 1),
        "load_best_model_at_end": True,
    }

    filtered_kwargs = {k: v for k, v in candidate_kwargs.items() if k in signature_params}
    dropped = sorted(set(candidate_kwargs.keys()) - set(filtered_kwargs.keys()))

    if dropped:
        print("[Warning] The current transformers version does not support: "
              + ", ".join(dropped))

    if (
        "eval_strategy" not in filtered_kwargs
        or "save_strategy" not in filtered_kwargs
        or filtered_kwargs.get("eval_strategy") == "no"
    ):
        if filtered_kwargs.pop("load_best_model_at_end", None) is not None:
            print("[Warning] Disabling `load_best_model_at_end` because evaluation/save "
                  "strategy is unavailable in this transformers build.")

    return TrainingArguments(**filtered_kwargs)


def estimate_total_train_steps(
    num_train_examples: int,
    per_device_train_batch_size: int,
    gradient_accumulation_steps: int,
    num_train_epochs: float,
) -> int:
    if num_train_examples <= 0:
        return 0
    batch_size = max(1, per_device_train_batch_size)
    grad_accum = max(1, gradient_accumulation_steps)
    steps_per_epoch = math.ceil(num_train_examples / batch_size / grad_accum)
    return max(1, int(math.ceil(steps_per_epoch * num_train_epochs)))


def main():
    parser = build_arg_parser()
    args = parser.parse_args()

    set_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    if not args.data_path.exists():
        raise FileNotFoundError(f"Cannot find dataset at {args.data_path}")

    tokenizer = AutoTokenizer.from_pretrained(
        args.base_model_name_or_path,
        trust_remote_code=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    print(f"Loading dataset from: {args.data_path}")
    dataset = load_dataset(
        "json",
        data_files={"train": str(args.data_path)},
    )["train"]

    dataset = dataset.filter(
        lambda example: bool((example.get("instruction") or "").strip())
        and bool((example.get("output") or "").strip())
    )
    dataset = dataset.map(format_example)

    if not 0 < args.eval_fraction < 1:
        raise ValueError("`eval_fraction` must be within (0, 1).")

    split_dataset = dataset.train_test_split(
        test_size=args.eval_fraction,
        seed=args.seed,
    )
    train_dataset = split_dataset["train"]
    eval_dataset = split_dataset["test"]

    def tokenize_function(examples: Dict[str, Any]) -> Dict[str, Any]:
        return tokenizer(
            examples["text"],
            truncation=True,
            max_length=args.max_length,
            padding=False,
        )

    print("Tokenizing train split...")
    tokenized_train = train_dataset.map(
        tokenize_function,
        batched=True,
        remove_columns=train_dataset.column_names,
    )

    print("Tokenizing eval split...")
    tokenized_eval = eval_dataset.map(
        tokenize_function,
        batched=True,
        remove_columns=eval_dataset.column_names,
    )

    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False,
    )

    model = prepare_model(args)

    total_train_steps = estimate_total_train_steps(
        num_train_examples=len(tokenized_train),
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        num_train_epochs=args.num_train_epochs,
    )
    warmup_steps = max(0, int(round(total_train_steps * args.warmup_ratio)))
    print(
        f"Derived warmup_steps={warmup_steps} from warmup_ratio={args.warmup_ratio} "
        f"and total_train_steps={total_train_steps}"
    )

    training_args = build_training_arguments(args, warmup_steps=warmup_steps)

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_eval,
        data_collator=data_collator,
    )

    print("Starting supervised fine-tuning...")
    trainer.train()

    final_dir = args.output_dir / "final"
    final_dir.mkdir(parents=True, exist_ok=True)
    print(f"Saving LoRA adapter and tokenizer to: {final_dir}")
    trainer.save_model(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))

    config_path = final_dir / "sft_config.json"
    metadata = {
        "base_model_name_or_path": args.base_model_name_or_path,
        "dapt_adapter_path": str(args.dapt_adapter_path) if args.dapt_adapter_path else "",
        "prompt_template_with_answer": PROMPT_WITH_ANSWER,
        "prompt_template_prefix": PROMPT_PREFIX,
        "max_length": args.max_length,
        "eval_fraction": args.eval_fraction,
        "num_train_examples": len(tokenized_train),
        "num_eval_examples": len(tokenized_eval),
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "lora_dropout": args.lora_dropout,
        "seed": args.seed,
    }
    with config_path.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)
    print(f"Training configuration saved to: {config_path}")


if __name__ == "__main__":
    main()
