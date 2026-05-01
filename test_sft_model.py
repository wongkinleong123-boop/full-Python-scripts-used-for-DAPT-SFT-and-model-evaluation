#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Evaluation helper for the LoRA SFT adapter produced by `run_sft_training.py`.

Given an adapter directory (and optionally a DAPT adapter), this script loads
the base model, merges any prerequisite LoRA weights, and samples a handful of
QA pairs from the dataset for qualitative inspection.  It reuses the training
prompt template stored in `sft_config.json` when available so the evaluation
mirrors the fine-tuning setup, and prints the instruction, reference answer,
and generated answer for each randomly drawn example.
"""

import argparse
import json
import random
import re
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftConfig, PeftModel

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
DEFAULT_SFT_MODEL_PATH = SCRIPT_DIR / "geotechnical_qa_sft_model" / "final"
DEFAULT_DATASET_PATH = SCRIPT_DIR / "geotechnical_qa_dataset.json"
DEFAULT_DAPT_PATH = PROJECT_ROOT / "DAPT" / "geotechnical_model_qwen_lora" / "final"

DEFAULT_PROMPT_TEMPLATE = (
    "### Instruction:\n{instruction}\n\n"
    "{input_block}"
    "### Answer:\n"
)
REPETITION_MARKERS = [
    "\nAnswer:",
    "\n### Instruction:",
    "\nInstruction:",
    "\nReference Answer:",
    "\nModel Answer:",
]

TOKEN_PATTERN = re.compile(r"[a-z0-9]+")
SPACE_PATTERN = re.compile(r"\s+")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Test the SFT QA model.")
    parser.add_argument(
        "--sft_model_path",
        type=Path,
        default=DEFAULT_SFT_MODEL_PATH,
        help="Path to the trained SFT adapter (directory containing adapter_model).",
    )
    parser.add_argument(
        "--base_model_name_or_path",
        type=str,
        default="",
        help="Base model name/path. Overrides metadata if provided.",
    )
    parser.add_argument(
        "--dapt_adapter_path",
        type=Path,
        default=DEFAULT_DAPT_PATH,
        help="Optional DAPT LoRA adapter to merge before loading the SFT adapter.",
    )
    parser.add_argument(
        "--dataset_path",
        type=Path,
        default=DEFAULT_DATASET_PATH,
        help="Dataset used for quick sanity checks.",
    )
    parser.add_argument(
        "--num_examples",
        type=int,
        default=3,
        help="Number of random QA pairs to evaluate.",
    )
    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=256,
        help="Maximum number of tokens to generate per answer.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.2,
        help="Sampling temperature.",
    )
    parser.add_argument(
        "--top_p",
        type=float,
        default=0.9,
        help="Nucleus sampling top-p value.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed for shuffling test examples. Leave empty for a different random set each run.",
    )
    return parser


def load_metadata(model_dir: Path) -> Dict[str, Any]:
    config_path = model_dir / "sft_config.json"
    if config_path.exists():
        with config_path.open("r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def _coerce_optional_path(value: Optional[Any]) -> Optional[Path]:
    if value is None:
        return None
    if isinstance(value, Path):
        value = str(value)
    value = str(value).strip()
    if not value or value.lower() == "none":
        return None
    return Path(value)


def build_prompt(
    template: str,
    instruction: str,
    input_text: Optional[str] = "",
) -> str:
    input_block = ""
    if input_text and input_text.strip():
        input_block = f"### Input:\n{input_text.strip()}\n\n"
    return template.format(
        instruction=instruction.strip(),
        input_block=input_block,
    )


def clean_answer(generated: str, prompt: str) -> str:
    if prompt in generated:
        answer = generated.split(prompt, 1)[1]
    else:
        answer = generated

    answer = answer.strip()
    lowered = answer.lower()
    for marker in REPETITION_MARKERS:
        idx = lowered.find(marker.lower(), 1)  # ignore marker at position 0
        if idx != -1:
            answer = answer[:idx]
            break

    return answer.strip()


def normalize_text(text: str) -> str:
    return SPACE_PATTERN.sub(" ", text.lower()).strip()


def tokenize(text: str) -> List[str]:
    return TOKEN_PATTERN.findall(text.lower())


def jaccard_similarity(tokens_a: List[str], tokens_b: List[str]) -> float:
    set_a = set(tokens_a)
    set_b = set(tokens_b)
    if not set_a and not set_b:
        return 1.0
    if not set_a or not set_b:
        return 0.0
    return len(set_a & set_b) / len(set_a | set_b)


def overlap_ratio(answer_tokens: List[str], reference_tokens: List[str]) -> float:
    if not answer_tokens:
        return 0.0
    reference_set = set(reference_tokens)
    overlap = sum(1 for t in answer_tokens if t in reference_set)
    return overlap / len(answer_tokens)


def similarity_to_reference(answer: str, reference: str) -> float:
    answer_clean = normalize_text(answer)
    reference_clean = normalize_text(reference)
    answer_tokens = tokenize(answer_clean)
    reference_tokens = tokenize(reference_clean)
    token_overlap = overlap_ratio(answer_tokens, reference_tokens)
    jac = jaccard_similarity(answer_tokens, reference_tokens)
    return (0.75 * token_overlap + 0.25 * jac) * 100.0


def generate_answer(
    model: torch.nn.Module,
    tokenizer: AutoTokenizer,
    device: torch.device,
    prompt: str,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
) -> str:
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        generated_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            do_sample=True,
            repetition_penalty=1.2,
            no_repeat_ngram_size=3,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    generated_text = tokenizer.decode(generated_ids[0], skip_special_tokens=True)
    return clean_answer(generated_text, prompt)


def _resolve_path(path: Path) -> Path:
    try:
        return path.resolve()
    except FileNotFoundError:
        return path


def _paths_match(path_a: Path, path_b: Path) -> bool:
    return _resolve_path(path_a) == _resolve_path(path_b)


def load_base_model(base_model_name: str) -> Tuple[AutoModelForCausalLM, Optional[Path]]:
    """Loads a base model, merging a LoRA adapter if the provided path already points to one."""
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    base_adapter_path: Optional[Path] = None
    possible_adapter = Path(base_model_name)

    if possible_adapter.exists() and (possible_adapter / "adapter_config.json").exists():
        base_adapter_path = possible_adapter
        print(f"Detected LoRA adapter directory as base model: {possible_adapter}")
        peft_config = PeftConfig.from_pretrained(str(possible_adapter))
        resolved_base = peft_config.base_model_name_or_path
        print(f"Adapter was trained on base model: {resolved_base}")
        base_model = AutoModelForCausalLM.from_pretrained(
            resolved_base,
            torch_dtype=dtype,
            trust_remote_code=True,
        )
        print("Merging adapter weights into the base model before loading SFT adapter...")
        merged_model = PeftModel.from_pretrained(base_model, str(possible_adapter)).merge_and_unload()
        torch.cuda.empty_cache()
        return merged_model, base_adapter_path

    print(f"Loading base model: {base_model_name}")
    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        torch_dtype=dtype,
        trust_remote_code=True,
    )
    return base_model, base_adapter_path


def main():
    parser = build_arg_parser()
    args = parser.parse_args()

    if not args.sft_model_path.exists():
        raise FileNotFoundError(f"SFT adapter not found at: {args.sft_model_path}")

    metadata = load_metadata(args.sft_model_path)
    cli_base = (args.base_model_name_or_path or "").strip()
    base_model_name = cli_base or metadata.get("base_model_name_or_path") or "Qwen/Qwen3-4B"
    dapt_adapter_path = _coerce_optional_path(args.dapt_adapter_path) or _coerce_optional_path(
        metadata.get("dapt_adapter_path")
    )
    prompt_template = (
        metadata.get("prompt_template_prefix")
        or metadata.get("prompt_template_with_answer")
        or DEFAULT_PROMPT_TEMPLATE
    )
    if "{answer" in prompt_template:
        prompt_template = prompt_template.split("{answer", 1)[0]
        if not prompt_template.strip().endswith("### Answer:\n"):
            prompt_template = prompt_template.rstrip() + "\n### Answer:\n"

    base_model, base_adapter_path = load_base_model(base_model_name)

    if dapt_adapter_path:
        dapt_path = dapt_adapter_path
        if base_adapter_path and dapt_path.exists() and _paths_match(base_adapter_path, dapt_path):
            print("Base model already includes the specified DAPT adapter; skipping merge.")
        elif dapt_path.exists():
            print(f"Merging DAPT adapter from: {dapt_path}")
            base_model = PeftModel.from_pretrained(base_model, str(dapt_path)).merge_and_unload()
            torch.cuda.empty_cache()
        else:
            print(f"[Warning] Requested DAPT adapter was not found at: {dapt_path}")

    base_inference_model = base_model
    print(f"Loading SFT adapter from: {args.sft_model_path}")
    model = PeftModel.from_pretrained(base_model, str(args.sft_model_path))
    tokenizer = AutoTokenizer.from_pretrained(str(args.sft_model_path), trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base_inference_model.to(device)
    base_inference_model.eval()
    model.to(device)
    model.eval()

    if not args.dataset_path.exists():
        raise FileNotFoundError(f"Dataset not found at: {args.dataset_path}")

    run_seed = args.seed if args.seed is not None else random.SystemRandom().randrange(1, 10**9)
    random.seed(run_seed)
    print(f"Sampling examples with seed: {run_seed}")
    dataset = load_dataset(
        "json",
        data_files={"test": str(args.dataset_path)},
    )["test"]

    dataset = dataset.filter(
        lambda example: bool((example.get("instruction") or "").strip())
        and bool((example.get("output") or "").strip())
    )
    total_examples = len(dataset)
    if total_examples == 0:
        raise ValueError("Dataset does not contain any valid QA pairs.")
    example_count = min(args.num_examples, total_examples)
    indices = list(range(example_count))
    examples = dataset.shuffle(seed=run_seed).select(indices)

    baseline_scores: List[float] = []
    sft_scores: List[float] = []
    baseline_wins = 0
    sft_wins = 0
    ties = 0

    for idx, example in enumerate(examples, 1):
        instruction = example.get("instruction", "").strip()
        input_text = example.get("input", "").strip()
        reference = example.get("output", "").strip()
        source_doc = example.get("source_document", "Unknown Document")

        prompt = build_prompt(prompt_template, instruction, input_text)
        baseline_answer = generate_answer(
            base_inference_model,
            tokenizer,
            device,
            prompt,
            args.max_new_tokens,
            args.temperature,
            args.top_p,
        )
        sft_answer = generate_answer(
            model,
            tokenizer,
            device,
            prompt,
            args.max_new_tokens,
            args.temperature,
            args.top_p,
        )
        baseline_similarity = similarity_to_reference(baseline_answer, reference)
        sft_similarity = similarity_to_reference(sft_answer, reference)
        baseline_scores.append(baseline_similarity)
        sft_scores.append(sft_similarity)

        if sft_similarity > baseline_similarity:
            winner = "SFT model"
            sft_wins += 1
        elif baseline_similarity > sft_similarity:
            winner = "Baseline model"
            baseline_wins += 1
        else:
            winner = "Tie"
            ties += 1

        print(f"\n=== Example {idx} ===")
        print(f"Source: {source_doc}")
        print(f"Instruction:\n{instruction}")
        if input_text:
            print(f"\nInput:\n{input_text}")
        print(f"\nReference Answer:\n{reference}")
        print(f"\nBaseline Model Answer:\n{baseline_answer}")
        print(f"Baseline Similarity: {baseline_similarity:.2f}%")
        print(f"\nSFT Model Answer:\n{sft_answer}")
        print(f"SFT Similarity: {sft_similarity:.2f}%")
        print(f"Winner: {winner}")

    baseline_avg = sum(baseline_scores) / len(baseline_scores)
    sft_avg = sum(sft_scores) / len(sft_scores)
    print("\n=== Overall Comparison Summary ===")
    print(f"Examples evaluated: {len(baseline_scores)}")
    print(f"Baseline average similarity: {baseline_avg:.2f}%")
    print(f"SFT average similarity: {sft_avg:.2f}%")
    print(f"Baseline wins: {baseline_wins}")
    print(f"SFT wins: {sft_wins}")
    print(f"Ties: {ties}")


if __name__ == "__main__":
    main()
