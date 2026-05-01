# -*- coding: utf-8 -*-
"""
Diagnostic utilities for validating the Domain-Adaptive Pretraining (DAPT) run.

The helpers defined here can either (a) load the final LoRA adapter and execute
several prompt-driven checks (`test_trained_model`) or (b) compare generations
between the frozen base model and the LoRA-adapted model (`compare_with_base_model`).

Both flows are deliberately lightweight: the script resolves the model paths
relative to its own directory, protects against missing checkpoints, and prints
rich console output so experiments can be inspected without a notebook.
"""

import os
import argparse
import re
from pathlib import Path
from typing import List, Optional, Tuple

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline


SCRIPT_DIR = Path(__file__).resolve().parent
BASE_MODEL_NAME = "Qwen/Qwen3-4B"
ADAPTER_MODEL_PATH = SCRIPT_DIR / "geotechnical_model_qwen_lora" / "final"
DEFAULT_REFERENCE_TXT_PATH = Path(r"C:\Users\HKC\OneDrive\桌面\FYP\DAPT\cleandata_test.txt")
TOKEN_PATTERN = re.compile(r"[a-z0-9]+")
SPACE_PATTERN = re.compile(r"\s+")


def _load_base_model(base_model_name: str) -> AutoModelForCausalLM:
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    return AutoModelForCausalLM.from_pretrained(
        base_model_name,
        trust_remote_code=True,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
    )


def _load_tokenizer(base_model_name: str):
    tokenizer = AutoTokenizer.from_pretrained(base_model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def _prepare_model_pair(
    base_model_name: str,
    adapter_model_path: Path,
) -> Tuple[AutoModelForCausalLM, AutoModelForCausalLM]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32

    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        trust_remote_code=True,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
    ).to(device)

    adapted_base = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        trust_remote_code=True,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
    )
    adapted_model = PeftModel.from_pretrained(adapted_base, str(adapter_model_path)).to(device)
    return base_model, adapted_model


def _normalize_text(text: str) -> str:
    return SPACE_PATTERN.sub(" ", text.lower()).strip()


def _tokenize(text: str) -> List[str]:
    return TOKEN_PATTERN.findall(text.lower())


def _jaccard_similarity(tokens_a: List[str], tokens_b: List[str]) -> float:
    set_a = set(tokens_a)
    set_b = set(tokens_b)
    if not set_a and not set_b:
        return 1.0
    if not set_a or not set_b:
        return 0.0
    return len(set_a & set_b) / len(set_a | set_b)


def _overlap_ratio(answer_tokens: List[str], reference_tokens: List[str]) -> float:
    if not answer_tokens:
        return 0.0
    reference_set = set(reference_tokens)
    overlap = sum(1 for t in answer_tokens if t in reference_set)
    return overlap / len(answer_tokens)


def _similarity_to_reference(answer: str, reference: str) -> float:
    answer_tokens = _tokenize(_normalize_text(answer))
    reference_tokens = _tokenize(_normalize_text(reference))
    overlap = _overlap_ratio(answer_tokens, reference_tokens)
    jac = _jaccard_similarity(answer_tokens, reference_tokens)
    return (0.75 * overlap + 0.25 * jac) * 100.0


def _load_reference_text(reference_txt_path: Optional[Path]) -> Optional[str]:
    if reference_txt_path is None:
        return None
    if not reference_txt_path.exists():
        print(f"[Warning] Reference TXT not found: {reference_txt_path}")
        return None
    return reference_txt_path.read_text(encoding="utf-8", errors="ignore")


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Compare base and DAPT model outputs.")
    parser.add_argument(
        "--reference_txt",
        type=Path,
        default=DEFAULT_REFERENCE_TXT_PATH,
        help="Optional clean TXT reference path used for similarity scoring.",
    )
    return parser


def test_trained_model() -> None:
    """Test the domain-adaptively pre-trained model."""
    print("--- Testing Domain-Adaptive Pre-Trained Model ---")

    adapter_model_path = ADAPTER_MODEL_PATH
    if not adapter_model_path.exists():
        print(f"Error: Cannot find model path '{adapter_model_path}'.")
        print("Please ensure that model training is completed and saved correctly.")
        return

    try:
        base_model = _load_base_model(BASE_MODEL_NAME)
        model = PeftModel.from_pretrained(base_model, str(adapter_model_path))
        tokenizer = _load_tokenizer(BASE_MODEL_NAME)

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = model.to(device).eval()

        print("\nModel loading completed!")
        print(f"Base model: {BASE_MODEL_NAME}")
        print(f"Adapter path: {adapter_model_path}")
        print(f"Model parameters: {model.num_parameters():,}")

        test_prompts = [
           "According to the Rankine state of plastic equilibrium for a wall with a level backfill, the coefficient of active earth pressure (K_a) expressed in terms of the effective friction angle (\phi') is calculated by the equation",
           "Based on the HKIE-GD Report (2003) guidelines for loose fill slopes, the recommended design effective friction angle at the onset of liquefaction (\phi'_{mob}) is",
           "In the classification of soil plasticity according to the liquid limit (w_L), a soil is categorized as having 'High Plasticity' (H) if its liquid limit falls within the range of",
        ]

        print("\n--- Model Generation Test ---")
        for i, prompt in enumerate(test_prompts, 1):
            print(f"\nTest {i}: {prompt}")
            inputs = tokenizer.encode(prompt, return_tensors="pt").to(device)

            with torch.no_grad():
                outputs = model.generate(
                    inputs,
                    max_new_tokens=100,
                    temperature=0,
                    top_p=0.9,
                    do_sample=False,
                    pad_token_id=tokenizer.eos_token_id,
                )

            generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True).strip()
            print(f"Generated result: {generated_text}")

        print("\n--- Model Fill-in-the-Blank Test ---")
        fill_mask_pipeline = pipeline(
            "text-generation",
            model=model,
            tokenizer=tokenizer,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            device=0 if torch.cuda.is_available() else -1,
        )

        masked_sentences = [
            "In geotechnical engineering, {} is an important foundation treatment method.",
            "The {} characteristics of soil are very important for construction engineering.",
        ]

        for i, sentence_template in enumerate(masked_sentences, 1):
            print(f"\nFill-in-the-blank test {i}: {sentence_template.format('[MASK]')}")
            prompt = sentence_template.split("{")[0]
            result = fill_mask_pipeline(
                prompt,
                max_new_tokens=50,
                temperature=0.7,
                do_sample=True,
            )
            continuation = result[0]["generated_text"].strip()
            print(f"Continuation result: {continuation}")

    except Exception as e:
        print(f"Error loading or testing model: {e}")
        import traceback

        traceback.print_exc()


def compare_with_base_model(reference_txt_path: Optional[Path] = None) -> None:
    """Compare model generations before and after adapting with LoRA weights."""
    print("\n--- Comparing Base Model and Trained Model ---")

    adapter_model_path = ADAPTER_MODEL_PATH
    if not adapter_model_path.exists():
        print(f"Error: Cannot find model path '{adapter_model_path}'.")
        return

    try:
        base_model, adapted_model = _prepare_model_pair(BASE_MODEL_NAME, adapter_model_path)
        tokenizer = _load_tokenizer(BASE_MODEL_NAME)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        base_params = base_model.num_parameters()
        adapted_params = adapted_model.num_parameters()
        trainable_params = sum(p.numel() for n, p in adapted_model.named_parameters() if "lora_" in n)

        print(f"Base model parameters: {base_params:,}")
        print(f"Trained model total parameters: {adapted_params:,}")
        print(f"Trainable parameters: {trainable_params:,}")
        print(f"Parameter increase ratio: {trainable_params / base_params * 100:.4f}%")

        test_prompts = [
           "According to the Rankine state of plastic equilibrium for a wall with a level backfill, the coefficient of active earth pressure (K_a) expressed in terms of the effective friction angle (\phi') is calculated by the equation",
           "Based on the HKIE-GD Report (2003) guidelines for loose fill slopes, the recommended design effective friction angle at the onset of liquefaction (\phi'_{mob}) is",
           "In the classification of soil plasticity according to the liquid limit (w_L), a soil is categorized as having 'High Plasticity' (H) if its liquid limit falls within the range of",
        ]

        tokenizer.lang = "en"
        reference_text = _load_reference_text(reference_txt_path)
        base_scores: List[float] = []
        adapted_scores: List[float] = []
        base_wins = 0
        adapted_wins = 0
        ties = 0

        print("\n--- Model Generation Comparison ---")
        for i, prompt in enumerate(test_prompts, 1):
            print(f"\nTest {i}: {prompt}")
            inputs = tokenizer.encode(prompt, return_tensors="pt").to(device)

            print("\n[Base Model Generation Result]")
            with torch.no_grad():
                base_outputs = base_model.generate(
                    inputs,
                    max_new_tokens=300,
                    temperature=0.7,
                    top_p=0.9,
                    do_sample=True,
                    pad_token_id=tokenizer.eos_token_id,
                )
            base_generated_text = tokenizer.decode(base_outputs[0], skip_special_tokens=True).strip()
            print(base_generated_text)

            print("\n[Trained Model Generation Result]")
            with torch.no_grad():
                adapted_outputs = adapted_model.generate(
                    inputs,
                    max_new_tokens=300,
                    temperature=0.7,
                    top_p=0.9,
                    do_sample=True,
                    pad_token_id=tokenizer.eos_token_id,
                )
            adapted_generated_text = tokenizer.decode(adapted_outputs[0], skip_special_tokens=True).strip()
            print(adapted_generated_text)

            if reference_text is not None:
                base_similarity = _similarity_to_reference(base_generated_text, reference_text)
                adapted_similarity = _similarity_to_reference(adapted_generated_text, reference_text)
                base_scores.append(base_similarity)
                adapted_scores.append(adapted_similarity)
                print(f"\nBase Similarity vs clean TXT: {base_similarity:.2f}%")
                print(f"DAPT Similarity vs clean TXT: {adapted_similarity:.2f}%")
                if adapted_similarity > base_similarity:
                    print("Winner: DAPT model")
                    adapted_wins += 1
                elif base_similarity > adapted_similarity:
                    print("Winner: Base model")
                    base_wins += 1
                else:
                    print("Winner: Tie")
                    ties += 1
            else:
                inter_similarity = _similarity_to_reference(base_generated_text, adapted_generated_text)
                print(
                    f"\nBase/DAPT output similarity: {inter_similarity:.2f}% "
                    "(reference TXT not provided)"
                )

            print("-" * 50)

        if base_scores and adapted_scores:
            base_avg = sum(base_scores) / len(base_scores)
            adapted_avg = sum(adapted_scores) / len(adapted_scores)
            print("\n=== Overall Similarity Summary ===")
            print(f"Examples evaluated: {len(base_scores)}")
            print(f"Base average similarity: {base_avg:.2f}%")
            print(f"DAPT average similarity: {adapted_avg:.2f}%")
            print(f"Base wins: {base_wins}")
            print(f"DAPT wins: {adapted_wins}")
            print(f"Ties: {ties}")

        del base_model, adapted_model, tokenizer

    except Exception as e:
        print(f"Error comparing models: {e}")
        import traceback

        traceback.print_exc()


if __name__ == "__main__":
    args = _build_arg_parser().parse_args()
    # test_trained_model()
    compare_with_base_model(args.reference_txt)
