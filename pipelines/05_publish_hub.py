"""Stage 5: Merge LoRA adapter into float16 weights and push to Hugging Face Hub."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from huggingface_hub import HfApi, login
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from querycraft.config import ADAPTER_DIR, BASE_MODEL_ID, HF_REPO_ID, RESULTS_DIR
from querycraft.metrics import generate_sql


def main() -> None:
    if not os.getenv("HF_TOKEN"):
        login()

    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(ADAPTER_DIR, trust_remote_code=True)
    merged_model = PeftModel.from_pretrained(base_model, ADAPTER_DIR).merge_and_unload()

    demo_q = "What is the total revenue for Q1 2024?"
    demo_c = "CREATE TABLE sales (id INTEGER PRIMARY KEY, quarter TEXT, year INTEGER, revenue REAL);"
    print("Post-merge sample:", generate_sql(merged_model, tokenizer, demo_q, demo_c))

    merged_dir = "./outputs/merged_model"
    os.makedirs(merged_dir, exist_ok=True)
    merged_model.save_pretrained(merged_dir, safe_serialization=True)
    tokenizer.save_pretrained(merged_dir)

    merged_model.push_to_hub(HF_REPO_ID, private=False)
    tokenizer.push_to_hub(HF_REPO_ID)

    with open(os.path.join(RESULTS_DIR, "baseline_results.json"), encoding="utf-8") as f:
        baseline = json.load(f)
    with open(os.path.join(RESULTS_DIR, "finetuned_results.json"), encoding="utf-8") as f:
        finetuned = json.load(f)

    card_path = os.path.join(merged_dir, "README.md")
    with open(card_path, "w", encoding="utf-8") as f:
        f.write(
            f"# {HF_REPO_ID.split('/')[-1]}\n\n"
            f"Fine-tuned `{BASE_MODEL_ID}` on `b-mc2/sql-create-context` using QLoRA.\n\n"
            f"- Baseline ROUGE-L: {baseline['rouge_l_mean']:.4f} | Fine-tuned: {finetuned['rouge_l_mean']:.4f}\n"
            f"- Baseline Exact Match: {baseline['exact_match']:.4f} | Fine-tuned: {finetuned['exact_match']:.4f}\n"
        )

    HfApi().upload_file(
        path_or_fileobj=card_path,
        path_in_repo="README.md",
        repo_id=HF_REPO_ID,
        repo_type="model",
    )
    print(f"Published to https://huggingface.co/{HF_REPO_ID}")


if __name__ == "__main__":
    main()
