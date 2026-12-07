"""Stage 2: Evaluate the unmodified base model (4-bit NF4) on validation rows."""

from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib.pyplot as plt
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from querycraft.config import (
    BASE_MODEL_ID,
    BNB_4BIT_COMPUTE_DTYPE,
    BNB_4BIT_QUANT_TYPE,
    BNB_USE_DOUBLE_QUANT,
    EVAL_SAMPLE_SIZE,
    LOAD_IN_4BIT,
    RESULTS_DIR,
)
from querycraft.data import load_validation_rows
from querycraft.metrics import evaluate_mmlu, evaluate_model, load_mmlu_subset, save_results


def main() -> None:
    os.makedirs(RESULTS_DIR, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=LOAD_IN_4BIT,
        bnb_4bit_compute_dtype=getattr(torch, BNB_4BIT_COMPUTE_DTYPE),
        bnb_4bit_quant_type=BNB_4BIT_QUANT_TYPE,
        bnb_4bit_use_double_quant=BNB_USE_DOUBLE_QUANT,
    )
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()

    eval_rows = load_validation_rows(n_samples=EVAL_SAMPLE_SIZE)
    baseline_results = evaluate_model(
        model=model,
        tokenizer=tokenizer,
        eval_rows=eval_rows,
        device=device,
        label="baseline",
    )
    save_results(baseline_results, "baseline_results.json")

    pred_lens = [len(p.split()) for p in baseline_results["predictions"]]
    ref_lens = [len(r.split()) for r in baseline_results["references"]]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.scatter(ref_lens, pred_lens, alpha=0.3, s=10, color="steelblue")
    lim = max(max(ref_lens), max(pred_lens), 1)
    ax.plot([0, lim], [0, lim], "r--", linewidth=1, label="perfect match")
    ax.set_xlabel("Reference length (words)")
    ax.set_ylabel("Predicted length (words)")
    ax.set_title("Baseline: reference vs predicted SQL length")
    ax.legend()
    plt.tight_layout()
    plt.savefig(
        os.path.join(RESULTS_DIR, "baseline_length_scatter.png"),
        dpi=120,
        bbox_inches="tight",
    )
    plt.close(fig)

    mmlu_rows = load_mmlu_subset()
    baseline_mmlu = evaluate_mmlu(model, tokenizer, mmlu_rows, device=device)
    save_results(baseline_mmlu, "baseline_mmlu_results.json")


if __name__ == "__main__":
    main()
