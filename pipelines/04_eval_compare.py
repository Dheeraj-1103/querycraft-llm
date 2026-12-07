"""Stage 4: Evaluate fine-tuned adapter, compare vs baseline, and check MMLU."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from querycraft.config import (
    ADAPTER_DIR,
    BASE_MODEL_ID,
    BNB_4BIT_COMPUTE_DTYPE,
    BNB_4BIT_QUANT_TYPE,
    BNB_USE_DOUBLE_QUANT,
    EVAL_SAMPLE_SIZE,
    LOAD_IN_4BIT,
    RESULTS_DIR,
)
from querycraft.data import load_validation_rows
from querycraft.metrics import (
    evaluate_mmlu,
    evaluate_model,
    load_mmlu_subset,
    print_comparison,
    save_results,
)


def main() -> None:
    os.makedirs(RESULTS_DIR, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    eval_rows = load_validation_rows(n_samples=EVAL_SAMPLE_SIZE)
    tokenizer = AutoTokenizer.from_pretrained(ADAPTER_DIR, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=LOAD_IN_4BIT,
        bnb_4bit_compute_dtype=getattr(torch, BNB_4BIT_COMPUTE_DTYPE),
        bnb_4bit_quant_type=BNB_4BIT_QUANT_TYPE,
        bnb_4bit_use_double_quant=BNB_USE_DOUBLE_QUANT,
    )
    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
    )
    ft_model = PeftModel.from_pretrained(base_model, ADAPTER_DIR)
    ft_model.eval()

    ft_results = evaluate_model(
        model=ft_model,
        tokenizer=tokenizer,
        eval_rows=eval_rows,
        device=device,
        label="fine-tuned",
    )
    save_results(ft_results, "finetuned_results.json")

    with open(os.path.join(RESULTS_DIR, "baseline_results.json"), encoding="utf-8") as f:
        baseline_results = json.load(f)

    print_comparison(baseline_results, ft_results)

    metrics = ["rouge_l_mean", "exact_match"]
    labels = ["ROUGE-L", "Exact Match"]
    x = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(x - width / 2, [baseline_results[m] for m in metrics], width, label="Baseline", color="steelblue")
    ax.bar(x + width / 2, [ft_results[m] for m in metrics], width, label="Fine-tuned", color="coral")
    ax.set_ylabel("Score")
    ax.set_title("Baseline vs Fine-tuned: SQL Generation Metrics")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1)
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "baseline_vs_finetuned.png"), dpi=120, bbox_inches="tight")
    plt.close(fig)

    mmlu_rows = load_mmlu_subset()
    ft_mmlu = evaluate_mmlu(ft_model, tokenizer, mmlu_rows, device=device)
    save_results(ft_mmlu, "finetuned_mmlu_results.json")

    baseline_mmlu_path = os.path.join(RESULTS_DIR, "baseline_mmlu_results.json")
    baseline_mmlu = (
        json.load(open(baseline_mmlu_path, encoding="utf-8"))
        if os.path.exists(baseline_mmlu_path)
        else None
    )

    summary_df = pd.DataFrame(
        {
            "Metric": ["ROUGE-L", "Exact Match", "MMLU Overall"],
            "Baseline": [
                f"{baseline_results['rouge_l_mean']:.4f}",
                f"{baseline_results['exact_match']:.4f}",
                f"{baseline_mmlu['overall_accuracy']:.4f}" if baseline_mmlu else "N/A",
            ],
            "Fine-tuned": [
                f"{ft_results['rouge_l_mean']:.4f}",
                f"{ft_results['exact_match']:.4f}",
                f"{ft_mmlu['overall_accuracy']:.4f}",
            ],
        }
    )
    summary_df.to_csv(os.path.join(RESULTS_DIR, "final_summary.csv"), index=False)
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
