"""Evaluation metrics, Hugging Face model scoring, and MMLU forgetting checks."""

from __future__ import annotations

import json
import os
import re

import numpy as np
from rouge_score import rouge_scorer
from tqdm import tqdm

from querycraft.config import RESULTS_DIR
from querycraft.data import SYSTEM_PROMPT, build_prompt

MMLU_SUBJECTS = ["high_school_mathematics", "computer_security", "moral_scenarios"]
MMLU_N_PER_SUBJECT = 50


def normalise_sql(sql: str) -> str:
    """Lower-case, collapse whitespace, and strip trailing semicolons."""
    sql = sql.strip().lower()
    sql = re.sub(r"\s+", " ", sql)
    return sql.rstrip(";").strip()


def strip_markdown_fences(text: str) -> str:
    """Extract SQL from markdown code fences when a model wraps its response."""
    match = re.search(r"```(?:sql)?\s*(.*?)```", text, flags=re.IGNORECASE | re.DOTALL)
    if match:
        return match.group(1).strip()
    return text.strip()


def exact_match(prediction: str, reference: str) -> bool:
    """Return True when normalized prediction and reference SQL match."""
    return normalise_sql(prediction) == normalise_sql(reference)


def compute_text_metrics(
    predictions: list[str],
    references: list[str],
) -> dict[str, float]:
    """Compute ROUGE-L mean/std and Exact Match across prediction/reference pairs."""
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=False)
    rouge_scores = [
        scorer.score(ref, pred)["rougeL"].fmeasure
        for ref, pred in zip(references, predictions)
    ]
    em_scores = [int(exact_match(pred, ref)) for pred, ref in zip(predictions, references)]
    return {
        "rouge_l_mean": float(np.mean(rouge_scores)),
        "rouge_l_std": float(np.std(rouge_scores)),
        "exact_match": float(np.mean(em_scores)),
    }


def generate_sql(
    model,
    tokenizer,
    question: str,
    context: str,
    max_new_tokens: int = 150,
    device: str = "cuda",
) -> str:
    """Generate a SQL query with a Hugging Face causal LM."""
    import torch

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_prompt(question, context)},
    ]
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(prompt, return_tensors="pt").to(device)

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=1.0,
            pad_token_id=tokenizer.eos_token_id,
        )

    new_tokens = output_ids[0, inputs["input_ids"].shape[1] :]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


def evaluate_model(
    model,
    tokenizer,
    eval_rows: list[dict],
    device: str = "cuda",
    label: str = "model",
) -> dict:
    """Run a Hugging Face model on eval_rows and compute ROUGE-L and Exact Match."""
    predictions, references = [], []
    for row in tqdm(eval_rows, desc=f"Evaluating [{label}]"):
        pred = generate_sql(
            model,
            tokenizer,
            question=row["question"],
            context=row["context"],
            device=device,
        )
        predictions.append(pred)
        references.append(row["answer"].strip())

    metrics = compute_text_metrics(predictions, references)
    results = {
        "label": label,
        "n_samples": len(eval_rows),
        **metrics,
        "predictions": predictions,
        "references": references,
    }

    print(f"\n[{label}] Results on {results['n_samples']} samples:")
    print(f"  ROUGE-L     : {results['rouge_l_mean']:.4f} ± {results['rouge_l_std']:.4f}")
    print(f"  Exact Match : {results['exact_match']:.4f}")
    return results


def load_mmlu_subset() -> list[dict]:
    """Load the 3-subject MMLU subset used for catastrophic-forgetting checks."""
    from datasets import load_dataset as _load_dataset

    rows = []
    for subject in MMLU_SUBJECTS:
        ds = _load_dataset("cais/mmlu", subject, split="test")
        n = min(MMLU_N_PER_SUBJECT, len(ds))
        for i in range(n):
            rows.append(
                {
                    "question": ds[i]["question"],
                    "choices": ds[i]["choices"],
                    "answer": ds[i]["answer"],
                    "subject": subject,
                }
            )
    print(f"MMLU subset loaded: {len(rows)} rows across {len(MMLU_SUBJECTS)} subjects")
    return rows


def evaluate_mmlu(model, tokenizer, mmlu_rows: list[dict], device: str = "cuda") -> dict:
    """Evaluate multiple-choice MMLU accuracy via log-likelihood scoring."""
    import torch

    choices_letters = ["A", "B", "C", "D"]
    correct = 0
    subject_correct: dict[str, list[int]] = {s: [] for s in MMLU_SUBJECTS}

    model.eval()
    for row in tqdm(mmlu_rows, desc="MMLU evaluation"):
        prompt = (
            f"Question: {row['question']}\n"
            + "\n".join(
                f"{letter}. {choice}"
                for letter, choice in zip(choices_letters, row["choices"])
            )
            + "\nAnswer:"
        )

        best_choice, best_ll = -1, float("-inf")
        for idx, letter in enumerate(choices_letters):
            full = prompt + f" {letter}"
            enc = tokenizer(full, return_tensors="pt").to(device)
            with torch.no_grad():
                out = model(**enc, labels=enc["input_ids"])
            ll = -out.loss.item()
            if ll > best_ll:
                best_ll, best_choice = ll, idx

        is_correct = int(best_choice == row["answer"])
        correct += is_correct
        subject_correct[row["subject"]].append(is_correct)

    per_subject = {s: float(np.mean(v)) for s, v in subject_correct.items() if v}
    overall = correct / len(mmlu_rows)

    print(f"\nMMLU accuracy: {overall:.4f}")
    for subj, acc in per_subject.items():
        print(f"  {subj}: {acc:.4f}")

    return {"overall_accuracy": overall, "per_subject": per_subject}


def save_results(results: dict, filename: str) -> str:
    """Persist evaluation metrics (excluding bulky prediction lists) to RESULTS_DIR."""
    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, filename)
    excluded = {"predictions", "predictions_clean", "references"}
    to_save = {k: v for k, v in results.items() if k not in excluded}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(to_save, f, indent=2)
    print(f"Results saved to {path}")
    return path


def print_comparison(baseline: dict, finetuned: dict) -> None:
    """Print a side-by-side comparison table for baseline vs. fine-tuned runs."""
    print("\n" + "=" * 55)
    print(f"{'Metric':<20} {'Baseline':>15} {'Fine-tuned':>15}")
    print("-" * 55)
    for key in ("rouge_l_mean", "exact_match"):
        b = baseline.get(key, 0.0)
        f = finetuned.get(key, 0.0)
        delta = f - b
        sign = "+" if delta >= 0 else ""
        print(f"{key:<20} {b:>15.4f} {f:>15.4f}  ({sign}{delta:.4f})")
    print("=" * 55)
