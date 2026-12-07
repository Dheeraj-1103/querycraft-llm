"""Local Ollama Text-to-SQL inference and baseline evaluation."""

from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request

import matplotlib.pyplot as plt
from tqdm import tqdm

from querycraft.config import OLLAMA_MODEL, OLLAMA_URL, RESULTS_DIR
from querycraft.data import SYSTEM_PROMPT, build_prompt, load_validation_rows
from querycraft.metrics import compute_text_metrics, save_results, strip_markdown_fences


def check_ollama(ollama_url: str = OLLAMA_URL, model: str = OLLAMA_MODEL) -> None:
    """Verify Ollama server reachability and confirm the requested model exists."""
    url = f"{ollama_url.rstrip('/')}/api/tags"
    try:
        with urllib.request.urlopen(url, timeout=10) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.URLError as exc:
        raise RuntimeError(
            f"Cannot connect to Ollama at {ollama_url}. Start it with `ollama serve`."
        ) from exc

    available = [m.get("name") for m in data.get("models", [])]
    if model not in available:
        raise RuntimeError(
            f"Model '{model}' not found in Ollama. Available models: {available}"
        )


def generate_sql_ollama(
    question: str,
    context: str,
    model: str = OLLAMA_MODEL,
    ollama_url: str = OLLAMA_URL,
    max_tokens: int = 150,
) -> str:
    """Generate a single SQL query deterministically via Ollama's /api/chat API."""
    payload = {
        "model": model,
        "stream": False,
        "options": {"temperature": 0.0, "num_predict": max_tokens},
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_prompt(question, context)},
        ],
    }
    req = urllib.request.Request(
        f"{ollama_url.rstrip('/')}/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    return body["message"]["content"].strip()


def run_ollama_eval(
    model: str = OLLAMA_MODEL,
    ollama_url: str = OLLAMA_URL,
    n_samples: int = 50,
) -> dict:
    """Evaluate a local Ollama model on the validation split and save outputs."""
    check_ollama(ollama_url, model)
    print(f"Ollama ready. Using model: {model}")

    eval_rows = load_validation_rows(n_samples=n_samples)
    print(f"Loaded {len(eval_rows)} validation rows")

    predictions_raw, predictions_clean, references = [], [], []
    t_start = time.time()
    for row in tqdm(eval_rows, desc=f"Evaluating [{model}]"):
        raw_pred = generate_sql_ollama(
            question=row["question"],
            context=row["context"],
            model=model,
            ollama_url=ollama_url,
        )
        predictions_raw.append(raw_pred)
        predictions_clean.append(strip_markdown_fences(raw_pred))
        references.append(row["answer"].strip())

    elapsed = time.time() - t_start
    raw_metrics = compute_text_metrics(predictions_raw, references)
    clean_metrics = compute_text_metrics(predictions_clean, references)

    results = {
        "label": f"ollama-{model}",
        "model": model,
        "n_samples": len(eval_rows),
        "elapsed_seconds": round(elapsed, 2),
        "avg_seconds_per_sample": round(elapsed / max(len(eval_rows), 1), 2),
        **raw_metrics,
        "clean_rouge_l_mean": clean_metrics["rouge_l_mean"],
        "clean_rouge_l_std": clean_metrics["rouge_l_std"],
        "clean_exact_match": clean_metrics["exact_match"],
        "predictions": predictions_raw,
        "predictions_clean": predictions_clean,
        "references": references,
    }

    safe_model = re.sub(r"[^a-zA-Z0-9._-]+", "_", model)
    save_results(results, f"ollama_{safe_model}_baseline.json")

    os.makedirs(RESULTS_DIR, exist_ok=True)
    pred_lens = [len(p.split()) for p in predictions_clean]
    ref_lens = [len(r.split()) for r in references]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.scatter(ref_lens, pred_lens, alpha=0.4, s=16, color="steelblue")
    lim = max(max(ref_lens, default=1), max(pred_lens, default=1), 1)
    ax.plot([0, lim], [0, lim], "r--", linewidth=1, label="perfect match")
    ax.set_xlabel("Reference length (words)")
    ax.set_ylabel("Predicted length (words)")
    ax.set_title(f"Ollama ({model}) baseline: reference vs predicted SQL length")
    ax.legend()
    plt.tight_layout()
    plot_path = os.path.join(RESULTS_DIR, f"ollama_{safe_model}_length_scatter.png")
    plt.savefig(plot_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"Plot saved to {plot_path}")

    print(f"\n[{results['label']}] Results on {results['n_samples']} samples ({results['elapsed_seconds']}s):")
    print(f"  Raw ROUGE-L       : {results['rouge_l_mean']:.4f} ± {results['rouge_l_std']:.4f}")
    print(f"  Raw Exact Match   : {results['exact_match']:.4f}")
    print(f"  Clean ROUGE-L     : {results['clean_rouge_l_mean']:.4f} ± {results['clean_rouge_l_std']:.4f}")
    print(f"  Clean Exact Match : {results['clean_exact_match']:.4f}")

    return results
