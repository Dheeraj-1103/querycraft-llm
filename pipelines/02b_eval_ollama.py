"""Stage 2b: Run local Text-to-SQL baseline benchmark via Ollama."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from querycraft.config import OLLAMA_MODEL, OLLAMA_URL
from querycraft.metrics import strip_markdown_fences
from querycraft.ollama_eval import generate_sql_ollama, run_ollama_eval


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate an Ollama model on Text-to-SQL.")
    parser.add_argument("--model", default=OLLAMA_MODEL, help="Ollama model name")
    parser.add_argument("--ollama-url", default=OLLAMA_URL, help="Ollama server URL")
    parser.add_argument("--n-samples", type=int, default=50, help="Validation rows to evaluate")
    args = parser.parse_args()

    results = run_ollama_eval(
        model=args.model,
        ollama_url=args.ollama_url,
        n_samples=args.n_samples,
    )

    print("\n=== Custom Inference Check ===")
    demo_q = "How many employees are in the sales department?"
    demo_c = "CREATE TABLE employees (id INT, name TEXT, department TEXT, salary REAL);"
    demo_pred = strip_markdown_fences(
        generate_sql_ollama(demo_q, demo_c, model=args.model, ollama_url=args.ollama_url)
    )
    print(f"Question  : {demo_q}")
    print(f"Schema    : {demo_c}")
    print(f"Predicted : {demo_pred}")
    print(f"Evaluated : {results['n_samples']} validation samples")


if __name__ == "__main__":
    main()
