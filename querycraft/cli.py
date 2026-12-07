"""Unified CLI entrypoint for QueryCraft LLM."""

from __future__ import annotations

import argparse
import runpy
from pathlib import Path

from querycraft.config import OLLAMA_MODEL, OLLAMA_URL
from querycraft.ollama_eval import check_ollama, generate_sql_ollama, run_ollama_eval
from querycraft.metrics import strip_markdown_fences

PIPELINES_DIR = Path(__file__).resolve().parent.parent / "pipelines"

STAGE_SCRIPTS = {
    "prepare": "01_prepare_data.py",
    "eval-baseline": "02_eval_baseline.py",
    "train": "03_train_qlora.py",
    "eval-finetuned": "04_eval_compare.py",
    "publish": "05_publish_hub.py",
}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="querycraft",
        description="QueryCraft LLM — Text-to-SQL QLoRA training & benchmarking CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    for stage in STAGE_SCRIPTS:
        sub.add_parser(stage, help=f"Run pipeline stage: {stage}")

    ollama_p = sub.add_parser("eval-ollama", help="Run local SQL benchmark via Ollama")
    ollama_p.add_argument("--model", default=OLLAMA_MODEL, help="Ollama model name")
    ollama_p.add_argument("--ollama-url", default=OLLAMA_URL, help="Ollama server URL")
    ollama_p.add_argument("--n-samples", type=int, default=50, help="Validation rows to evaluate")

    infer_p = sub.add_parser("infer-ollama", help="Generate SQL for a single question via Ollama")
    infer_p.add_argument("--question", required=True, help="Natural language question")
    infer_p.add_argument("--schema", required=True, help="CREATE TABLE SQL schema")
    infer_p.add_argument("--model", default=OLLAMA_MODEL, help="Ollama model name")
    infer_p.add_argument("--ollama-url", default=OLLAMA_URL, help="Ollama server URL")

    args = parser.parse_args(argv)

    if args.command == "eval-ollama":
        run_ollama_eval(model=args.model, ollama_url=args.ollama_url, n_samples=args.n_samples)
        return

    if args.command == "infer-ollama":
        check_ollama(args.ollama_url, args.model)
        raw = generate_sql_ollama(
            question=args.question,
            context=args.schema,
            model=args.model,
            ollama_url=args.ollama_url,
        )
        print(strip_markdown_fences(raw))
        return

    script_path = PIPELINES_DIR / STAGE_SCRIPTS[args.command]
    runpy.run_path(str(script_path), run_name="__main__")


if __name__ == "__main__":
    main()
