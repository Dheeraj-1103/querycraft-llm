"""Stage 1: Download, split, format, and filter b-mc2/sql-create-context."""

from __future__ import annotations

import os
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib.pyplot as plt
from transformers import AutoTokenizer

from querycraft.config import (
    BASE_MODEL_ID,
    DATASET_SPLIT_SEED,
    MAX_SEQ_LENGTH,
    PROCESSED_DATA_DIR,
    RESULTS_DIR,
)
from querycraft.data import (
    filter_long_sequences,
    format_as_chat,
    load_raw_dataset,
    prepare_dataset,
)


def main() -> None:
    random.seed(DATASET_SPLIT_SEED)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    raw_dataset = load_raw_dataset()
    train_df = raw_dataset["train"].to_pandas()
    train_df["q_len"] = train_df["question"].str.split().str.len()
    train_df["a_len"] = train_df["answer"].str.split().str.len()
    train_df["c_len"] = train_df["context"].str.split().str.len()

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, col, title in zip(
        axes,
        ["q_len", "a_len", "c_len"],
        ["Question length (words)", "Answer length (words)", "Context length (words)"],
    ):
        train_df[col].clip(upper=train_df[col].quantile(0.99)).hist(
            ax=ax, bins=40, color="steelblue", edgecolor="white"
        )
        ax.set_title(title)
        ax.set_xlabel("words")
        ax.set_ylabel("count")

    plt.suptitle("Dataset length distributions", y=1.02, fontsize=13)
    plt.tight_layout()
    plt.savefig(
        os.path.join(RESULTS_DIR, "dataset_length_distributions.png"),
        dpi=120,
        bbox_inches="tight",
    )
    plt.close(fig)

    print(f"Loading tokenizer: {BASE_MODEL_ID}")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    sample = format_as_chat(raw_dataset["train"][0], tokenizer)
    print("=== Sample formatted row ===\n", sample["text"][:400], "...")

    dataset = prepare_dataset(tokenizer=tokenizer, save=True)
    dataset_filtered = filter_long_sequences(dataset, tokenizer)
    dataset_filtered.save_to_disk(PROCESSED_DATA_DIR)
    print(f"Saved filtered dataset to {PROCESSED_DATA_DIR}")


if __name__ == "__main__":
    main()
