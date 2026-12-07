"""Dataset loading, chat prompt construction, and sequence-length filtering."""

from __future__ import annotations

import os
from datasets import DatasetDict, load_dataset, load_from_disk

from querycraft.config import (
    DATASET_NAME,
    DATASET_SPLIT_SEED,
    EVAL_SAMPLE_SIZE,
    MAX_SEQ_LENGTH,
    PROCESSED_DATA_DIR,
    VAL_SIZE,
)

SYSTEM_PROMPT = (
    "You are an expert SQL assistant. "
    "Given a natural language question and the relevant database schema, "
    "write a single correct SQL query that answers the question. "
    "Return only the SQL query with no explanation."
)


def build_prompt(question: str, context: str) -> str:
    """Format the user-turn schema + question prompt without chat special tokens."""
    return (
        f"Given the following SQL tables:\n\n"
        f"{context.strip()}\n\n"
        f"Write a SQL query to answer: {question.strip()}"
    )


def format_as_chat(row: dict, tokenizer=None) -> dict[str, str]:
    """Convert a (question, context, answer) row into model chat template text."""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_prompt(row["question"], row["context"])},
        {"role": "assistant", "content": row["answer"].strip()},
    ]

    if tokenizer is not None:
        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False,
        )
    else:
        text = (
            f"<|system|>\n{SYSTEM_PROMPT}\n"
            f"<|user|>\n{build_prompt(row['question'], row['context'])}\n"
            f"<|assistant|>\n{row['answer'].strip()}"
        )

    return {"text": text}


def load_raw_dataset() -> DatasetDict:
    """Download and return the raw Text-to-SQL dataset from Hugging Face Hub."""
    print(f"Loading dataset: {DATASET_NAME}")
    dataset = load_dataset(DATASET_NAME)
    print(f"  train rows : {len(dataset['train']):,}")
    return dataset


def load_validation_rows(n_samples: int | None = None) -> list[dict]:
    """Load the deterministic validation split rows used across all benchmarks."""
    raw_val = load_dataset(DATASET_NAME, split="train").train_test_split(
        test_size=VAL_SIZE, seed=DATASET_SPLIT_SEED
    )["test"]
    limit = len(raw_val) if n_samples is None else min(n_samples, len(raw_val))
    return [raw_val[i] for i in range(limit)]


def prepare_dataset(tokenizer=None, save: bool = True) -> DatasetDict:
    """Split train/validation, format into chat text, and optionally save to disk."""
    raw = load_raw_dataset()
    split = raw["train"].train_test_split(
        test_size=VAL_SIZE, seed=DATASET_SPLIT_SEED
    )
    dataset = DatasetDict({"train": split["train"], "validation": split["test"]})

    print(f"  train      : {len(dataset['train']):,}")
    print(f"  validation : {len(dataset['validation']):,}")

    dataset = dataset.map(
        lambda row: format_as_chat(row, tokenizer),
        remove_columns=dataset["train"].column_names,
        desc="Formatting",
    )

    if save:
        os.makedirs(PROCESSED_DATA_DIR, exist_ok=True)
        dataset.save_to_disk(PROCESSED_DATA_DIR)
        print(f"  saved to   : {PROCESSED_DATA_DIR}")

    return dataset


def load_processed_dataset() -> DatasetDict:
    """Load the preprocessed dataset from disk."""
    return load_from_disk(PROCESSED_DATA_DIR)


def get_eval_sample(dataset: DatasetDict, split: str = "validation"):
    """Return the fixed-size evaluation subsample from a DatasetDict split."""
    n = min(EVAL_SAMPLE_SIZE, len(dataset[split]))
    return dataset[split].select(range(n))


def filter_long_sequences(dataset: DatasetDict, tokenizer) -> DatasetDict:
    """Drop rows whose tokenised length exceeds MAX_SEQ_LENGTH."""

    def _is_short(row):
        ids = tokenizer(row["text"], return_length=True)["length"][0]
        return ids <= MAX_SEQ_LENGTH

    before = {k: len(v) for k, v in dataset.items()}
    dataset = dataset.filter(_is_short, desc="Filtering long sequences")
    after = {k: len(v) for k, v in dataset.items()}

    for split in before:
        dropped = before[split] - after[split]
        print(f"  [{split}] dropped {dropped} long rows ({dropped / before[split]:.1%})")

    return dataset
