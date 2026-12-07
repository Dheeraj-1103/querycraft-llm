"""QueryCraft LLM: QLoRA fine-tuning and evaluation for Text-to-SQL."""

from querycraft.config import (
    ADAPTER_DIR,
    BASE_MODEL_ID,
    DATASET_NAME,
    EVAL_SAMPLE_SIZE,
    HF_REPO_ID,
    MAX_SEQ_LENGTH,
    PROCESSED_DATA_DIR,
    RESULTS_DIR,
    ProjectConfig,
)

__all__ = [
    "ADAPTER_DIR",
    "BASE_MODEL_ID",
    "DATASET_NAME",
    "EVAL_SAMPLE_SIZE",
    "HF_REPO_ID",
    "MAX_SEQ_LENGTH",
    "PROCESSED_DATA_DIR",
    "RESULTS_DIR",
    "ProjectConfig",
]
__version__ = "0.1.0"
