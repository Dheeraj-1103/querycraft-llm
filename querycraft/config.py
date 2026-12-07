"""Central configuration for QueryCraft LLM."""

from __future__ import annotations

import os
from dataclasses import dataclass, field


@dataclass(frozen=True)
class ProjectConfig:
    """Single source of truth for model, QLoRA, dataset, and tracking settings."""

    # Base model & dataset
    base_model_id: str = "Qwen/Qwen2.5-1.5B-Instruct"
    dataset_name: str = "b-mc2/sql-create-context"
    dataset_split_seed: int = 42
    val_size: float = 0.05
    eval_sample_size: int = 500
    max_seq_length: int = 512

    # 4-bit QLoRA quantization
    load_in_4bit: bool = True
    bnb_4bit_compute_dtype: str = "bfloat16"
    bnb_4bit_quant_type: str = "nf4"
    bnb_use_double_quant: bool = True

    # LoRA adapters
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_bias: str = "none"
    lora_target_modules: tuple[str, ...] = field(
        default_factory=lambda: (
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        )
    )

    # Training
    output_dir: str = "./outputs/querycraft-qlora"
    num_train_epochs: int = 3
    per_device_train_batch_size: int = 2
    per_device_eval_batch_size: int = 2
    gradient_accumulation_steps: int = 8
    learning_rate: float = 2e-4
    lr_scheduler_type: str = "cosine"
    warmup_ratio: float = 0.05
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    logging_steps: int = 25
    eval_steps: int = 100
    save_steps: int = 100
    fp16: bool = False
    bf16: bool = True

    # Tracking & Hub publishing
    wandb_project: str = os.getenv("WANDB_PROJECT", "querycraft-llm")
    wandb_run_name: str = os.getenv("WANDB_RUN_NAME", "qwen2.5-1.5b-sql-qlora-r16")
    hf_username: str = os.getenv("HF_USERNAME", "Dheeraj-1103")
    hf_model_name: str = "querycraft-qwen2.5-1.5b-sql"

    # Local Ollama defaults
    ollama_url: str = os.getenv("OLLAMA_URL", "http://localhost:11434")
    ollama_model: str = os.getenv("OLLAMA_MODEL", "phi3:mini")

    # Local paths
    processed_data_dir: str = "./data/processed"
    results_dir: str = "./results"

    @property
    def hf_repo_id(self) -> str:
        return f"{self.hf_username}/{self.hf_model_name}"

    @property
    def adapter_dir(self) -> str:
        return f"{self.output_dir}/final_adapter"


CONFIG = ProjectConfig()

BASE_MODEL_ID = CONFIG.base_model_id
DATASET_NAME = CONFIG.dataset_name
DATASET_SPLIT_SEED = CONFIG.dataset_split_seed
VAL_SIZE = CONFIG.val_size
EVAL_SAMPLE_SIZE = CONFIG.eval_sample_size
MAX_SEQ_LENGTH = CONFIG.max_seq_length

LOAD_IN_4BIT = CONFIG.load_in_4bit
BNB_4BIT_COMPUTE_DTYPE = CONFIG.bnb_4bit_compute_dtype
BNB_4BIT_QUANT_TYPE = CONFIG.bnb_4bit_quant_type
BNB_USE_DOUBLE_QUANT = CONFIG.bnb_use_double_quant

LORA_R = CONFIG.lora_r
LORA_ALPHA = CONFIG.lora_alpha
LORA_DROPOUT = CONFIG.lora_dropout
LORA_BIAS = CONFIG.lora_bias
LORA_TARGET_MODULES = list(CONFIG.lora_target_modules)

OUTPUT_DIR = CONFIG.output_dir
NUM_TRAIN_EPOCHS = CONFIG.num_train_epochs
PER_DEVICE_TRAIN_BATCH_SIZE = CONFIG.per_device_train_batch_size
PER_DEVICE_EVAL_BATCH_SIZE = CONFIG.per_device_eval_batch_size
GRADIENT_ACCUMULATION_STEPS = CONFIG.gradient_accumulation_steps
LEARNING_RATE = CONFIG.learning_rate
LR_SCHEDULER_TYPE = CONFIG.lr_scheduler_type
WARMUP_RATIO = CONFIG.warmup_ratio
WEIGHT_DECAY = CONFIG.weight_decay
MAX_GRAD_NORM = CONFIG.max_grad_norm
LOGGING_STEPS = CONFIG.logging_steps
EVAL_STEPS = CONFIG.eval_steps
SAVE_STEPS = CONFIG.save_steps
FP16 = CONFIG.fp16
BF16 = CONFIG.bf16

WANDB_PROJECT = CONFIG.wandb_project
WANDB_RUN_NAME = CONFIG.wandb_run_name

HF_USERNAME = CONFIG.hf_username
HF_REPO_ID = CONFIG.hf_repo_id
ADAPTER_DIR = CONFIG.adapter_dir

OLLAMA_URL = CONFIG.ollama_url
OLLAMA_MODEL = CONFIG.ollama_model

PROCESSED_DATA_DIR = CONFIG.processed_data_dir
RESULTS_DIR = CONFIG.results_dir
