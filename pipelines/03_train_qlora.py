"""Stage 3: QLoRA supervised fine-tuning with PEFT + TRL SFTTrainer."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib.pyplot as plt
import torch
import wandb
from datasets import load_from_disk
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer

from querycraft.config import (
    ADAPTER_DIR,
    BASE_MODEL_ID,
    BF16,
    BNB_4BIT_COMPUTE_DTYPE,
    BNB_4BIT_QUANT_TYPE,
    BNB_USE_DOUBLE_QUANT,
    EVAL_STEPS,
    FP16,
    GRADIENT_ACCUMULATION_STEPS,
    LEARNING_RATE,
    LOAD_IN_4BIT,
    LOGGING_STEPS,
    LORA_ALPHA,
    LORA_BIAS,
    LORA_DROPOUT,
    LORA_R,
    LORA_TARGET_MODULES,
    LR_SCHEDULER_TYPE,
    MAX_GRAD_NORM,
    MAX_SEQ_LENGTH,
    NUM_TRAIN_EPOCHS,
    OUTPUT_DIR,
    PER_DEVICE_EVAL_BATCH_SIZE,
    PER_DEVICE_TRAIN_BATCH_SIZE,
    PROCESSED_DATA_DIR,
    RESULTS_DIR,
    SAVE_STEPS,
    WANDB_PROJECT,
    WANDB_RUN_NAME,
    WARMUP_RATIO,
    WEIGHT_DECAY,
)


def main() -> None:
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    wandb.init(
        project=WANDB_PROJECT,
        name=WANDB_RUN_NAME,
        config={
            "base_model": BASE_MODEL_ID,
            "lora_r": LORA_R,
            "lora_alpha": LORA_ALPHA,
            "lora_dropout": LORA_DROPOUT,
            "learning_rate": LEARNING_RATE,
            "epochs": NUM_TRAIN_EPOCHS,
            "batch_size": PER_DEVICE_TRAIN_BATCH_SIZE * GRADIENT_ACCUMULATION_STEPS,
            "max_seq_len": MAX_SEQ_LENGTH,
            "quantization": "4-bit NF4",
        },
    )

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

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
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

    lora_config = LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        bias=LORA_BIAS,
        task_type="CAUSAL_LM",
        target_modules=LORA_TARGET_MODULES,
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    dataset = load_from_disk(PROCESSED_DATA_DIR)
    training_args = SFTConfig(
        output_dir=OUTPUT_DIR,
        num_train_epochs=NUM_TRAIN_EPOCHS,
        per_device_train_batch_size=PER_DEVICE_TRAIN_BATCH_SIZE,
        per_device_eval_batch_size=PER_DEVICE_EVAL_BATCH_SIZE,
        gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
        learning_rate=LEARNING_RATE,
        lr_scheduler_type=LR_SCHEDULER_TYPE,
        warmup_ratio=WARMUP_RATIO,
        weight_decay=WEIGHT_DECAY,
        max_grad_norm=MAX_GRAD_NORM,
        optim="paged_adamw_32bit",
        fp16=FP16,
        bf16=BF16,
        logging_steps=LOGGING_STEPS,
        eval_strategy="steps",
        eval_steps=EVAL_STEPS,
        save_strategy="steps",
        save_steps=SAVE_STEPS,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        report_to="wandb",
        run_name=WANDB_RUN_NAME,
        dataloader_num_workers=0,
        seed=42,
        dataset_text_field="text",
        packing=True,
    )

    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        args=training_args,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
    )
    train_result = trainer.train()
    trainer.log_metrics("train", train_result.metrics)
    trainer.save_metrics("train", train_result.metrics)

    os.makedirs(ADAPTER_DIR, exist_ok=True)
    trainer.model.save_pretrained(ADAPTER_DIR)
    tokenizer.save_pretrained(ADAPTER_DIR)

    log_path = os.path.join(OUTPUT_DIR, "trainer_state.json")
    if os.path.exists(log_path):
        with open(log_path, encoding="utf-8") as f:
            history = json.load(f).get("log_history", [])
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(
            [e["step"] for e in history if "loss" in e],
            [e["loss"] for e in history if "loss" in e],
            label="train loss",
            color="steelblue",
        )
        ax.plot(
            [e["step"] for e in history if "eval_loss" in e],
            [e["eval_loss"] for e in history if "eval_loss" in e],
            label="validation loss",
            color="coral",
            marker="o",
        )
        ax.set_xlabel("Step")
        ax.set_ylabel("Loss")
        ax.set_title("Training & validation loss")
        ax.legend()
        plt.tight_layout()
        plt.savefig(
            os.path.join(RESULTS_DIR, "training_loss_curve.png"),
            dpi=120,
            bbox_inches="tight",
        )
        plt.close(fig)

    wandb.finish()


if __name__ == "__main__":
    main()
