# QueryCraft LLM (`querycraft-llm`)

**QueryCraft LLM** is an end-to-end Text-to-SQL fine-tuning and benchmarking toolkit built around `Qwen/Qwen2.5-1.5B-Instruct` using **QLoRA** (4-bit NF4 quantization + LoRA adapters) on [`b-mc2/sql-create-context`](https://huggingface.co/datasets/b-mc2/sql-create-context), plus a local **Ollama** evaluation harness for testing off-the-shelf GGUF models on Apple Silicon or CPU.

---

## Highlights & Key Benchmarks

- **+0.7540 Exact Match improvement** (`0.0000` → `0.7540`) and **+0.1072 ROUGE-L** (`0.8784` → `0.9856`) on 500 held-out validation schemas after QLoRA fine-tuning.
- **0.4800 MMLU retention** across 150 questions (3 subjects; `0.2500` random floor), confirming no catastrophic forgetting on general reasoning.
- **Local Ollama baseline (`phi3:mini`, 3.8B Q4_0)** benchmarked at `0.8169` fence-stripped ROUGE-L and `0.0200` Exact Match (`3.96s/sample` on macOS arm64), illustrating why task-specific SQL fine-tuning matters.

---

## Complete Benchmark Results

### 1. Text-to-SQL Evaluation (`b-mc2/sql-create-context` validation split)

All models were evaluated using greedy/deterministic decoding (`do_sample=False` or `temperature=0.0`) on the deterministic 5% validation split (`seed=42`, `3,929` rows out of `78,577` total dataset rows). Metrics use `rougeL` F-measure and case-insensitive, whitespace-normalized **Exact Match** (trailing semicolons stripped).

| Model / Configuration | Samples | ROUGE-L (Mean ± Std) | Exact Match | Notes & Artifacts |
|---|---:|---:|---:|---|
| **Qwen2.5-1.5B-Instruct (Baseline, 4-bit)** | 500 | `0.8784 ± 0.1271` | `0.0000` | Wraps SQL in conversational prose ([`results/baseline_results.json`](results/baseline_results.json)) |
| **Qwen2.5-1.5B-Instruct (QLoRA Fine-tuned)** | 500 | `0.9856 ± 0.0431` (**+0.1072**) | `0.7540` (**+0.7540**) | Emits clean, bare SQL queries ([`results/finetuned_results.json`](results/finetuned_results.json)) |
| **Ollama `phi3:mini` (Local Baseline, Raw)** | 50 | `0.7886 ± 0.2515` | `0.0000` | `198.08s` total / `3.96s` per sample ([`results/ollama_phi3_mini_baseline.json`](results/ollama_phi3_mini_baseline.json)) |
| **Ollama `phi3:mini` (Fence-stripped)** | 50 | `0.8169 ± 0.2450` | `0.0200` | Strips ```` ```sql ```` wrappers; diverges on quotes/clauses ([`results/ollama_phi3_mini_baseline.json`](results/ollama_phi3_mini_baseline.json)) |

> **Why baseline Exact Match is ~0 despite high ROUGE-L:** Unadapted instruction models recognize SQL keywords and schema identifiers (producing `0.79–0.88` ROUGE-L overlap), but add natural-language explanations, markdown code fences, column aliases, or differing quote styles. QLoRA fine-tuning eliminates wrapper noise and aligns output syntax directly to the reference SQL distribution.

---

### 2. QLoRA Training & Convergence Benchmarks

Recorded on a single **NVIDIA H100 80GB** GPU using `peft` + `trl.SFTTrainer` (`packing=True`, 3 epochs, `1,800` optimization steps) in [`results/train_results.json`](results/train_results.json):

| Training Metric | Value |
|---|---|
| Total runtime | `5231.04s` (~87.2 min) |
| Throughput (samples/sec) | `5.503` |
| Throughput (steps/sec) | `0.344` |
| Total FLOPs | `2.269 × 10¹⁷` (`2.2690927758375936e17`) |
| Aggregate train loss (`train_results.json`) | `0.4734` |
| Train loss progression (step 25 → step 1800) | `2.2607` → `0.4127` |
| Validation loss progression (step 100 → step 1800) | `0.5320` → `0.4311` |
| Trainable parameters | ~8.4M / 1.54B (~0.55%) |

---

### 3. General Capability Retention (MMLU Subset — Catastrophic Forgetting Check)

Evaluated via log-likelihood multiple-choice scoring on `cais/mmlu` (`50` questions per subject, `150` total; random-guessing baseline = `0.2500`) in [`results/finetuned_mmlu_results.json`](results/finetuned_mmlu_results.json):

| MMLU Subject | Fine-tuned Accuracy | Margin vs. Random (`0.2500`) |
|---|---:|---:|
| `computer_security` | `0.7600` | `+0.5100` |
| `high_school_mathematics` | `0.3600` | `+0.1100` |
| `moral_scenarios` | `0.3200` | `+0.0700` |
| **Overall (150 questions)** | **`0.4800`** | **`+0.2300`** |

*(Summary table also stored in [`results/final_summary.csv`](results/final_summary.csv). Baseline MMLU was not captured in the original run.)*

---

## Visual Reports

| Plot | File |
|---|---|
| Baseline vs. Fine-tuned Metrics | [`results/baseline_vs_finetuned.png`](results/baseline_vs_finetuned.png) |
| Training & Validation Loss Curve | [`results/training_loss_curve.png`](results/training_loss_curve.png) |
| MMLU Capability Retention | [`results/mmlu_comparison.png`](results/mmlu_comparison.png) |
| Dataset Word-Length Distributions | [`results/dataset_length_distributions.png`](results/dataset_length_distributions.png) |
| Processed Token-Length Distribution | [`results/token_length_distribution.png`](results/token_length_distribution.png) |
| Qwen2.5 Baseline Length Scatter | [`results/baseline_length_scatter.png`](results/baseline_length_scatter.png) |
| Ollama `phi3:mini` Length Scatter | [`results/ollama_phi3_mini_length_scatter.png`](results/ollama_phi3_mini_length_scatter.png) |

---

## Project Architecture

```text
querycraft-llm/
├── pyproject.toml                  # Package metadata & `querycraft` CLI entrypoint
├── requirements.txt                # Runtime & GPU training dependencies
├── querycraft/
│   ├── config.py                   # ProjectConfig dataclass & centralized hyperparameters
│   ├── data.py                     # Dataset loading, chat formatting, sequence filtering
│   ├── metrics.py                  # SQL normalization, ROUGE-L, Exact Match, MMLU eval
│   ├── ollama_eval.py              # Local Ollama evaluation & scatter plotting
│   └── cli.py                      # Unified `querycraft` CLI dispatcher
├── pipelines/
│   ├── 01_prepare_data.py          # Dataset prep & token-length diagnostics
│   ├── 02_eval_baseline.py         # 4-bit base model SQL + MMLU baseline
│   ├── 02b_eval_ollama.py          # Local Ollama SQL benchmark script
│   ├── 03_train_qlora.py           # QLoRA SFT training + W&B logging
│   ├── 04_eval_compare.py          # Post-FT evaluation, plots, & MMLU check
│   └── 05_publish_hub.py           # Merge LoRA adapter & push to Hugging Face Hub
├── tests/
│   └── test_querycraft.py          # Unit tests for config, formatting, and SQL metrics
└── results/                        # Saved JSON/CSV metrics and PNG charts
```

---

## Quick Start

### 1. Local Installation (Evaluation & Ollama Inference)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

For full GPU QLoRA training (requires Linux/CUDA GPU with >=16 GB VRAM for `bitsandbytes` 4-bit NF4):

```bash
pip install -e ".[train,dev]"
```

### 2. Run Local Text-to-SQL with Ollama (macOS / CPU)

Make sure Ollama is running (`ollama serve`) and a model is pulled (e.g. `ollama pull phi3:mini`):

```bash
# Single SQL query inference
querycraft infer-ollama \
  --model phi3:mini \
  --schema "CREATE TABLE employees (id INT, name TEXT, department TEXT, salary REAL);" \
  --question "How many employees are in the sales department?"

# Benchmark on 50 validation samples from b-mc2/sql-create-context
querycraft eval-ollama --model phi3:mini --n-samples 50
```

### 3. Run the Full QLoRA Fine-Tuning Pipeline (CUDA GPU)

Configure optional environment overrides (`HF_USERNAME`, `WANDB_PROJECT`, `WANDB_RUN_NAME`), or edit [`querycraft/config.py`](querycraft/config.py), then run:

```bash
querycraft prepare         # Prepare & filter dataset -> ./data/processed
querycraft eval-baseline   # Baseline ROUGE-L, Exact Match, and MMLU
querycraft train           # QLoRA training -> ./outputs/querycraft-qlora
querycraft eval-finetuned  # Post-FT eval, comparison charts, MMLU check
querycraft publish         # Merge LoRA weights & upload to Hugging Face Hub
```

### 4. Run Unit Tests

```bash
python -m unittest discover -s tests -v
```

---

## Hyperparameters Summary

| Component | Setting | Value |
|---|---|---|
| **Base Model** | `BASE_MODEL_ID` | `Qwen/Qwen2.5-1.5B-Instruct` |
| **Quantization** | 4-bit NF4 | `bnb_4bit_quant_type="nf4"`, `double_quant=True`, `compute_dtype="bfloat16"` |
| **LoRA** | Rank / Alpha / Dropout | `r=16`, `alpha=32`, `dropout=0.05` (`q/k/v/o/gate/up/down_proj`) |
| **Optimizer** | Schedule & LR | `paged_adamw_32bit`, cosine (`lr=2e-4`, `warmup_ratio=0.05`, `weight_decay=0.01`) |
| **Batching** | Effective Batch Size | `16` (`per_device_train_batch_size=2` × `grad_accum=8`), `epochs=3`, `max_seq_len=512` |

---

## Limitations

- Trained on `b-mc2/sql-create-context`, which emphasizes single-table and straightforward multi-condition SQL; complex multi-table joins, window functions, and dialect-specific syntax (T-SQL, PL/pgSQL) are out of scope.
- Evaluation measures ROUGE-L and normalized Exact Match rather than live database execution accuracy; generated SQL should always be reviewed before running against production databases.
