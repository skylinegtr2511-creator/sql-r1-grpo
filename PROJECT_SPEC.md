# Project Specification: SQL-R1 (Verifiable Text-to-SQL Reasoning via GRPO)

## 1. Objective
Train a compact 4B open-weights LLM to reason step-by-step and output executable SQL queries using **Group Relative Policy Optimization (GRPO)** with deterministic SQLite execution rewards.
- **Development & Testing:** Local machine (Windows 11, CPU / 8 GB VRAM GPU) via `agy`.
- **Training & Benchmarking:** Stateless Google Colab A100 (40 GB / 80 GB) pulling code from GitHub.
- **Storage & Checkpointing:** Hugging Face Hub (Datasets + Model Checkpoints).

## 2. Core Stack
- **Base Model (A100):** `Qwen/Qwen3-4B-Instruct-2507` with LoRA (`peft`) in `bf16`.
- **Smoke-Test Model (Local):** `Qwen/Qwen3-0.6B` (or `Qwen/Qwen2.5-0.5B-Instruct`) for 2-step pipeline verification.
- **Dataset:** Spider 1.0 (formatted with CREATE TABLE schemas, question, gold SQL, and `db_id`) hosted on Hugging Face Hub.
- **RL Framework:** `trl.GRPOTrainer` + `vllm` colocate mode on Colab A100.
- **Experiment Tracking:** Weights & Biases (`wandb`).

## 3. Output Format Contract
Every model completion must strictly follow:
```xml
<reasoning>
Step-by-step reasoning over the provided tables, columns, joins, and filters.
</reasoning>
<sql>
SELECT ...;
</sql>
```
Note: `<reasoning>...</reasoning>` is used instead of `<think>...</think>` because `Qwen/Qwen3-4B-Instruct-2507` encodes `<think>`/`</think>` as special-style single tokens (`151667`/`151668`) and substitutes `<tool_call>`, whereas `<reasoning>`/`</reasoning>` tokenizes as standard subwords matching `<sql>`/`</sql>`.