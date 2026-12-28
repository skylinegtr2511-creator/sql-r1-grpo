# SQL-R1: Verifiable Text-to-SQL Reasoning via GRPO

Training `Qwen/Qwen3-4B-Instruct-2507` with **Group Relative Policy Optimization (GRPO)** and deterministic, sandboxed SQLite execution rewards.

## Architecture Overview
- **Local Development:** Code, unit tests, and smoke runs managed locally with Git.
- **Stateless Cloud Compute:** Google Colab A100 clones this repo, runs GRPO training with `trl` + `vLLM`, and auto-terminates upon completion.
- **Cloud Storage:** Datasets, LoRA checkpoints, and merged weights stream directly to Hugging Face Hub.

## Quickstart (Local)
```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -r requirements.txt
copy .env.example .env        # Fill in HF_TOKEN and WANDB_API_KEY
pytest -v