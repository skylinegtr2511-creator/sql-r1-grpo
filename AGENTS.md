# Agent Operating Rules (`sql-r1-grpo`)

Follow these rules on every task in this repository:

1. **Source of Truth:** Always read `PROJECT_SPEC.md` before creating or modifying modules. Work one phase at a time—do not skip ahead to training scripts until Phase 1 tests pass.
2. **No Hardcoded Secrets or Paths:**
   - Never hardcode API keys, Hugging Face tokens, or absolute paths (e.g., `D:\...` or `/content/...`).
   - Load secrets from environment variables (`.env` locally via `python-dotenv`, Colab Secrets remotely).
   - Use `pathlib.Path` for all file paths so code runs identically on Windows 11 and Linux (Colab).
3. **Config-Driven Execution:**
   - All hyperparameters (model name, LoRA rank, learning rate, batch size, num generations, max steps, HF repo ID) must come from YAML files in `configs/`.
   - Never hardcode training hyperparameters inside `src/train_grpo.py`.
4. **Strict SQLite Sandboxing:**
   - Open SQLite databases strictly in read-only URI mode (`file:<path>?mode=ro`, `uri=True`).
   - Enforce a hard query timeout (e.g., `sqlite3` progress handler or subprocess/thread timeout) so runaway Cartesian joins never stall a GRPO training step.
   - Reject any non-`SELECT` / destructive SQL statements before execution.
5. **Local Verification First:**
   - Every function in `src/rewards.py` must have unit tests in `tests/test_rewards.py`.
   - Always run `pytest` locally after edits and fix all failures before finishing.
6. **Dependency Discipline:**
   - Do not pin CUDA-specific `torch` or `vllm` builds inside `requirements.txt` (those are handled by the Colab A100 launcher).
   - Guard `vllm` imports cleanly so local CPU / 8 GB GPU smoke tests run without `vllm` installed.