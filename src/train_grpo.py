"""Config-driven GRPO training entrypoint for SQL-R1 (`trl.GRPOTrainer` + `peft`)."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping, Sequence
import functools
import importlib.util
import logging
import os
from pathlib import Path
import sqlite3
from typing import Any

from datasets import Dataset, DatasetDict, load_from_disk
from dotenv import load_dotenv
from peft import LoraConfig
from transformers import AutoTokenizer, PreTrainedTokenizerBase, TrainerCallback
from trl import GRPOConfig, GRPOTrainer
import yaml

from src.data import (
    extract_schema_from_sqlite,
    format_spider_dataset,
    format_spider_example,
    pull_dataset_from_hub,
)
from src.rewards import (
    DEFAULT_SQL_TIMEOUT_SECONDS,
    execution_accuracy_reward,
    format_reward,
    resolve_db_path,
    safety_syntax_reward,
)

logger = logging.getLogger(__name__)

_REMOVED_TRAINING_ARGS: frozenset[str] = frozenset(
    {
        "warmup_ratio",
        "logging_dir",
        "max_prompt_length",
        "no_cuda",
    }
)


def load_runtime_env(env_path: Path | str | None = None) -> dict[str, str | None]:
    """Load `.env` secrets/settings via `python-dotenv` without hardcoding values."""
    dotenv_file = Path(env_path) if env_path is not None else None
    load_dotenv(dotenv_path=dotenv_file)

    env_vars = {
        "hf_token": os.getenv("HF_TOKEN") or None,
        "hf_model_repo": os.getenv("HF_MODEL_REPO") or None,
        "hf_dataset_repo": os.getenv("HF_DATASET_REPO") or None,
        "wandb_api_key": os.getenv("WANDB_API_KEY") or None,
        "wandb_project": os.getenv("WANDB_PROJECT") or None,
    }
    if env_vars["wandb_project"]:
        os.environ["WANDB_PROJECT"] = env_vars["wandb_project"]
    return env_vars


def load_training_config(config_path: Path | str) -> dict[str, Any]:
    """Load and structurally validate a YAML training configuration file."""
    path = Path(config_path)
    if not path.is_file():
        raise FileNotFoundError(f"Training config YAML not found: {path}")

    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        raise ValueError(f"Expected YAML mapping in {path}, got {type(raw).__name__}.")

    cfg = dict(raw)
    for required_section in ("model_name", "lora", "data", "training"):
        if required_section not in cfg:
            raise ValueError(
                f"Missing required top-level key `{required_section}` in {path}."
            )

    training_section = cfg["training"]
    if not isinstance(training_section, Mapping):
        raise ValueError("`training` section in YAML must be a mapping.")

    forbidden_present = _REMOVED_TRAINING_ARGS.intersection(training_section.keys())
    if forbidden_present:
        joined = ", ".join(sorted(forbidden_present))
        raise ValueError(
            f"Removed Transformers/TRL arguments found in `training`: {joined}. "
            "Use `warmup_steps`, `use_cpu`, and `data.max_prompt_tokens` instead."
        )

    return cfg


def ensure_vllm_compatible(use_vllm: bool) -> None:
    """Guard `vllm` usage so local `use_vllm: false` runs never import `vllm`."""
    if not use_vllm:
        return
    if importlib.util.find_spec("vllm") is None:
        raise RuntimeError(
            "`training.use_vllm` is true, but `vllm` is not installed in this environment. "
            "Set `use_vllm: false` for local runs or install `vllm` on the Colab A100 runtime."
        )


def validate_batch_divisibility(
    training_cfg: Mapping[str, Any],
    world_size: int = 1,
) -> int:
    """Validate GRPO prompt-group batch divisibility upfront and return effective generation batch size."""
    if world_size < 1:
        raise ValueError(f"world_size must be >= 1, got {world_size}.")

    num_generations = int(training_cfg["num_generations"])
    if num_generations < 2:
        raise ValueError(
            f"GRPO requires `num_generations >= 2`, got {num_generations}."
        )

    per_device_batch = int(training_cfg["per_device_train_batch_size"])
    if per_device_batch < 1:
        raise ValueError(
            f"`per_device_train_batch_size` must be >= 1, got {per_device_batch}."
        )

    grad_accum = int(training_cfg["gradient_accumulation_steps"])
    if grad_accum < 1:
        raise ValueError(
            f"`gradient_accumulation_steps` must be >= 1, got {grad_accum}."
        )

    gen_batch_size = training_cfg.get("generation_batch_size")
    steps_per_gen = training_cfg.get("steps_per_generation")

    if gen_batch_size is not None and steps_per_gen is not None:
        raise ValueError(
            "`generation_batch_size` and `steps_per_generation` cannot both be set."
        )

    global_step_batch = per_device_batch * world_size
    if gen_batch_size is not None:
        effective_gen_batch = int(gen_batch_size)
        if effective_gen_batch % global_step_batch != 0:
            raise ValueError(
                f"`generation_batch_size` ({effective_gen_batch}) must be divisible by "
                f"`per_device_train_batch_size * world_size` ({global_step_batch})."
            )
    else:
        effective_steps = int(steps_per_gen) if steps_per_gen is not None else grad_accum
        effective_gen_batch = global_step_batch * effective_steps

    if effective_gen_batch % num_generations != 0:
        raise ValueError(
            f"Effective generation batch size ({effective_gen_batch}) must be divisible by "
            f"`num_generations` ({num_generations})."
        )

    return effective_gen_batch


def build_synthetic_smoke_dataset(base_dir: Path | str) -> tuple[Dataset, Path]:
    """Create a tiny local SQLite `.db` and a 4-row Spider-formatted Dataset for offline smoke runs."""
    db_id = "smoke_company"
    db_folder = Path(base_dir) / "smoke_db" / db_id
    db_folder.mkdir(parents=True, exist_ok=True)
    db_path = (db_folder / f"{db_id}.sqlite").resolve()

    conn = sqlite3.connect(db_path)
    try:
        conn.executescript(
            """
            DROP TABLE IF EXISTS employees;
            DROP TABLE IF EXISTS departments;

            CREATE TABLE departments (
                dept_id INTEGER PRIMARY KEY,
                dept_name TEXT NOT NULL,
                budget REAL NOT NULL
            );

            CREATE TABLE employees (
                emp_id INTEGER PRIMARY KEY,
                emp_name TEXT NOT NULL,
                dept_id INTEGER NOT NULL,
                salary REAL NOT NULL,
                FOREIGN KEY (dept_id) REFERENCES departments(dept_id)
            );

            INSERT INTO departments (dept_id, dept_name, budget) VALUES
                (1, 'Engineering', 500000.0),
                (2, 'Research', 350000.0),
                (3, 'Support', 150000.0);

            INSERT INTO employees (emp_id, emp_name, dept_id, salary) VALUES
                (1, 'Alice', 1, 125000.0),
                (2, 'Bob', 1, 115000.0),
                (3, 'Charlie', 2, 130000.0),
                (4, 'Diana', 3, 85000.0);
            """
        )
        conn.commit()
    finally:
        conn.close()

    schema_ddl = extract_schema_from_sqlite(db_path)
    raw_examples = [
        {
            "db_id": db_id,
            "question": "How many employees work in the company?",
            "query": "SELECT COUNT(*) FROM employees;",
        },
        {
            "db_id": db_id,
            "question": "List the names of all departments ordered by budget from highest to lowest.",
            "query": "SELECT dept_name FROM departments ORDER BY budget DESC;",
        },
        {
            "db_id": db_id,
            "question": "What is the maximum salary among all employees?",
            "query": "SELECT MAX(salary) FROM employees;",
        },
        {
            "db_id": db_id,
            "question": "Find the names of employees in the Engineering department.",
            "query": (
                "SELECT e.emp_name FROM employees AS e "
                "JOIN departments AS d ON e.dept_id = d.dept_id "
                "WHERE d.dept_name = 'Engineering';"
            ),
        },
    ]

    formatted_rows: list[dict[str, Any]] = []
    for item in raw_examples:
        row = format_spider_example(
            item,
            schemas_by_db={db_id: schema_ddl},
            as_messages=True,
        )
        row["db_path"] = str(db_path)
        formatted_rows.append(row)

    return Dataset.from_list(formatted_rows), db_path


def load_configured_dataset(
    cfg: Mapping[str, Any],
    env_vars: Mapping[str, str | None],
) -> Dataset:
    """Load either the offline synthetic smoke dataset or the Spider dataset from disk / HF Hub."""
    data_cfg = cfg["data"]
    training_cfg = cfg["training"]

    if bool(data_cfg.get("use_synthetic_smoke_data", False)):
        output_dir = Path(training_cfg["output_dir"])
        dataset, _ = build_synthetic_smoke_dataset(output_dir)
        return dataset

    split = str(data_cfg.get("dataset_split", "train"))
    local_dataset_path = data_cfg.get("dataset_path")
    if local_dataset_path:
        loaded = load_from_disk(str(Path(local_dataset_path)))
        dataset = loaded[split] if isinstance(loaded, DatasetDict) else loaded
    else:
        repo_id = data_cfg.get("dataset_repo") or env_vars.get("hf_dataset_repo")
        dataset = pull_dataset_from_hub(
            repo_id=repo_id,
            split=split,
            token=env_vars.get("hf_token"),
        )
        if isinstance(dataset, DatasetDict):
            dataset = dataset[split]

    db_dir_raw = data_cfg.get("db_dir")
    db_dir = Path(db_dir_raw) if db_dir_raw else None

    if "prompt" not in dataset.column_names or "gold_sql" not in dataset.column_names:
        dataset = format_spider_dataset(dataset, db_dir=db_dir, as_messages=True)

    if "db_path" not in dataset.column_names:
        if db_dir is None:
            raise ValueError(
                "Dataset does not contain a `db_path` column; set `data.db_dir` in YAML "
                "so SQLite database paths can be resolved from `db_id`."
            )
        dataset = dataset.map(
            lambda row: {
                "db_path": str(
                    resolve_db_path(db_id=str(row["db_id"]), db_dir=db_dir).resolve()
                )
            }
        )

    return dataset


def prepare_tokenizer(
    model_name: str,
    trust_remote_code: bool = False,
    token: str | None = None,
) -> PreTrainedTokenizerBase:
    """Load and configure tokenizer with `pad_token` and `padding_side='left'` for GRPOTrainer."""
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=trust_remote_code,
        token=token,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    tokenizer.truncation_side = "left"
    return tokenizer


def count_prompt_tokens(
    prompt: str | Sequence[Mapping[str, Any]],
    tokenizer: Any,
) -> int:
    """Count prompt tokens accurately for either conversational message lists or raw strings."""
    if isinstance(prompt, str):
        encoded = tokenizer(prompt, add_special_tokens=True)
        return len(encoded["input_ids"])

    messages = list(prompt)
    if hasattr(tokenizer, "apply_chat_template") and getattr(
        tokenizer, "chat_template", None
    ):
        rendered = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        encoded = tokenizer(rendered, add_special_tokens=False)
        return len(encoded["input_ids"])

    joined = "\n".join(str(msg.get("content", "")) for msg in messages)
    encoded = tokenizer(joined, add_special_tokens=True)
    return len(encoded["input_ids"])


def filter_prompts_by_token_length(
    dataset: Dataset,
    tokenizer: Any,
    max_prompt_tokens: int,
) -> Dataset:
    """Filter out rows whose tokenized prompt exceeds `max_prompt_tokens` prior to GRPOTrainer."""
    if max_prompt_tokens <= 0:
        raise ValueError(f"`max_prompt_tokens` must be > 0, got {max_prompt_tokens}.")

    initial_count = len(dataset)
    filtered = dataset.filter(
        lambda row: count_prompt_tokens(row["prompt"], tokenizer) <= max_prompt_tokens
    )
    kept_count = len(filtered)
    removed_count = initial_count - kept_count

    if removed_count > 0:
        logger.info(
            "Filtered %d/%d prompts exceeding max_prompt_tokens=%d.",
            removed_count,
            initial_count,
            max_prompt_tokens,
        )
    if kept_count == 0:
        raise ValueError(
            f"All {initial_count} prompts exceeded `max_prompt_tokens={max_prompt_tokens}`."
        )
    return filtered


def build_lora_config(lora_cfg: Mapping[str, Any]) -> LoraConfig:
    """Construct a `peft.LoraConfig` entirely from YAML settings."""
    target_modules = lora_cfg["target_modules"]
    if isinstance(target_modules, Sequence) and not isinstance(target_modules, str):
        target_modules = list(target_modules)

    return LoraConfig(
        r=int(lora_cfg["r"]),
        lora_alpha=int(lora_cfg["lora_alpha"]),
        lora_dropout=float(lora_cfg["lora_dropout"]),
        bias=str(lora_cfg.get("bias", "none")),
        task_type=str(lora_cfg.get("task_type", "CAUSAL_LM")),
        target_modules=target_modules,
    )


def build_grpo_config(
    cfg: Mapping[str, Any],
    env_vars: Mapping[str, str | None] | None = None,
) -> GRPOConfig:
    """Construct `trl.GRPOConfig` from YAML, compatible with `transformers 5.27.1` & `trl 1.20.0`."""
    training_dict = dict(cfg["training"])
    forbidden = _REMOVED_TRAINING_ARGS.intersection(training_dict.keys())
    if forbidden:
        raise ValueError(
            f"Removed kwargs cannot be passed to GRPOConfig: {sorted(forbidden)}"
        )

    validate_batch_divisibility(training_dict)
    ensure_vllm_compatible(bool(training_dict.get("use_vllm", False)))

    training_dict["output_dir"] = str(Path(training_dict["output_dir"]))

    model_init_kwargs = cfg.get("model_init_kwargs")
    if model_init_kwargs is not None:
        training_dict["model_init_kwargs"] = dict(model_init_kwargs)
    training_dict.setdefault(
        "trust_remote_code", bool(cfg.get("trust_remote_code", False))
    )

    env_lookup = env_vars or {}
    if bool(training_dict.get("push_to_hub", False)):
        if not training_dict.get("hub_model_id") and env_lookup.get("hf_model_repo"):
            training_dict["hub_model_id"] = env_lookup["hf_model_repo"]
        if not training_dict.get("hub_token") and env_lookup.get("hf_token"):
            training_dict["hub_token"] = env_lookup["hf_token"]

    return GRPOConfig(**training_dict)


def build_reward_functions(
    sql_timeout_seconds: float = DEFAULT_SQL_TIMEOUT_SECONDS,
) -> list[Callable[..., list[float]]]:
    """Return Phase 1 reward functions wired for `GRPOTrainer` with matching `__name__`s."""
    if sql_timeout_seconds == DEFAULT_SQL_TIMEOUT_SECONDS:
        return [format_reward, safety_syntax_reward, execution_accuracy_reward]

    @functools.wraps(safety_syntax_reward)
    def _safety_with_timeout(completions: Sequence[Any], **kwargs: Any) -> list[float]:
        kwargs.setdefault("timeout", sql_timeout_seconds)
        return safety_syntax_reward(completions, **kwargs)

    @functools.wraps(execution_accuracy_reward)
    def _accuracy_with_timeout(completions: Sequence[Any], **kwargs: Any) -> list[float]:
        kwargs.setdefault("timeout", sql_timeout_seconds)
        return execution_accuracy_reward(completions, **kwargs)

    return [format_reward, _safety_with_timeout, _accuracy_with_timeout]


class StepSummaryCallback(TrainerCallback):
    """Print clear per-step summaries of loss, mean reward, and mean completion length."""

    def on_log(
        self,
        args: Any,
        state: Any,
        control: Any,
        logs: Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        del args, control, kwargs
        if not logs or "loss" not in logs:
            return

        loss = float(logs.get("loss", 0.0))
        mean_reward = float(logs.get("reward", 0.0))
        comp_len = float(logs.get("completions/mean_length", 0.0))
        print(
            f"[GRPO Step {state.global_step}/{state.max_steps}] "
            f"loss={loss:.4f} | mean_reward={mean_reward:.4f} | "
            f"completion_len={comp_len:.1f}",
            flush=True,
        )


def run_training(config_path: Path | str) -> None:
    """Execute config-driven GRPO training from a YAML configuration path."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

    env_vars = load_runtime_env()
    cfg = load_training_config(config_path)
    grpo_args = build_grpo_config(cfg, env_vars=env_vars)
    lora_config = build_lora_config(cfg["lora"])

    model_name = str(cfg["model_name"])
    trust_remote_code = bool(cfg.get("trust_remote_code", False))
    tokenizer = prepare_tokenizer(
        model_name=model_name,
        trust_remote_code=trust_remote_code,
        token=env_vars.get("hf_token"),
    )

    dataset = load_configured_dataset(cfg, env_vars=env_vars)
    max_prompt_tokens = int(cfg["data"]["max_prompt_tokens"])
    train_dataset = filter_prompts_by_token_length(
        dataset=dataset,
        tokenizer=tokenizer,
        max_prompt_tokens=max_prompt_tokens,
    )

    sql_timeout = float(
        cfg["data"].get("sql_timeout_seconds", DEFAULT_SQL_TIMEOUT_SECONDS)
    )
    reward_funcs = build_reward_functions(sql_timeout_seconds=sql_timeout)

    trainer = GRPOTrainer(
        model=model_name,
        reward_funcs=reward_funcs,
        args=grpo_args,
        train_dataset=train_dataset,
        processing_class=tokenizer,
        peft_config=lora_config,
        callbacks=[StepSummaryCallback()],
    )

    trainer.train()

    if grpo_args.save_strategy != "no":
        trainer.save_model(grpo_args.output_dir)
    if grpo_args.push_to_hub:
        trainer.push_to_hub()

    print("SMOKE RUN COMPLETE", flush=True)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments using `pathlib.Path`."""
    parser = argparse.ArgumentParser(
        description="Run config-driven GRPO training for SQL-R1."
    )
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Path to the YAML training configuration file (e.g. configs/local_smoke.yaml).",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entrypoint for `python -m src.train_grpo --config <path>`."""
    args = parse_args(argv)
    run_training(args.config)


if __name__ == "__main__":
    main()
