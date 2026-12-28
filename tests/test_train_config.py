"""Lightweight pytest suite for `configs/local_smoke.yaml` and `src/train_grpo.py`."""

from __future__ import annotations

import copy
from pathlib import Path
import sys
from typing import Any

from datasets import Dataset
import pytest

from src.train_grpo import (
    build_grpo_config,
    build_lora_config,
    build_reward_functions,
    build_synthetic_smoke_dataset,
    filter_prompts_by_token_length,
    load_training_config,
    validate_batch_divisibility,
)

SMOKE_CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "local_smoke.yaml"


class _WhitespaceDummyTokenizer:
    """Fast, offline dummy tokenizer for deterministic prompt-length filtering tests."""

    chat_template = None
    pad_token = "<pad>"
    eos_token = "<eos>"
    padding_side = "left"

    def __call__(
        self,
        text: str,
        add_special_tokens: bool = True,
    ) -> dict[str, list[int]]:
        tokens = text.split()
        extra = 2 if add_special_tokens else 0
        return {"input_ids": list(range(len(tokens) + extra))}


def test_local_smoke_yaml_loads_and_builds_configs() -> None:
    cfg = load_training_config(SMOKE_CONFIG_PATH)

    assert cfg["model_name"] == "Qwen/Qwen3-0.6B"
    assert cfg["model_init_kwargs"]["dtype"] == "float32"
    assert cfg["data"]["use_synthetic_smoke_data"] is True
    assert cfg["data"]["max_prompt_tokens"] == 512

    train_cfg = cfg["training"]
    assert train_cfg["use_cpu"] is True
    assert train_cfg["bf16"] is False
    assert train_cfg["fp16"] is False
    assert train_cfg["use_vllm"] is False
    assert train_cfg["vllm_mode"] == "colocate"
    assert train_cfg["max_steps"] == 2
    assert train_cfg["per_device_train_batch_size"] == 2
    assert train_cfg["gradient_accumulation_steps"] == 1
    assert train_cfg["num_generations"] == 2
    assert train_cfg["max_completion_length"] == 64
    assert train_cfg["logging_steps"] == 1
    assert train_cfg["save_strategy"] == "no"
    assert train_cfg["push_to_hub"] is False
    assert train_cfg["report_to"] == "none"
    assert train_cfg["output_dir"] == "outputs/local_smoke"

    grpo_cfg = build_grpo_config(cfg)
    assert grpo_cfg.use_cpu is True
    assert grpo_cfg.max_steps == 2
    assert grpo_cfg.num_generations == 2
    assert "vllm" not in sys.modules

    lora_cfg = build_lora_config(cfg["lora"])
    assert lora_cfg.r == 8
    assert lora_cfg.lora_alpha == 16
    assert "q_proj" in lora_cfg.target_modules


def test_removed_kwargs_are_rejected(tmp_path: Path) -> None:
    cfg = load_training_config(SMOKE_CONFIG_PATH)
    for removed_key in ("warmup_ratio", "logging_dir", "max_prompt_length", "no_cuda"):
        bad_cfg = copy.deepcopy(cfg)
        bad_cfg["training"][removed_key] = 0
        bad_yaml = tmp_path / f"bad_{removed_key}.yaml"
        import yaml

        bad_yaml.write_text(yaml.safe_dump(bad_cfg), encoding="utf-8")
        with pytest.raises(ValueError, match="Removed Transformers/TRL arguments"):
            load_training_config(bad_yaml)


def test_batch_divisibility_validation() -> None:
    valid_base = {
        "per_device_train_batch_size": 2,
        "gradient_accumulation_steps": 1,
        "num_generations": 2,
    }
    assert validate_batch_divisibility(valid_base) == 2

    valid_accum = {
        "per_device_train_batch_size": 2,
        "gradient_accumulation_steps": 2,
        "num_generations": 4,
    }
    assert validate_batch_divisibility(valid_accum) == 4

    invalid_div = {
        "per_device_train_batch_size": 3,
        "gradient_accumulation_steps": 1,
        "num_generations": 2,
    }
    with pytest.raises(ValueError, match="divisible by `num_generations`"):
        validate_batch_divisibility(invalid_div)

    invalid_num_gen = {
        "per_device_train_batch_size": 2,
        "gradient_accumulation_steps": 1,
        "num_generations": 1,
    }
    with pytest.raises(ValueError, match="num_generations >= 2"):
        validate_batch_divisibility(invalid_num_gen)

    invalid_both = {
        "per_device_train_batch_size": 2,
        "gradient_accumulation_steps": 1,
        "num_generations": 2,
        "generation_batch_size": 4,
        "steps_per_generation": 2,
    }
    with pytest.raises(ValueError, match="cannot both be set"):
        validate_batch_divisibility(invalid_both)


def test_prompt_filtering_removes_oversized_prompts() -> None:
    tokenizer = _WhitespaceDummyTokenizer()
    rows: list[dict[str, Any]] = [
        {
            "prompt": [{"role": "user", "content": "short sql question"}],
            "gold_sql": "SELECT 1;",
        },
        {
            "prompt": [
                {"role": "system", "content": "system prompt words"},
                {"role": "user", "content": " ".join(["word"] * 80)},
            ],
            "gold_sql": "SELECT 2;",
        },
    ]
    ds = Dataset.from_list(rows)

    filtered = filter_prompts_by_token_length(ds, tokenizer=tokenizer, max_prompt_tokens=20)
    assert len(filtered) == 1
    assert filtered[0]["gold_sql"] == "SELECT 1;"

    with pytest.raises(ValueError, match="exceeded `max_prompt_tokens"):
        filter_prompts_by_token_length(ds, tokenizer=tokenizer, max_prompt_tokens=2)


def test_synthetic_smoke_dataset_columns_match_reward_kwargs(tmp_path: Path) -> None:
    dataset, db_path = build_synthetic_smoke_dataset(tmp_path)
    assert len(dataset) == 4
    assert db_path.is_file()

    expected_cols = {"prompt", "db_id", "db_path", "question", "schema", "gold_sql"}
    assert expected_cols.issubset(set(dataset.column_names))

    completions = [
        f"<think>\nReason step by step for row {idx}.\n</think>\n<sql>\n{row['gold_sql']}\n</sql>"
        for idx, row in enumerate(dataset)
    ]
    reward_kwargs = {
        col: dataset[col]
        for col in dataset.column_names
        if col != "prompt"
    }

    fmt_fn, safe_fn, acc_fn = build_reward_functions()
    assert fmt_fn(completions, **reward_kwargs) == [pytest.approx(0.2)] * 4
    assert safe_fn(completions, **reward_kwargs) == [pytest.approx(0.3)] * 4
    assert acc_fn(completions, **reward_kwargs) == [pytest.approx(1.0)] * 4
