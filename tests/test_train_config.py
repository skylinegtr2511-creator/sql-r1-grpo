"""Lightweight pytest suite for `configs/local_smoke.yaml` and `src/train_grpo.py`."""

from __future__ import annotations

import copy
import json
from pathlib import Path
import sqlite3
import sys
from typing import Any

from datasets import Dataset
import pyarrow as pa
import pytest

from src.train_grpo import (
    DEFAULT_DATASET_SEED,
    build_grpo_config,
    build_lora_config,
    build_reward_functions,
    build_synthetic_smoke_dataset,
    filter_prompts_by_token_length,
    load_configured_dataset,
    load_training_config,
    resolve_dataset_seed,
    shuffle_training_dataset,
    strip_spider_sql_ast,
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
        f"<reasoning>\nReason step by step for row {idx}.\n</reasoning>\n<sql>\n{row['gold_sql']}\n</sql>"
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


def test_strip_spider_sql_ast_prevents_pyarrow_invalid_and_loads_dataset(
    tmp_path: Path,
) -> None:
    db_dir = tmp_path / "spider_data" / "database" / "dept"
    db_dir.mkdir(parents=True)
    db_file = db_dir / "dept.sqlite"
    conn = sqlite3.connect(db_file)
    conn.execute("CREATE TABLE head (head_id INT PRIMARY KEY, age INT);")
    conn.commit()
    conn.close()

    # Realistic Spider 1.0 heterogeneous AST under `"sql"` mixing bools and nested lists
    raw_spider_rows = [
        {
            "db_id": "dept",
            "question": "How many department heads are older than 56?",
            "query": "SELECT COUNT(*) FROM head WHERE age > 56;",
            "sql": {
                "from": {"table_units": [], "conds": []},
                "select": [False, [[3, [0, [0, 0, False], None]]]],
                "where": [[False, 3, [0, [0, 1, False], None], 56.0, None]],
            },
        },
        {
            "db_id": "dept",
            "question": "List all head IDs.",
            "query": "SELECT head_id FROM head;",
            "sql": {
                "from": {"table_units": [], "conds": []},
                "select": [False, [[0, [0, [0, 0, False], None]]]],
                "where": [],
            },
        },
    ]

    # Confirm unstripped rows trigger PyArrow's mixed list / non-list ArrowInvalid
    with pytest.raises(pa.ArrowException):
        Dataset.from_list(raw_spider_rows)

    stripped = strip_spider_sql_ast(raw_spider_rows)
    assert all("sql" not in row for row in stripped)

    # Confirm string `"sql"` fallback in non-AST datasets is preserved untouched
    string_sql_rows = [{"db_id": "dept", "question": "Q", "sql": "SELECT 1;"}]
    assert strip_spider_sql_ast(string_sql_rows)[0]["sql"] == "SELECT 1;"

    spider_json = tmp_path / "spider_data" / "train_spider.json"
    spider_json.write_text(json.dumps(raw_spider_rows), encoding="utf-8")

    cfg = {
        "data": {
            "use_synthetic_smoke_data": False,
            "dataset_split": "train",
            "db_dir": str(tmp_path / "spider_data" / "database"),
            "spider_json_path": str(spider_json),
        },
        "training": {"output_dir": str(tmp_path / "out")},
    }
    loaded_ds = load_configured_dataset(cfg, env_vars={})
    assert len(loaded_ds) == 2
    assert "sql" not in loaded_ds.column_names
    assert loaded_ds["gold_sql"] == [
        "SELECT COUNT(*) FROM head WHERE age > 56;",
        "SELECT head_id FROM head;",
    ]


def test_resolve_dataset_seed_and_deterministic_shuffling() -> None:
    assert resolve_dataset_seed({"data": {}}) == DEFAULT_DATASET_SEED == 42
    assert resolve_dataset_seed({"data": {"dataset_seed": 123}}) == 123
    assert resolve_dataset_seed({"dataset_seed": 99}) == 99
    assert resolve_dataset_seed({"data": {"dataset_seed": None}}) is None

    clustered_rows = [{"db_id": f"db_{i // 4}", "idx": i} for i in range(20)]
    ds = Dataset.from_list(clustered_rows)

    unshuffled = shuffle_training_dataset(ds, dataset_seed=None)
    assert list(unshuffled["idx"]) == list(range(20))

    shuffled_a = shuffle_training_dataset(ds, dataset_seed=42)
    shuffled_b = shuffle_training_dataset(ds, dataset_seed=42)
    assert list(shuffled_a["idx"]) == list(shuffled_b["idx"])
    assert list(shuffled_a["idx"]) != list(range(20))
    # First batch of 4 is no longer monopolized by a single Spider database
    assert len(set(shuffled_a["db_id"][:4])) > 1
