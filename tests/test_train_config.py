"""Lightweight pytest suite for `configs/local_smoke.yaml` and `src/train_grpo.py`."""

from __future__ import annotations

import copy
import json
import logging
from pathlib import Path
import sqlite3
import sys
from typing import Any

from datasets import Dataset
import pyarrow as pa
import pytest
import yaml

from src.data import is_hard_sql
from src.train_grpo import (
    DEFAULT_DATASET_SEED,
    DEFAULT_EASY_REPLAY_RATIO,
    build_grpo_config,
    build_lora_config,
    build_reward_functions,
    build_synthetic_smoke_dataset,
    filter_dataset_by_difficulty,
    filter_prompts_by_token_length,
    load_configured_dataset,
    load_training_config,
    resolve_dataset_seed,
    resolve_effective_training_kwargs,
    shuffle_training_dataset,
    strip_spider_sql_ast,
    validate_batch_divisibility,
    validate_easy_replay_ratio,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SMOKE_CONFIG_PATH = REPO_ROOT / "configs" / "local_smoke.yaml"
PILOT_CONFIG_PATH = REPO_ROOT / "configs" / "colab_pilot.yaml"
V1_A100_CONFIG_PATH = REPO_ROOT / "configs" / "colab_a100.yaml"
V2_A100_CONFIG_PATH = REPO_ROOT / "configs" / "colab_a100_v2.yaml"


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


def test_difficulty_filtering_easy_replay_math_determinism_and_logging(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # 8 hard queries + 10 easy queries (simulating Spider rows after strip_spider_sql_ast)
    raw_rows: list[dict[str, Any]] = []
    for i in range(8):
        raw_rows.append(
            {
                "id": f"hard_{i}",
                "query": f"SELECT a.id FROM a JOIN b ON a.id = b.id WHERE a.x = {i};",
                "sql": {"select": [False, []], "from": {}},
            }
        )
    for j in range(10):
        raw_rows.append(
            {
                "id": f"easy_{j}",
                "query": f"SELECT name FROM singers WHERE singer_id = {j};",
                "sql": {"select": [False, []], "from": {}},
            }
        )

    stripped_rows = strip_spider_sql_ast(raw_rows)
    assert all("sql" not in r for r in stripped_rows)
    ds = Dataset.from_list(stripped_rows)

    # easy_replay_ratio = 0.20 -> easy_keep = min(10, round(8 * 0.20 / 0.80)) = 2 -> total = 10
    with caplog.at_level(logging.INFO, logger="src.train_grpo"):
        filtered_42_a = filter_dataset_by_difficulty(
            ds,
            easy_replay_ratio=0.20,
            dataset_seed=42,
        )

    assert len(filtered_42_a) == 10
    kept_hard = [r for r in filtered_42_a if is_hard_sql(r["query"])]
    kept_easy = [r for r in filtered_42_a if not is_hard_sql(r["query"])]
    assert len(kept_hard) == 8
    assert len(kept_easy) == 2
    assert len({r["id"] for r in kept_easy}) == 2  # sampled without replacement

    assert "total_after_length_filter=18" in caplog.text
    assert "hard_count=8" in caplog.text
    assert "easy_total=10" in caplog.text
    assert "easy_kept=2" in caplog.text
    assert "final_dataset_size=10" in caplog.text

    # Determinism under identical dataset_seed vs different dataset_seed
    filtered_42_b = filter_dataset_by_difficulty(
        ds,
        easy_replay_ratio=0.20,
        dataset_seed=42,
    )
    filtered_99 = filter_dataset_by_difficulty(
        ds,
        easy_replay_ratio=0.20,
        dataset_seed=99,
    )
    assert list(filtered_42_a["id"]) == list(filtered_42_b["id"])
    assert list(filtered_42_a["id"]) != list(filtered_99["id"])

    # easy_replay_ratio == 0.0 -> easy_keep == 0 (pure hard set)
    pure_hard = filter_dataset_by_difficulty(
        ds,
        easy_replay_ratio=0.0,
        dataset_seed=42,
    )
    assert len(pure_hard) == 8
    assert all(r["id"].startswith("hard_") for r in pure_hard)

    # Capped when requested easy_keep exceeds available easy pool (hard=8, r=0.80 -> round(32) -> min(10, 32) = 10)
    capped_easy = filter_dataset_by_difficulty(
        ds,
        easy_replay_ratio=0.80,
        dataset_seed=42,
    )
    assert len(capped_easy) == 18


def test_difficulty_filtering_edge_cases_and_ratio_validation(tmp_path: Path) -> None:
    # Empty easy pool
    only_hard_ds = Dataset.from_list(
        [
            {"id": "h1", "gold_sql": "SELECT DISTINCT country FROM singers;"},
            {"id": "h2", "gold_sql": "SELECT a.id FROM a JOIN b ON a.id = b.id;"},
        ]
    )
    res_only_hard = filter_dataset_by_difficulty(
        only_hard_ds,
        easy_replay_ratio=0.20,
        dataset_seed=42,
    )
    assert len(res_only_hard) == 2

    # Empty hard pool
    only_easy_ds = Dataset.from_list(
        [
            {"id": "e1", "gold_sql": "SELECT name FROM singers;"},
            {"id": "e2", "gold_sql": "SELECT COUNT(*) FROM singers;"},
        ]
    )
    res_only_easy = filter_dataset_by_difficulty(
        only_easy_ds,
        easy_replay_ratio=0.20,
        dataset_seed=42,
    )
    assert len(res_only_easy) == 0
    assert set(res_only_easy.column_names) == {"id", "gold_sql"}

    # Out-of-range ratios raise ValueError
    for bad_ratio in (-0.01, 1.0, 1.5, float("nan"), float("inf"), True, "0.2"):
        with pytest.raises(ValueError, match="easy_replay_ratio"):
            validate_easy_replay_ratio(bad_ratio)
        with pytest.raises(ValueError, match="easy_replay_ratio"):
            filter_dataset_by_difficulty(only_hard_ds, easy_replay_ratio=bad_ratio)  # type: ignore[arg-type]

    # YAML config validation rejects invalid data.easy_replay_ratio
    bad_cfg = load_training_config(SMOKE_CONFIG_PATH)
    bad_cfg["data"]["difficulty_filter"] = True
    bad_cfg["data"]["easy_replay_ratio"] = 1.0
    bad_yaml = tmp_path / "bad_ratio.yaml"
    bad_yaml.write_text(yaml.safe_dump(bad_cfg), encoding="utf-8")
    with pytest.raises(ValueError, match="easy_replay_ratio"):
        load_training_config(bad_yaml)


def test_existing_configs_default_difficulty_filter_disabled_and_optional_dapo_knobs() -> None:
    for existing_path in (SMOKE_CONFIG_PATH, PILOT_CONFIG_PATH, V1_A100_CONFIG_PATH):
        cfg = load_training_config(existing_path)
        assert bool(cfg["data"].get("difficulty_filter", False)) is False
        assert DEFAULT_EASY_REPLAY_RATIO == pytest.approx(0.20)

    # Explicit None/null in YAML for optional GRPO/DAPO keys is stripped so GRPOConfig keeps its defaults
    smoke_cfg = load_training_config(SMOKE_CONFIG_PATH)
    null_knobs_cfg = copy.deepcopy(smoke_cfg)
    null_knobs_cfg["training"]["loss_type"] = None
    null_knobs_cfg["training"]["epsilon_high"] = None
    null_knobs_cfg["training"]["mask_truncated_completions"] = None

    resolved = resolve_effective_training_kwargs(null_knobs_cfg)
    assert "loss_type" not in resolved
    assert "epsilon_high" not in resolved
    assert "mask_truncated_completions" not in resolved

    grpo_default = build_grpo_config(null_knobs_cfg)
    assert grpo_default.loss_type == "dapo"
    assert grpo_default.epsilon_high is None
    assert grpo_default.mask_truncated_completions is False


def test_colab_a100_v2_config_isolation_and_dapo_forwarding() -> None:
    pilot_cfg = load_training_config(PILOT_CONFIG_PATH)
    v1_cfg = load_training_config(V1_A100_CONFIG_PATH)
    v2_cfg = load_training_config(V2_A100_CONFIG_PATH)

    # Strict Hub & local output_dir isolation from pilot and v1
    assert v2_cfg["training"]["output_dir"] == "outputs/colab_a100_v2"
    assert v2_cfg["training"]["hub_model_id"] == "Seb567YU/sql-r1-qwen3-4b-lora-v2"
    assert v2_cfg["training"]["output_dir"] not in {
        pilot_cfg["training"]["output_dir"],
        v1_cfg["training"]["output_dir"],
    }
    assert v2_cfg["training"]["hub_model_id"] not in {
        pilot_cfg["training"]["hub_model_id"],
        v1_cfg["training"]["hub_model_id"],
    }

    # v1 and pilot remain completely untouched
    assert v1_cfg["training"]["output_dir"] == "outputs/colab_a100"
    assert v1_cfg["training"]["hub_model_id"] == "Seb567YU/sql-r1-qwen3-4b-lora"
    assert v1_cfg["training"]["max_completion_length"] == 512
    assert v1_cfg["training"]["vllm_max_model_length"] == 1536
    assert v1_cfg["training"]["learning_rate"] == pytest.approx(3.0e-6)
    assert v1_cfg["training"]["beta"] == pytest.approx(0.02)
    assert v1_cfg["training"]["max_steps"] == 400

    # v2 data difficulty filter settings
    assert v2_cfg["data"]["dataset_seed"] == 42
    assert v2_cfg["data"]["difficulty_filter"] is True
    assert v2_cfg["data"]["easy_replay_ratio"] == pytest.approx(0.20)

    # v2 training settings & batch divisibility
    v2_train = v2_cfg["training"]
    assert validate_batch_divisibility(v2_train) == 16
    assert v2_train["vllm_max_model_length"] == 2048
    assert v2_train["max_completion_length"] == 1024
    assert v2_train["learning_rate"] == pytest.approx(6.0e-6)
    assert v2_train["beta"] == pytest.approx(0.005)
    assert v2_train["loss_type"] == "dapo"
    assert v2_train["epsilon_high"] == pytest.approx(0.28)
    assert v2_train["mask_truncated_completions"] is True
    assert v2_train["max_steps"] == 600
    assert v2_train["temperature"] == pytest.approx(1.0)
    assert v2_train["top_p"] == pytest.approx(1.0)
    assert v2_train["top_k"] == 0
    assert v2_train["per_device_train_batch_size"] == 8
    assert v2_train["gradient_accumulation_steps"] == 2
    assert v2_train["num_generations"] == 8
    assert v2_train["save_steps"] == 50
    assert v2_train["resume_from_checkpoint"] == "last-checkpoint"

    # Confirm forwarding into trl.GRPOConfig (with CPU override for local instantiation)
    local_v2 = copy.deepcopy(v2_cfg)
    local_v2["training"]["use_vllm"] = False
    local_v2["training"]["use_cpu"] = True
    local_v2["training"]["bf16"] = False

    grpo_v2 = build_grpo_config(local_v2, env_vars={})
    assert grpo_v2.loss_type == "dapo"
    assert grpo_v2.epsilon_high == pytest.approx(0.28)
    assert grpo_v2.mask_truncated_completions is True
    assert grpo_v2.beta == pytest.approx(0.005)
    assert grpo_v2.learning_rate == pytest.approx(6.0e-6)
    assert grpo_v2.max_completion_length == 1024
    assert grpo_v2.vllm_max_model_length == 2048
    assert grpo_v2.gradient_checkpointing is True
    assert grpo_v2.temperature == pytest.approx(1.0)
    assert grpo_v2.top_p == pytest.approx(1.0)
    assert grpo_v2.top_k == 0
