"""Unit tests for `src/data.py` Spider schema formatting and Hugging Face Hub helpers."""

from __future__ import annotations

import json
from pathlib import Path
import sqlite3
from unittest.mock import MagicMock, patch

import pytest

from src.data import (
    build_schema_from_tables_entry,
    extract_schema_from_sqlite,
    format_spider_example,
    format_spider_prompt,
    load_hf_env,
    load_schemas_from_tables_json,
    pull_dataset_from_hub,
    push_dataset_to_hub,
)


def test_build_and_load_schemas_from_tables_json(tmp_path: Path) -> None:
    entry = {
        "db_id": "concert_singer",
        "table_names_original": ["stadium", "singer"],
        "column_names_original": [
            [-1, "*"],
            [0, "Stadium_ID"],
            [0, "Name"],
            [1, "Singer_ID"],
            [1, "Stadium_ID"],
        ],
        "column_types": ["text", "number", "text", "number", "number"],
        "primary_keys": [1, 3],
        "foreign_keys": [[4, 1]],
    }
    ddl = build_schema_from_tables_entry(entry)
    assert 'CREATE TABLE "stadium"' in ddl
    assert '"Stadium_ID" REAL PRIMARY KEY' in ddl
    assert 'FOREIGN KEY ("Stadium_ID") REFERENCES "stadium"("Stadium_ID")' in ddl

    tables_path = tmp_path / "tables.json"
    tables_path.write_text(json.dumps([entry]), encoding="utf-8")
    loaded = load_schemas_from_tables_json(tables_path)
    assert "concert_singer" in loaded


def test_extract_schema_and_format_spider_example(tmp_path: Path) -> None:
    db_dir = tmp_path / "database" / "shop"
    db_dir.mkdir(parents=True)
    db_file = db_dir / "shop.sqlite"
    conn = sqlite3.connect(db_file)
    conn.execute("CREATE TABLE items (id INTEGER PRIMARY KEY, price REAL);")
    conn.commit()
    conn.close()

    extracted = extract_schema_from_sqlite(db_file)
    assert "CREATE TABLE items" in extracted

    record = format_spider_example(
        {
            "db_id": "shop",
            "question": "How many items cost more than 10?",
            "query": "SELECT COUNT(*) FROM items WHERE price > 10;",
        },
        db_dir=tmp_path / "database",
        as_messages=True,
    )
    assert record["db_id"] == "shop"
    assert record["gold_sql"] == "SELECT COUNT(*) FROM items WHERE price > 10;"
    assert isinstance(record["prompt"], list)
    assert "<think>" in record["prompt"][0]["content"]
    assert "<sql>" in record["prompt"][0]["content"]
    assert "CREATE TABLE items" in record["prompt"][1]["content"]

    plain_prompt = format_spider_prompt(
        extracted,
        "List all prices.",
        db_id="shop",
        as_messages=False,
    )
    assert isinstance(plain_prompt, str)
    assert "<think>" in plain_prompt and "<sql>" in plain_prompt


def test_hf_env_and_push_pull_helpers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HF_DATASET_REPO", raising=False)

    env_file = tmp_path / ".env"
    env_file.write_text(
        "HF_TOKEN=hf_test_dummy_token\nHF_DATASET_REPO=test-org/sql-r1-spider\n",
        encoding="utf-8",
    )

    cfg = load_hf_env(env_path=env_file)
    assert cfg["hf_token"] == "hf_test_dummy_token"
    assert cfg["hf_dataset_repo"] == "test-org/sql-r1-spider"

    mock_ds = MagicMock()
    pushed_repo = push_dataset_to_hub(mock_ds, private=True, env_path=env_file)
    assert pushed_repo == "test-org/sql-r1-spider"
    mock_ds.push_to_hub.assert_called_once_with(
        "test-org/sql-r1-spider",
        token="hf_test_dummy_token",
        private=True,
    )

    with patch("datasets.load_dataset", return_value=mock_ds) as mock_load:
        pulled = pull_dataset_from_hub(split="train", env_path=env_file)
        assert pulled is mock_ds
        mock_load.assert_called_once_with(
            "test-org/sql-r1-spider",
            split="train",
            token="hf_test_dummy_token",
        )
