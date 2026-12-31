"""Unit tests for `src/data.py` Spider schema formatting and Hugging Face Hub helpers."""

from __future__ import annotations

import json
from pathlib import Path
import sqlite3
from unittest.mock import MagicMock, patch

import pytest

from src.data import (
    SYSTEM_PROMPT,
    build_schema_from_tables_entry,
    extract_schema_from_sqlite,
    format_spider_example,
    format_spider_prompt,
    is_hard_sql,
    load_hf_env,
    load_schemas_from_tables_json,
    pull_dataset_from_hub,
    push_dataset_to_hub,
)
from src.rewards import FORMAT_REWARD, compute_format_reward, parse_strict_completion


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
    assert "<reasoning>" in record["prompt"][0]["content"]
    assert "<sql>" in record["prompt"][0]["content"]
    assert "<reasoning>" in record["prompt"][1]["content"]
    assert "CREATE TABLE items" in record["prompt"][1]["content"]

    plain_prompt = format_spider_prompt(
        extracted,
        "List all prices.",
        db_id="shop",
        as_messages=False,
    )
    assert isinstance(plain_prompt, str)
    assert "<reasoning>" in plain_prompt and "<sql>" in plain_prompt

    # System prompt must include a concrete 1-line <reasoning>...</reasoning><sql>SELECT ...</sql> example
    # that itself passes strict format parsing (0.20 format reward).
    example_lines = [
        line.strip()
        for line in SYSTEM_PROMPT.splitlines()
        if line.strip().startswith("<reasoning>") and line.strip().endswith("</sql>")
    ]
    assert len(example_lines) == 1
    assert parse_strict_completion(example_lines[0]) is not None
    assert compute_format_reward(example_lines[0]) == pytest.approx(FORMAT_REWARD)

    # Nested Spider `sql` AST dicts must never be stringified into `gold_sql`
    ast_record = format_spider_example(
        {
            "db_id": "shop",
            "question": "List all item prices.",
            "query": "SELECT price FROM items;",
            "sql": {"select": [False, [[0, [0, [0, 2, False], None]]]], "from": {}},
        },
        schemas_by_db={"shop": extracted},
    )
    assert ast_record["gold_sql"] == "SELECT price FROM items;"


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


@pytest.mark.parametrize(
    "hard_sql",
    [
        # JOINs (any join type)
        "SELECT e.name, d.dept_name FROM employees e JOIN departments d ON e.dept_id = d.id;",
        "SELECT a.id FROM a LEFT OUTER JOIN b ON a.id = b.a_id;",
        "SELECT * FROM t1 CROSS JOIN t2;",
        # Nested subqueries (>1 SELECT)
        "SELECT name FROM singers WHERE age > (SELECT AVG(age) FROM singers);",
        "WITH usa AS (SELECT id FROM singers WHERE country = 'USA') SELECT id FROM usa;",
        # GROUP BY and HAVING
        "SELECT country, COUNT(*) FROM singers GROUP BY country;",
        "SELECT country FROM singers GROUP BY country HAVING COUNT(*) > 2;",
        # Set operations (INTERSECT, EXCEPT, UNION)
        "SELECT name FROM singers WHERE age > 30 INTERSECT SELECT name FROM singers WHERE country = 'USA';",
        "SELECT id FROM stadium EXCEPT SELECT stadium_id FROM concert;",
        "SELECT name FROM t1 UNION SELECT name FROM t2;",
        "SELECT name FROM t1 UNION ALL SELECT name FROM t2;",
        # DISTINCT
        "SELECT DISTINCT country FROM singers;",
        # Compound WHERE (AND / OR)
        "SELECT name FROM singers WHERE country = 'USA' AND age >= 25;",
        "SELECT name FROM singers WHERE country = 'USA' OR country = 'UK';",
        # Aggregate combined with ORDER BY, WHERE, or LIMIT
        "SELECT COUNT(*) FROM singers WHERE country = 'USA';",
        "SELECT AVG(age) FROM singers ORDER BY age DESC;",
        "SELECT SUM(budget) FROM departments LIMIT 1;",
        "SELECT MIN(salary), MAX(salary) FROM employees WHERE dept_id = 2 LIMIT 1;",
    ],
)
def test_is_hard_sql_identifies_structurally_nontrivial_queries(hard_sql: str) -> None:
    assert is_hard_sql(hard_sql) is True
    assert is_hard_sql(hard_sql.lower()) is True


@pytest.mark.parametrize(
    "easy_sql",
    [
        "",
        "   ",
        "SELECT * FROM singers;",
        "SELECT name, country FROM singers;",
        "SELECT name FROM singers WHERE country = 'USA';",
        "SELECT name FROM singers ORDER BY age DESC;",
        "SELECT name FROM singers ORDER BY age DESC LIMIT 5;",
        # Bare single-table aggregate without WHERE / ORDER BY / LIMIT
        "SELECT COUNT(*) FROM singers;",
        "SELECT MAX(age) FROM singers;",
        # Column identifiers containing keyword substrings
        "SELECT join_date, distinct_flag, union_member, count FROM stats WHERE order_id = 1;",
        # Hard keywords hidden inside single-quoted string literals (including escaped quotes)
        "SELECT name FROM singers WHERE note = 'JOIN GROUP BY HAVING DISTINCT INTERSECT EXCEPT UNION';",
        "SELECT name FROM singers WHERE note = 'It''s a SELECT * FROM t WHERE a = 1 AND b = 2';",
        "SELECT name FROM singers WHERE note = 'hello -- not a comment' ;",
        # Hard keywords hidden inside single-line and multi-line SQL comments
        "-- JOIN departments GROUP BY id HAVING COUNT(*) > 1\nSELECT name FROM singers WHERE id = 1;",
        "SELECT /* DISTINCT UNION INTERSECT SELECT * FROM other AND x = 1 */ name FROM singers;",
    ],
)
def test_is_hard_sql_rejects_simple_queries_and_keywords_in_literals_or_comments(
    easy_sql: str,
) -> None:
    assert is_hard_sql(easy_sql) is False
