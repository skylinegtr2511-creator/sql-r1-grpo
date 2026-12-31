"""Spider 1.0 schema/prompt formatting and Hugging Face Hub dataset helpers."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
import os
from pathlib import Path
import re
import sqlite3
from typing import TYPE_CHECKING, Any

from dotenv import load_dotenv

from src.rewards import build_readonly_sqlite_uri, resolve_db_path

if TYPE_CHECKING:
    from datasets import Dataset, DatasetDict

SYSTEM_PROMPT: str = (
    "You are an expert Text-to-SQL reasoning assistant for SQLite databases.\n"
    "Given a SQLite database schema (`CREATE TABLE` statements) and a natural-language question, "
    "reason step-by-step about the relevant tables, columns, joins, aggregations, and filters, "
    "then produce a single read-only SQLite `SELECT` query.\n\n"
    "Output Format Rules:\n"
    "1. Always wrap your schema reasoning in `<reasoning>...</reasoning>` tags.\n"
    "2. Immediately follow `</reasoning>` with `<sql>...</sql>` containing ONLY the executable SQLite `SELECT` query (no markdown fences).\n"
    "3. Output nothing before `<reasoning>`, between `</reasoning>` and `<sql>`, or after `</sql>`.\n\n"
    "Example:\n"
    "<reasoning>Filter singers where country = 'USA' and count matching rows.</reasoning><sql>SELECT COUNT(*) FROM singers WHERE country = 'USA';</sql>"
)

_SPIDER_TYPE_MAP: Mapping[str, str] = {
    "text": "TEXT",
    "number": "REAL",
    "time": "TEXT",
    "boolean": "INTEGER",
    "others": "TEXT",
}

_SQL_COMMENT_OR_SINGLE_QUOTE_RE: re.Pattern[str] = re.compile(
    r"""
    '(?:''|\\'|[^'])*'   |  # single-quoted string literal (handles '' and \' escapes)
    --[^\r\n]*           |  # single-line SQL comment
    /\*[\s\S]*?\*/          # multi-line SQL block comment
    """,
    re.VERBOSE,
)
_SELECT_KW_RE: re.Pattern[str] = re.compile(r"\bSELECT\b")
_HARD_STRUCTURAL_KW_RE: re.Pattern[str] = re.compile(
    r"\bJOIN\b|\bGROUP\s+BY\b|\bHAVING\b|\bINTERSECT\b|\bEXCEPT\b|\bUNION\b|\bDISTINCT\b"
)
_AGGREGATE_FN_RE: re.Pattern[str] = re.compile(
    r"\b(?:COUNT|SUM|AVG|MIN|MAX)\s*\("
)
_ORDER_WHERE_LIMIT_RE: re.Pattern[str] = re.compile(
    r"\bORDER\s+BY\b|\bWHERE\b|\bLIMIT\b"
)
_WHERE_CLAUSE_TAIL_RE: re.Pattern[str] = re.compile(
    r"\bWHERE\b([\s\S]*?)(?:\bORDER\s+BY\b|\bLIMIT\b|;|$)"
)
_COMPOUND_BOOL_RE: re.Pattern[str] = re.compile(r"\b(?:AND|OR)\b")


def is_hard_sql(sql: str) -> bool:
    """Classify whether `sql` is structurally non-trivial after stripping comments and string literals."""
    if not isinstance(sql, str) or not sql.strip():
        return False

    cleaned = _SQL_COMMENT_OR_SINGLE_QUOTE_RE.sub(" ", sql).upper()
    if not cleaned.strip():
        return False

    # 1. Nested subquery (more than one SELECT keyword)
    if len(_SELECT_KW_RE.findall(cleaned)) > 1:
        return True

    # 2. JOIN, GROUP BY, HAVING, INTERSECT/EXCEPT/UNION, or DISTINCT
    if _HARD_STRUCTURAL_KW_RE.search(cleaned) is not None:
        return True

    # 3. Aggregate function combined with ORDER BY or WHERE/LIMIT
    if (
        _AGGREGATE_FN_RE.search(cleaned) is not None
        and _ORDER_WHERE_LIMIT_RE.search(cleaned) is not None
    ):
        return True

    # 4. Compound WHERE clause containing AND / OR
    for where_match in _WHERE_CLAUSE_TAIL_RE.finditer(cleaned):
        if _COMPOUND_BOOL_RE.search(where_match.group(1)) is not None:
            return True

    return False


def load_hf_env(env_path: Path | str | None = None) -> dict[str, str | None]:
    """Load `.env` variables via `python-dotenv` and return Hugging Face settings."""
    dotenv_file = Path(env_path) if env_path is not None else None
    load_dotenv(dotenv_path=dotenv_file)
    return {
        "hf_token": os.getenv("HF_TOKEN") or None,
        "hf_dataset_repo": os.getenv("HF_DATASET_REPO") or None,
    }


def normalize_schema(schema: str | Sequence[str]) -> str:
    """Normalize one or more `CREATE TABLE` DDL statements into a clean string block."""
    if isinstance(schema, str):
        raw_statements = [chunk.strip() for chunk in schema.split(";") if chunk.strip()]
    else:
        raw_statements = [stmt.strip().rstrip(";").strip() for stmt in schema if stmt and stmt.strip()]

    if not raw_statements:
        raise ValueError("Schema must contain at least one CREATE TABLE statement.")

    return "\n\n".join(f"{stmt};" for stmt in raw_statements)


def extract_schema_from_sqlite(db_path: Path | str) -> str:
    """Extract `CREATE TABLE` statements from a SQLite file opened strictly in read-only mode."""
    target = Path(db_path).expanduser().resolve()
    if not target.is_file():
        raise FileNotFoundError(f"SQLite database not found: {target}")

    uri = build_readonly_sqlite_uri(target)
    conn = sqlite3.connect(uri, uri=True)
    try:
        rows = conn.execute(
            "SELECT sql FROM sqlite_master "
            "WHERE type = 'table' AND name NOT LIKE 'sqlite_%' AND sql IS NOT NULL "
            "ORDER BY tbl_name"
        ).fetchall()
    finally:
        conn.close()

    statements = [row[0].strip() for row in rows if row[0] and row[0].strip()]
    return normalize_schema(statements)


def build_schema_from_tables_entry(db_entry: Mapping[str, Any]) -> str:
    """Reconstruct SQLite `CREATE TABLE` DDL statements from a Spider 1.0 `tables.json` entry."""
    table_names: list[str] = list(
        db_entry.get("table_names_original") or db_entry.get("table_names") or []
    )
    column_names: list[Sequence[Any]] = list(
        db_entry.get("column_names_original") or db_entry.get("column_names") or []
    )
    column_types: list[str] = list(db_entry.get("column_types") or [])

    raw_pks = db_entry.get("primary_keys") or []
    primary_key_cols: set[int] = set()
    for pk in raw_pks:
        if isinstance(pk, Sequence) and not isinstance(pk, (str, bytes)):
            primary_key_cols.update(int(idx) for idx in pk)
        else:
            primary_key_cols.add(int(pk))

    foreign_keys: list[Sequence[int]] = list(db_entry.get("foreign_keys") or [])

    cols_by_table: dict[int, list[tuple[int, str, str]]] = {
        t_idx: [] for t_idx in range(len(table_names))
    }
    col_lookup: dict[int, tuple[str, str]] = {}

    for col_idx, col_info in enumerate(column_names):
        table_idx, col_name = int(col_info[0]), str(col_info[1])
        if table_idx < 0 or col_name == "*":
            continue
        raw_type = column_types[col_idx].lower() if col_idx < len(column_types) else "text"
        sql_type = _SPIDER_TYPE_MAP.get(raw_type, raw_type.upper())
        cols_by_table[table_idx].append((col_idx, col_name, sql_type))
        col_lookup[col_idx] = (table_names[table_idx], col_name)

    fks_by_table: dict[int, list[str]] = {t_idx: [] for t_idx in range(len(table_names))}
    col_to_table = {
        col_idx: int(col_info[0])
        for col_idx, col_info in enumerate(column_names)
        if int(col_info[0]) >= 0
    }
    for src_col_idx, dst_col_idx in foreign_keys:
        src_t_idx = col_to_table.get(int(src_col_idx))
        src_info = col_lookup.get(int(src_col_idx))
        dst_info = col_lookup.get(int(dst_col_idx))
        if src_t_idx is not None and src_info is not None and dst_info is not None:
            fks_by_table[src_t_idx].append(
                f'    FOREIGN KEY ("{src_info[1]}") REFERENCES "{dst_info[0]}"("{dst_info[1]}")'
            )

    ddl_statements: list[str] = []
    for t_idx, t_name in enumerate(table_names):
        table_cols = cols_by_table[t_idx]
        table_pks = [col_name for col_idx, col_name, _ in table_cols if col_idx in primary_key_cols]

        lines: list[str] = []
        for col_idx, col_name, sql_type in table_cols:
            pk_inline = " PRIMARY KEY" if len(table_pks) == 1 and col_idx in primary_key_cols else ""
            lines.append(f'    "{col_name}" {sql_type}{pk_inline}')

        if len(table_pks) > 1:
            joined_pks = ", ".join(f'"{pk_col}"' for pk_col in table_pks)
            lines.append(f"    PRIMARY KEY ({joined_pks})")

        lines.extend(fks_by_table[t_idx])
        body = ",\n".join(lines)
        ddl_statements.append(f'CREATE TABLE "{t_name}" (\n{body}\n);')

    return normalize_schema(ddl_statements)


def load_schemas_from_tables_json(tables_json_path: Path | str) -> dict[str, str]:
    """Load a Spider 1.0 `tables.json` file into a `{db_id: create_table_ddl}` mapping."""
    path = Path(tables_json_path)
    entries = json.loads(path.read_text(encoding="utf-8"))
    return {
        str(entry["db_id"]): build_schema_from_tables_entry(entry)
        for entry in entries
    }


def format_spider_user_prompt(
    schema: str | Sequence[str],
    question: str,
    db_id: str | None = None,
) -> str:
    """Format Spider `CREATE TABLE` statements and question into the user prompt."""
    clean_question = question.strip()
    if not clean_question:
        raise ValueError("Question must not be empty.")

    ddl_block = normalize_schema(schema)
    header = f"Database: {db_id.strip()}\n" if db_id and db_id.strip() else ""
    return (
        f"{header}"
        "Schema:\n"
        f"```sql\n{ddl_block}\n```\n\n"
        f"Question:\n{clean_question}\n\n"
        "Provide your step-by-step reasoning inside <reasoning>...</reasoning> tags, "
        "followed immediately by the final SQLite SELECT query inside <sql>...</sql> tags."
    )


def format_spider_prompt(
    schema: str | Sequence[str],
    question: str,
    db_id: str | None = None,
    as_messages: bool = True,
) -> list[dict[str, str]] | str:
    """Build a `<reasoning>`/`<sql>` Spider prompt as TRL chat messages or a single string."""
    user_prompt = format_spider_user_prompt(schema=schema, question=question, db_id=db_id)
    if as_messages:
        return [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]
    return f"{SYSTEM_PROMPT}\n\n{user_prompt}\n"


def format_spider_example(
    example: Mapping[str, Any],
    schemas_by_db: Mapping[str, str] | None = None,
    db_dir: Path | str | None = None,
    as_messages: bool = True,
) -> dict[str, Any]:
    """Convert a raw Spider 1.0 example dict into a GRPO-ready prompt record."""
    db_id = str(example.get("db_id", "")).strip() or None
    question = str(example.get("question", "")).strip()
    raw_sql_field = example.get("sql")
    sql_str_fallback = raw_sql_field if isinstance(raw_sql_field, str) else ""
    gold_sql = str(
        example.get("gold_sql") or example.get("query") or sql_str_fallback or ""
    ).strip()

    raw_schema = example.get("schema") or example.get("create_table_statements")
    if raw_schema:
        schema_str = normalize_schema(raw_schema)
    elif db_id and schemas_by_db and db_id in schemas_by_db:
        schema_str = normalize_schema(schemas_by_db[db_id])
    elif db_id and db_dir is not None:
        sqlite_path = resolve_db_path(db_id=db_id, db_dir=Path(db_dir))
        schema_str = extract_schema_from_sqlite(sqlite_path)
    else:
        raise ValueError(
            f"Could not resolve CREATE TABLE schema for db_id={db_id!r}. "
            "Provide `schema` in the example, `schemas_by_db`, or `db_dir`."
        )

    return {
        "prompt": format_spider_prompt(
            schema=schema_str,
            question=question,
            db_id=db_id,
            as_messages=as_messages,
        ),
        "db_id": db_id or "",
        "question": question,
        "schema": schema_str,
        "gold_sql": gold_sql,
    }


def format_spider_dataset(
    dataset: Dataset | DatasetDict,
    schemas_by_db: Mapping[str, str] | None = None,
    db_dir: Path | str | None = None,
    as_messages: bool = True,
) -> Dataset | DatasetDict:
    """Format an entire Hugging Face `Dataset` or `DatasetDict` of Spider examples."""
    return dataset.map(
        lambda row: format_spider_example(
            row,
            schemas_by_db=schemas_by_db,
            db_dir=db_dir,
            as_messages=as_messages,
        )
    )


def push_dataset_to_hub(
    dataset: Dataset | DatasetDict,
    repo_id: str | None = None,
    token: str | None = None,
    private: bool = False,
    env_path: Path | str | None = None,
) -> str:
    """Push a formatted Spider dataset to Hugging Face Hub using `.env` credentials."""
    env_cfg = load_hf_env(env_path=env_path)
    resolved_repo = (repo_id or env_cfg["hf_dataset_repo"] or "").strip()
    resolved_token = (token or env_cfg["hf_token"] or "").strip()

    if not resolved_repo:
        raise ValueError(
            "Hugging Face dataset repo ID is missing. Set `HF_DATASET_REPO` in your environment "
            "or pass `repo_id` explicitly."
        )
    if not resolved_token:
        raise ValueError(
            "Hugging Face token is missing. Set `HF_TOKEN` in your environment "
            "or pass `token` explicitly."
        )

    dataset.push_to_hub(resolved_repo, token=resolved_token, private=private)
    return resolved_repo


def pull_dataset_from_hub(
    repo_id: str | None = None,
    split: str | None = None,
    token: str | None = None,
    env_path: Path | str | None = None,
) -> Dataset | DatasetDict:
    """Pull the formatted Spider dataset from Hugging Face Hub using `.env` credentials."""
    from datasets import load_dataset

    env_cfg = load_hf_env(env_path=env_path)
    resolved_repo = (repo_id or env_cfg["hf_dataset_repo"] or "").strip()
    resolved_token = (token or env_cfg["hf_token"] or "").strip() or None

    if not resolved_repo:
        raise ValueError(
            "Hugging Face dataset repo ID is missing. Set `HF_DATASET_REPO` in your environment "
            "or pass `repo_id` explicitly."
        )

    return load_dataset(resolved_repo, split=split, token=resolved_token)
