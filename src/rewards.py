"""Deterministic format, safety/syntax, and SQLite execution rewards for SQL-R1."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
import math
from pathlib import Path
import re
import sqlite3
import time
from typing import Any

import sqlparse
from sqlparse import tokens as T

FORMAT_REASONING_REWARD: float = 0.05
FORMAT_SQL_REWARD: float = 0.05
FORMAT_STRICT_BONUS: float = 0.10
FORMAT_REWARD: float = 0.2
SAFETY_SYNTAX_REWARD: float = 0.3
EXECUTION_ACCURACY_REWARD: float = 1.0
DEFAULT_SQL_TIMEOUT_SECONDS: float = 2.0
PROGRESS_HANDLER_STEPS: int = 1000

FORBIDDEN_SQL_KEYWORDS: frozenset[str] = frozenset(
    {
        "DROP",
        "DELETE",
        "UPDATE",
        "INSERT",
        "ALTER",
        "ATTACH",
        "DETACH",
        "PRAGMA",
        "CREATE",
        "REPLACE",
        "VACUUM",
        "REINDEX",
        "ANALYZE",
        "TRUNCATE",
        "GRANT",
        "REVOKE",
        "EXEC",
        "EXECUTE",
        "BEGIN",
        "COMMIT",
        "ROLLBACK",
        "SAVEPOINT",
        "RELEASE",
        "EXPLAIN",
    }
)

_STRICT_COMPLETION_RE = re.compile(
    r"^\s*<reasoning>(.*?)</reasoning>\s*<sql>(.*?)</sql>\s*$",
    re.DOTALL,
)
_REASONING_BLOCK_RE = re.compile(r"<reasoning>(.*?)</reasoning>", re.DOTALL)
_SQL_BLOCK_RE = re.compile(r"<sql>(.*?)</sql>", re.DOTALL)
_OPEN_SQL_TAG_RE = re.compile(r"<sql\s*>", re.IGNORECASE)
_CLOSE_SQL_TAG_RE = re.compile(r"</sql\s*>", re.IGNORECASE)
_ANY_TAG_RE = re.compile(r"</?(?:reasoning|sql|think|tool_call)\s*>", re.IGNORECASE)

_ALLOWED_SQLITE_ACTIONS: frozenset[int] = frozenset(
    {
        sqlite3.SQLITE_SELECT,
        sqlite3.SQLITE_READ,
        sqlite3.SQLITE_FUNCTION,
        getattr(sqlite3, "SQLITE_RECURSIVE", 33),
    }
)


class UnsafeSQLError(ValueError):
    """Raised when a SQL string fails pre-execution read-only SELECT checks."""


class SQLTimeoutError(TimeoutError):
    """Raised when a SQLite query exceeds the configured execution timeout."""


def build_readonly_sqlite_uri(db_path: Path | str) -> str:
    """Build a cross-platform read-only SQLite URI (`file:<path>?mode=ro`)."""
    resolved = Path(db_path).expanduser().resolve()
    posix_path = resolved.as_posix()
    escaped_path = (
        posix_path.replace("%", "%25")
        .replace("?", "%3f")
        .replace("#", "%23")
    )
    return f"file:{escaped_path}?mode=ro"


def extract_completion_text(completion: str | Sequence[Mapping[str, Any]]) -> str:
    """Normalize a raw string or TRL chat-message completion into a plain string."""
    if isinstance(completion, str):
        return completion
    if isinstance(completion, Sequence) and len(completion) > 0:
        last_item = completion[-1]
        if isinstance(last_item, Mapping) and isinstance(last_item.get("content"), str):
            return last_item["content"]
    return ""


def parse_strict_completion(
    completion: str | Sequence[Mapping[str, Any]],
) -> tuple[str, str] | None:
    """Parse strict `<reasoning>...</reasoning>` followed by `<sql>...</sql>` with non-empty content."""
    text = extract_completion_text(completion)
    if not text:
        return None

    match = _STRICT_COMPLETION_RE.match(text)
    if match is None:
        return None

    reasoning_raw, sql_raw = match.group(1), match.group(2)
    if _ANY_TAG_RE.search(reasoning_raw) or _ANY_TAG_RE.search(sql_raw):
        return None

    reasoning_clean = reasoning_raw.strip()
    sql_clean = sql_raw.strip()
    if not reasoning_clean or not sql_clean:
        return None

    return reasoning_clean, sql_clean


def extract_sql(completion: str | Sequence[Mapping[str, Any]]) -> str | None:
    """Extract non-empty SQL strictly from a single `<sql>...</sql>` block (no bare-SQL fallback)."""
    strict_parsed = parse_strict_completion(completion)
    if strict_parsed is not None:
        return strict_parsed[1]

    text = extract_completion_text(completion)
    if not text:
        return None

    if len(_OPEN_SQL_TAG_RE.findall(text)) != 1 or len(_CLOSE_SQL_TAG_RE.findall(text)) != 1:
        return None

    matches = _SQL_BLOCK_RE.findall(text)
    if len(matches) != 1:
        return None

    sql_body = matches[0]
    if _ANY_TAG_RE.search(sql_body):
        return None

    sql_clean = sql_body.strip()
    return sql_clean if sql_clean else None


def _non_empty_statements(sql: str) -> list[sqlparse.sql.Statement]:
    """Parse `sql` and return statements that contain non-whitespace, non-comment tokens."""
    statements: list[sqlparse.sql.Statement] = []
    for stmt in sqlparse.parse(sql):
        has_content = any(
            tok.ttype not in T.Whitespace
            and tok.ttype not in T.Comment
            and tok.value.strip(" ;\t\r\n") != ""
            for tok in stmt.flatten()
        )
        if has_content:
            statements.append(stmt)
    return statements


def validate_safe_select(sql: str) -> tuple[bool, str]:
    """Verify before execution that `sql` is a single safe, non-destructive SELECT query."""
    if not isinstance(sql, str) or not sql.strip():
        return False, "SQL query is empty."

    statements = _non_empty_statements(sql)
    if not statements:
        return False, "SQL query contains only comments or whitespace."
    if len(statements) != 1:
        return False, "Only a single SQL SELECT statement is permitted."

    statement = statements[0]
    meaningful_words: list[str] = []

    for token in statement.flatten():
        ttype = token.ttype
        if ttype in T.Whitespace or ttype in T.Comment or ttype in T.Punctuation:
            continue
        if ttype is not None and ttype in T.Literal.String.Single:
            continue

        raw_val = token.value.strip()
        if not raw_val:
            continue

        upper_val = raw_val.upper()
        for word in re.findall(r"[A-Z_][A-Z0-9_]*", upper_val):
            if word in FORBIDDEN_SQL_KEYWORDS:
                return False, f"Forbidden SQL keyword detected: {word}"
            if word == "LOAD_EXTENSION":
                return False, "Forbidden SQLite function detected: LOAD_EXTENSION"
            meaningful_words.append(word)

    if not meaningful_words:
        return False, "No valid SQL keywords found."

    first_keyword = meaningful_words[0]
    if first_keyword == "SELECT":
        return True, "OK"
    if first_keyword == "WITH" and "SELECT" in meaningful_words:
        return True, "OK"

    return False, f"Only SELECT queries are permitted (got {first_keyword})."


def has_order_by(sql: str) -> bool:
    """Return True if a top-level `ORDER BY` clause appears in `sql`."""
    if not isinstance(sql, str) or not sql.strip():
        return False

    statements = _non_empty_statements(sql)
    if not statements:
        return False

    depth = 0
    prev_word: str | None = None

    for token in statements[0].flatten():
        ttype = token.ttype
        val = token.value

        if ttype in T.Whitespace or ttype in T.Comment:
            continue
        if ttype is not None and ttype in T.Literal.String:
            continue

        if val == "(":
            depth += 1
            prev_word = None
            continue
        if val == ")":
            depth = max(0, depth - 1)
            prev_word = None
            continue

        if depth == 0:
            upper = val.strip().upper()
            if not upper:
                continue
            for word in upper.split():
                if prev_word == "ORDER" and word == "BY":
                    return True
                prev_word = word

    return False


def execute_sql_readonly(
    db_path: Path | str,
    sql: str,
    timeout: float = DEFAULT_SQL_TIMEOUT_SECONDS,
) -> list[tuple[Any, ...]]:
    """Validate and execute a read-only SELECT query on SQLite with a strict timeout."""
    if timeout <= 0:
        raise ValueError("timeout must be positive.")

    is_safe, reason = validate_safe_select(sql)
    if not is_safe:
        raise UnsafeSQLError(reason)

    target_path = Path(db_path).expanduser().resolve()
    if not target_path.is_file():
        raise FileNotFoundError(f"SQLite database file not found: {target_path}")

    uri = build_readonly_sqlite_uri(target_path)
    deadline = time.perf_counter() + timeout

    def _progress_handler() -> int:
        return 1 if time.perf_counter() > deadline else 0

    def _readonly_authorizer(
        action: int,
        arg1: str | None,
        arg2: str | None,
        dbname: str | None,
        source: str | None,
    ) -> int:
        del arg1, dbname, source
        if action not in _ALLOWED_SQLITE_ACTIONS:
            return sqlite3.SQLITE_DENY
        if action == sqlite3.SQLITE_FUNCTION and arg2 and arg2.lower() == "load_extension":
            return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK

    conn = sqlite3.connect(uri, uri=True, timeout=timeout)
    try:
        conn.set_authorizer(_readonly_authorizer)
        conn.set_progress_handler(_progress_handler, PROGRESS_HANDLER_STEPS)
        cursor = conn.execute(sql)
        return cursor.fetchall()
    except sqlite3.OperationalError as exc:
        msg = str(exc).lower()
        if "interrupted" in msg or time.perf_counter() > deadline:
            raise SQLTimeoutError(
                f"SQLite query exceeded {timeout:.2f}s timeout."
            ) from exc
        raise
    finally:
        conn.set_progress_handler(None, 0)
        conn.close()


def _normalize_cell(value: Any) -> Any:
    """Normalize a single SQLite result cell so tuples remain hashable and comparable."""
    if value is None:
        return None
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, float):
        if math.isnan(value):
            return ("__SQL_NAN__",)
        if math.isinf(value):
            return ("__SQL_INF__", 1 if value > 0 else -1)
        return round(value, 6)
    return value


def compare_result_sets(
    pred_rows: Sequence[Sequence[Any]],
    gold_rows: Sequence[Sequence[Any]],
    gold_sql: str,
) -> bool:
    """Compare predicted vs. gold SQL rows (preserving duplicates; order-sensitive iff gold has ORDER BY)."""
    if len(pred_rows) != len(gold_rows):
        return False

    norm_pred = [tuple(_normalize_cell(cell) for cell in row) for row in pred_rows]
    norm_gold = [tuple(_normalize_cell(cell) for cell in row) for row in gold_rows]

    if has_order_by(gold_sql):
        return norm_pred == norm_gold
    return Counter(norm_pred) == Counter(norm_gold)


def _has_non_empty_tag_block(text: str, block_re: re.Pattern[str]) -> bool:
    """Return True if `text` contains at least one clean, non-empty tag body without nested tags."""
    return any(
        not _ANY_TAG_RE.search(body) and bool(body.strip())
        for body in block_re.findall(text)
    )


def compute_format_reward(completion: str | Sequence[Mapping[str, Any]]) -> float:
    """Compute graduated format reward up to +0.20 (+0.05 `<reasoning>`, +0.05 `<sql>`, +0.10 strict contract)."""
    if parse_strict_completion(completion) is not None:
        return FORMAT_REWARD

    text = extract_completion_text(completion)
    if not text:
        return 0.0

    score = 0.0
    if _has_non_empty_tag_block(text, _REASONING_BLOCK_RE):
        score += FORMAT_REASONING_REWARD
    if _has_non_empty_tag_block(text, _SQL_BLOCK_RE):
        score += FORMAT_SQL_REWARD
    return round(score, 4)


def compute_safety_syntax_reward(
    completion: str | Sequence[Mapping[str, Any]],
    db_path: Path | str,
    timeout: float = DEFAULT_SQL_TIMEOUT_SECONDS,
) -> float:
    """Return +0.3 if extracted SQL is a safe SELECT query that executes cleanly within timeout."""
    sql = extract_sql(completion)
    if sql is None:
        return 0.0

    try:
        execute_sql_readonly(db_path=db_path, sql=sql, timeout=timeout)
    except (UnsafeSQLError, SQLTimeoutError, sqlite3.Error, OSError, ValueError):
        return 0.0
    return SAFETY_SYNTAX_REWARD


def compute_execution_accuracy_reward(
    completion: str | Sequence[Mapping[str, Any]],
    gold_sql: str,
    db_path: Path | str,
    timeout: float = DEFAULT_SQL_TIMEOUT_SECONDS,
) -> float:
    """Return +1.0 if predicted SQL executes safely and matches the gold SQL result set."""
    pred_sql = extract_sql(completion)
    if pred_sql is None:
        return 0.0

    try:
        pred_rows = execute_sql_readonly(db_path=db_path, sql=pred_sql, timeout=timeout)
        gold_rows = execute_sql_readonly(db_path=db_path, sql=gold_sql, timeout=timeout)
    except (UnsafeSQLError, SQLTimeoutError, sqlite3.Error, OSError, ValueError):
        return 0.0

    return (
        EXECUTION_ACCURACY_REWARD
        if compare_result_sets(pred_rows, gold_rows, gold_sql=gold_sql)
        else 0.0
    )


def resolve_db_path(
    db_path: Path | str | None = None,
    db_id: str | None = None,
    db_dir: Path | str | None = None,
) -> Path:
    """Resolve a SQLite database file path from an explicit path or Spider `db_dir`/`db_id`."""
    if db_path is not None:
        return Path(db_path)

    if db_id is not None and db_dir is not None:
        base_dir = Path(db_dir)
        candidates = (
            base_dir / db_id / f"{db_id}.sqlite",
            base_dir / db_id / f"{db_id}.db",
            base_dir / f"{db_id}.sqlite",
            base_dir / f"{db_id}.db",
        )
        for candidate in candidates:
            if candidate.is_file():
                return candidate
        return candidates[0]

    raise ValueError("Either `db_path` or both `db_id` and `db_dir` must be provided.")


def _broadcast_arg(value: Any, count: int, name: str) -> list[Any]:
    """Broadcast a scalar argument or validate a per-completion sequence of length `count`."""
    if isinstance(value, (str, Path)) or not isinstance(value, Sequence):
        return [value] * count
    if len(value) != count:
        raise ValueError(
            f"Expected `{name}` to have length {count}, got {len(value)}."
        )
    return list(value)


def format_reward(completions: Sequence[Any], **kwargs: Any) -> list[float]:
    """TRL-compatible batch format reward (+0.2 per valid completion)."""
    del kwargs
    return [compute_format_reward(comp) for comp in completions]


def safety_syntax_reward(completions: Sequence[Any], **kwargs: Any) -> list[float]:
    """TRL-compatible batch safety & syntax reward (+0.3 per safe executable completion)."""
    count = len(completions)
    if count == 0:
        return []

    timeout = float(kwargs.get("timeout", DEFAULT_SQL_TIMEOUT_SECONDS))
    raw_db_paths = kwargs.get("db_path", kwargs.get("db_paths"))
    raw_db_ids = kwargs.get("db_id")
    db_dir = kwargs.get("db_dir")

    db_paths = _broadcast_arg(raw_db_paths, count, "db_path")
    db_ids = _broadcast_arg(raw_db_ids, count, "db_id")

    rewards: list[float] = []
    for comp, path_item, id_item in zip(completions, db_paths, db_ids):
        resolved = resolve_db_path(db_path=path_item, db_id=id_item, db_dir=db_dir)
        rewards.append(
            compute_safety_syntax_reward(comp, db_path=resolved, timeout=timeout)
        )
    return rewards


def execution_accuracy_reward(
    completions: Sequence[Any], **kwargs: Any
) -> list[float]:
    """TRL-compatible batch execution accuracy reward (+1.0 per result-matching completion)."""
    count = len(completions)
    if count == 0:
        return []

    timeout = float(kwargs.get("timeout", DEFAULT_SQL_TIMEOUT_SECONDS))
    raw_gold = kwargs.get("gold_sql", kwargs.get("query", kwargs.get("sql")))
    if raw_gold is None:
        raise ValueError(
            "`execution_accuracy_reward` requires `gold_sql` (or `query`/`sql`) in kwargs."
        )

    raw_db_paths = kwargs.get("db_path", kwargs.get("db_paths"))
    raw_db_ids = kwargs.get("db_id")
    db_dir = kwargs.get("db_dir")

    gold_sqls = _broadcast_arg(raw_gold, count, "gold_sql")
    db_paths = _broadcast_arg(raw_db_paths, count, "db_path")
    db_ids = _broadcast_arg(raw_db_ids, count, "db_id")

    rewards: list[float] = []
    for comp, gold_item, path_item, id_item in zip(
        completions, gold_sqls, db_paths, db_ids
    ):
        resolved = resolve_db_path(db_path=path_item, db_id=id_item, db_dir=db_dir)
        rewards.append(
            compute_execution_accuracy_reward(
                comp,
                gold_sql=gold_item,
                db_path=resolved,
                timeout=timeout,
            )
        )
    return rewards
