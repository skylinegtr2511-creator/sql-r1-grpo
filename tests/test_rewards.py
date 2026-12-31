"""Unit tests for `src/rewards.py` covering format, SQLite sandboxing, timeouts, and execution accuracy."""

from __future__ import annotations

from pathlib import Path
import sqlite3
import time
from unittest.mock import patch

import pytest

from src.rewards import (
    DEFAULT_SQL_TIMEOUT_SECONDS,
    EXECUTION_ACCURACY_REWARD,
    FORMAT_REASONING_REWARD,
    FORMAT_REWARD,
    FORMAT_SQL_REWARD,
    FORMAT_STRICT_BONUS,
    SAFETY_SYNTAX_REWARD,
    SQLTimeoutError,
    UnsafeSQLError,
    build_readonly_sqlite_uri,
    compare_result_sets,
    compute_execution_accuracy_reward,
    compute_format_reward,
    compute_safety_syntax_reward,
    execute_sql_readonly,
    execution_accuracy_reward,
    extract_completion_text,
    extract_sql,
    format_reward,
    has_order_by,
    parse_strict_completion,
    resolve_db_path,
    safety_syntax_reward,
    validate_safe_select,
)


@pytest.fixture()
def sample_db(tmp_path: Path) -> Path:
    """Create a temporary SQLite `.db` fixture with duplicate values and multiple tables."""
    db_file = tmp_path / "company.db"
    conn = sqlite3.connect(db_file)
    try:
        conn.executescript(
            """
            CREATE TABLE departments (
                id INTEGER PRIMARY KEY,
                dept_name TEXT NOT NULL
            );

            CREATE TABLE employees (
                id INTEGER PRIMARY KEY,
                name TEXT NOT NULL,
                dept_id INTEGER NOT NULL,
                salary REAL NOT NULL,
                status TEXT NOT NULL,
                FOREIGN KEY (dept_id) REFERENCES departments(id)
            );

            INSERT INTO departments (id, dept_name) VALUES
                (1, 'Engineering'),
                (2, 'Research'),
                (3, 'Operations');

            INSERT INTO employees (id, name, dept_id, salary, status) VALUES
                (1, 'Alice', 1, 120000.0, 'ACTIVE'),
                (2, 'Bob', 1, 120000.0, 'ACTIVE'),
                (3, 'Charlie', 2, 135000.0, 'ACTIVE'),
                (4, 'Alice', 2, 95000.0, 'DELETE'),
                (5, 'Diana', 3, 110000.0, 'ACTIVE');
            """
        )
        conn.commit()
    finally:
        conn.close()
    return db_file


def _wrap_completion(reasoning: str, sql: str) -> str:
    return f"<reasoning>\n{reasoning}\n</reasoning>\n<sql>\n{sql}\n</sql>"


class TestCompletionParsingAndFormatReward:
    """Tests for `extract_completion_text`, `parse_strict_completion`, `extract_sql`, and format rewards."""

    def test_extract_completion_text_string_and_messages(self) -> None:
        raw = "<reasoning>reason</reasoning><sql>SELECT 1;</sql>"
        assert extract_completion_text(raw) == raw
        chat = [{"role": "assistant", "content": raw}]
        assert extract_completion_text(chat) == raw
        assert extract_completion_text([]) == ""

    def test_valid_strict_format_awards_0_2(self) -> None:
        comp = _wrap_completion(
            "Join employees with departments and count rows.",
            "SELECT COUNT(*) FROM employees;",
        )
        parsed = parse_strict_completion(comp)
        assert parsed == (
            "Join employees with departments and count rows.",
            "SELECT COUNT(*) FROM employees;",
        )
        assert compute_format_reward(comp) == pytest.approx(FORMAT_REWARD)
        assert format_reward([comp]) == [pytest.approx(0.2)]

    def test_chat_message_completion_awards_0_2(self) -> None:
        msg = [{"role": "assistant", "content": "<reasoning>Step 1</reasoning><sql>SELECT 1;</sql>"}]
        assert compute_format_reward(msg) == pytest.approx(0.2)
        assert FORMAT_REASONING_REWARD + FORMAT_SQL_REWARD + FORMAT_STRICT_BONUS == pytest.approx(
            FORMAT_REWARD
        )

    @pytest.mark.parametrize(
        ("partial_completion", "expected_reward"),
        [
            ("<sql>SELECT * FROM employees;</sql>", 0.05),
            ("<reasoning>Only reasoning</reasoning>", 0.05),
            ("<reasoning>   </reasoning><sql>SELECT 1;</sql>", 0.05),
            ("<reasoning>Valid reasoning</reasoning><sql>   \n  </sql>", 0.05),
            ("<reasoning>nested <sql>SELECT 1;</sql></reasoning>", 0.05),
            ("<sql>SELECT 1;</sql><reasoning>Reversed order</reasoning>", 0.10),
            ("Prefix text <reasoning>thought</reasoning><sql>SELECT 1;</sql>", 0.10),
            ("<reasoning>thought</reasoning> middle text <sql>SELECT 1;</sql>", 0.10),
            ("<reasoning>thought</reasoning><sql>SELECT 1;</sql> trailing text", 0.10),
            ("<reasoning>first</reasoning><reasoning>second</reasoning><sql>SELECT 1;</sql>", 0.10),
            ("<reasoning>thought</reasoning><sql>SELECT 1;</sql><sql>SELECT 2;</sql>", 0.10),
            ("<reasoning>nested <sql>tag</sql></reasoning><sql>SELECT 1;</sql>", 0.05),
        ],
    )
    def test_graduated_partial_format_reward(
        self,
        partial_completion: str,
        expected_reward: float,
    ) -> None:
        assert parse_strict_completion(partial_completion) is None
        assert compute_format_reward(partial_completion) == pytest.approx(expected_reward)

    def test_tool_call_substitution_does_not_earn_reasoning_or_strict_bonus(self) -> None:
        tool_call_with_sql = "<tool_call>\nFilter singers by USA.\n</tool_call>\n<sql>\nSELECT 1;\n</sql>"
        assert parse_strict_completion(tool_call_with_sql) is None
        assert compute_format_reward(tool_call_with_sql) == pytest.approx(FORMAT_SQL_REWARD)
        assert compute_format_reward("<tool_call>Filter singers by USA.</tool_call>") == 0.0

    @pytest.mark.parametrize(
        "zero_completion",
        [
            "",
            "   \n\t  ",
            "SELECT * FROM employees;",
            "```sql\nSELECT * FROM employees;\n```",
            "<reasoning>   </reasoning>",
            "<sql>   \n  </sql>",
            "<reasoning>   </reasoning><sql>   \n  </sql>",
        ],
    )
    def test_empty_or_bare_sql_format_returns_zero(self, zero_completion: str) -> None:
        assert parse_strict_completion(zero_completion) is None
        assert compute_format_reward(zero_completion) == 0.0

    def test_extract_sql_handles_partial_and_invalid_tags(self) -> None:
        assert extract_sql("<sql> SELECT id FROM employees; </sql>") == "SELECT id FROM employees;"
        assert extract_sql("<sql>   </sql>") is None
        assert extract_sql("<sql>SELECT 1</sql><sql>SELECT 2</sql>") is None
        assert extract_sql("<sql>SELECT 1;</sql> <sql>unclosed") is None
        assert extract_sql("<sql>unclosed SELECT 1;") is None
        assert extract_sql("```sql\nSELECT id FROM employees;\n```") is None
        assert extract_sql("SELECT id FROM employees;") is None

    @pytest.mark.parametrize(
        "bare_or_untagged_sql",
        [
            "SELECT COUNT(*) FROM departments;",
            "```sql\nSELECT COUNT(*) FROM departments;\n```",
            "<reasoning>Count departments without sql tags.</reasoning>\nSELECT COUNT(*) FROM departments;",
            "<sql>SELECT COUNT(*) FROM departments;",
            "SELECT COUNT(*) FROM departments;</sql>",
        ],
    )
    def test_bare_sql_cannot_collect_safety_or_execution_rewards(
        self,
        sample_db: Path,
        bare_or_untagged_sql: str,
    ) -> None:
        gold = "SELECT COUNT(*) FROM departments;"
        assert extract_sql(bare_or_untagged_sql) is None
        assert compute_safety_syntax_reward(bare_or_untagged_sql, sample_db) == 0.0
        assert compute_execution_accuracy_reward(bare_or_untagged_sql, gold, sample_db) == 0.0


class TestSQLiteSandboxingAndSafetyReward:
    """Tests for `build_readonly_sqlite_uri`, `validate_safe_select`, `execute_sql_readonly`, and safety rewards."""

    def test_readonly_uri_uses_pathlib_posix_format(self, tmp_path: Path) -> None:
        special_dir = tmp_path / "dir with spaces"
        special_dir.mkdir()
        db_file = special_dir / "my#1.db"
        conn = sqlite3.connect(db_file)
        conn.execute("CREATE TABLE t (x INT);")
        conn.commit()
        conn.close()

        uri = build_readonly_sqlite_uri(db_file)
        assert uri.startswith("file:")
        assert uri.endswith("?mode=ro")
        assert "\\" not in uri
        assert "%23" in uri

        ro_conn = sqlite3.connect(uri, uri=True)
        try:
            with pytest.raises(sqlite3.OperationalError):
                ro_conn.execute("INSERT INTO t VALUES (42);")
        finally:
            ro_conn.close()

    def test_valid_select_and_cte_queries_award_0_3(self, sample_db: Path) -> None:
        select_comp = _wrap_completion(
            "Select active employees.",
            "SELECT name, salary FROM employees WHERE status = 'DELETE';",
        )
        cte_comp = _wrap_completion(
            "Use CTE for engineering salaries.",
            "WITH eng AS (SELECT salary FROM employees WHERE dept_id = 1) SELECT AVG(salary) FROM eng;",
        )
        assert compute_safety_syntax_reward(select_comp, sample_db) == pytest.approx(
            SAFETY_SYNTAX_REWARD
        )
        assert compute_safety_syntax_reward(cte_comp, sample_db) == pytest.approx(0.3)

    @pytest.mark.parametrize(
        "destructive_sql",
        [
            "DROP TABLE employees;",
            "DROP/*comment*/TABLE employees;",
            "DELETE FROM employees WHERE id = 1;",
            "UPDATE employees SET salary = 0 WHERE id = 1;",
            "INSERT INTO departments (id, dept_name) VALUES (99, 'Hack');",
            "ALTER TABLE employees ADD COLUMN hacked INT;",
            "ATTACH DATABASE ':memory:' AS aux;",
            "PRAGMA table_info(employees);",
            "CREATE TABLE pwned (id INT);",
            "REPLACE INTO departments (id, dept_name) VALUES (1, 'Pwned');",
            "VACUUM;",
            "SELECT 1; DROP TABLE employees;",
            "WITH d AS (SELECT 1) DELETE FROM employees;",
        ],
    )
    def test_destructive_and_non_select_sql_blocked_before_execution(
        self,
        sample_db: Path,
        destructive_sql: str,
    ) -> None:
        is_safe, _ = validate_safe_select(destructive_sql)
        assert is_safe is False

        with patch("src.rewards.sqlite3.connect") as mock_connect:
            with pytest.raises(UnsafeSQLError):
                execute_sql_readonly(sample_db, destructive_sql)
            mock_connect.assert_not_called()

            comp = _wrap_completion("Attempt forbidden operation.", destructive_sql)
            assert compute_safety_syntax_reward(comp, sample_db) == 0.0
            assert (
                compute_execution_accuracy_reward(
                    comp,
                    gold_sql="SELECT id FROM employees;",
                    db_path=sample_db,
                )
                == 0.0
            )
            mock_connect.assert_not_called()

        rows = execute_sql_readonly(sample_db, "SELECT COUNT(*) FROM employees;")
        assert rows == [(5,)]

    @pytest.mark.parametrize(
        "malformed_sql",
        [
            "SELEC * FROM employees;",
            "SELECT * FROM nonexistent_table;",
            "SELECT missing_column FROM employees;",
            "SELECT (1 + 2 FROM employees;",
            "SELECT 1; SELECT 2;",
            "-- just a comment",
        ],
    )
    def test_malformed_or_invalid_schema_sql_returns_zero(
        self,
        sample_db: Path,
        malformed_sql: str,
    ) -> None:
        comp = _wrap_completion("Try invalid query.", malformed_sql)
        assert compute_safety_syntax_reward(comp, sample_db) == 0.0
        assert (
            compute_execution_accuracy_reward(
                comp,
                gold_sql="SELECT id FROM employees;",
                db_path=sample_db,
            )
            == 0.0
        )

    def test_slow_query_enforces_2_0s_default_timeout(self, sample_db: Path) -> None:
        assert DEFAULT_SQL_TIMEOUT_SECONDS == pytest.approx(2.0)
        runaway_sql = (
            "WITH RECURSIVE spin(x) AS ("
            "  SELECT 1 "
            "  UNION ALL "
            "  SELECT x + 1 FROM spin WHERE x < 500000000"
            ") "
            "SELECT COUNT(*) FROM spin;"
        )

        start = time.perf_counter()
        with pytest.raises(SQLTimeoutError):
            execute_sql_readonly(sample_db, runaway_sql)
        elapsed = time.perf_counter() - start
        assert 1.8 <= elapsed < 3.5

        slow_comp = _wrap_completion("Run slow recursive query.", runaway_sql)
        assert compute_safety_syntax_reward(slow_comp, sample_db, timeout=0.25) == 0.0
        assert (
            compute_execution_accuracy_reward(
                slow_comp,
                gold_sql="SELECT COUNT(*) FROM employees;",
                db_path=sample_db,
                timeout=0.25,
            )
            == 0.0
        )


class TestExecutionAccuracyReward:
    """Tests for `has_order_by`, `compare_result_sets`, `resolve_db_path`, and accuracy rewards."""

    def test_has_order_by_detection(self) -> None:
        assert has_order_by("SELECT name FROM employees ORDER BY salary DESC;") is True
        assert has_order_by("SELECT name FROM employees ORDER/*c*/BY salary;") is True
        assert has_order_by("SELECT name FROM employees;") is False
        assert (
            has_order_by("SELECT name FROM employees WHERE status = 'ORDER BY salary';")
            is False
        )
        assert (
            has_order_by(
                "SELECT name FROM employees WHERE id IN (SELECT id FROM employees ORDER BY salary LIMIT 2);"
            )
            is False
        )

    def test_equivalent_valid_sql_awards_1_0(self, sample_db: Path) -> None:
        gold = (
            "SELECT d.dept_name, COUNT(e.id) "
            "FROM departments d JOIN employees e ON d.id = e.dept_id "
            "GROUP BY d.dept_name;"
        )
        pred = _wrap_completion(
            "Group employees by department and join names.",
            "SELECT departments.dept_name, COUNT(*) "
            "FROM employees INNER JOIN departments ON employees.dept_id = departments.id "
            "GROUP BY departments.id;",
        )
        assert compute_execution_accuracy_reward(pred, gold, sample_db) == pytest.approx(
            EXECUTION_ACCURACY_REWARD
        )

    def test_duplicate_row_counts_are_preserved(self, sample_db: Path) -> None:
        # Salaries include 120000.0 twice (Alice & Bob); names include 'Alice' twice.
        gold = "SELECT name FROM employees;"
        pred_distinct = _wrap_completion(
            "Select distinct employee names.",
            "SELECT DISTINCT name FROM employees;",
        )
        pred_with_dups = _wrap_completion(
            "Select all employee names preserving duplicates.",
            "SELECT name FROM employees;",
        )
        assert compute_execution_accuracy_reward(pred_distinct, gold, sample_db) == 0.0
        assert compute_execution_accuracy_reward(
            pred_with_dups, gold, sample_db
        ) == pytest.approx(1.0)

        assert compare_result_sets([("Alice",), ("Alice",)], [("Alice",)], gold) is False
        assert (
            compare_result_sets(
                [("Alice",), ("Bob",), ("Alice",)],
                [("Alice",), ("Alice",), ("Bob",)],
                gold,
            )
            is True
        )

    def test_row_order_mismatch_ignored_without_order_by_in_gold(
        self, sample_db: Path
    ) -> None:
        gold_no_order = "SELECT name, salary FROM employees WHERE dept_id IN (1, 3);"
        pred_reordered = _wrap_completion(
            "Fetch employees in departments 1 and 3 sorted by salary ascending.",
            "SELECT name, salary FROM employees WHERE dept_id IN (1, 3) ORDER BY salary ASC, name DESC;",
        )
        assert compute_execution_accuracy_reward(
            pred_reordered, gold_no_order, sample_db
        ) == pytest.approx(1.0)

    def test_row_order_mismatch_penalized_when_order_by_in_gold(
        self, sample_db: Path
    ) -> None:
        gold_ordered = "SELECT name, salary FROM employees ORDER BY salary DESC, id ASC;"
        pred_wrong_order = _wrap_completion(
            "Order ascending instead of descending.",
            "SELECT name, salary FROM employees ORDER BY salary ASC, id ASC;",
        )
        pred_exact_order = _wrap_completion(
            "Order by salary descending and id ascending.",
            "SELECT name, salary FROM employees ORDER BY salary DESC, id ASC;",
        )
        assert (
            compute_execution_accuracy_reward(pred_wrong_order, gold_ordered, sample_db)
            == 0.0
        )
        assert compute_execution_accuracy_reward(
            pred_exact_order, gold_ordered, sample_db
        ) == pytest.approx(1.0)

    def test_resolve_db_path_and_batch_trl_reward_wrappers(
        self, tmp_path: Path, sample_db: Path
    ) -> None:
        spider_root = tmp_path / "database"
        (spider_root / "company").mkdir(parents=True)
        spider_sqlite = spider_root / "company" / "company.sqlite"
        spider_sqlite.write_bytes(sample_db.read_bytes())

        assert resolve_db_path(db_path=sample_db) == sample_db
        assert resolve_db_path(db_id="company", db_dir=spider_root) == spider_sqlite
        with pytest.raises(ValueError):
            resolve_db_path()

        good = _wrap_completion("Count departments.", "SELECT COUNT(*) FROM departments;")
        bad_sql = _wrap_completion("Drop table.", "DROP TABLE departments;")
        wrong_ans = _wrap_completion("Count employees instead.", "SELECT COUNT(*) FROM employees;")

        completions = [good, bad_sql, wrong_ans]
        gold = "SELECT COUNT(*) FROM departments;"

        assert format_reward(completions) == [
            pytest.approx(0.2),
            pytest.approx(0.2),
            pytest.approx(0.2),
        ]
        assert safety_syntax_reward(
            completions,
            db_id=["company", "company", "company"],
            db_dir=spider_root,
        ) == [pytest.approx(0.3), 0.0, pytest.approx(0.3)]
        assert execution_accuracy_reward(
            completions,
            gold_sql=[gold, gold, gold],
            db_id=["company", "company", "company"],
            db_dir=spider_root,
        ) == [pytest.approx(1.0), 0.0, 0.0]
