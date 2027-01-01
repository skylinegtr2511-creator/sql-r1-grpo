"""Phase 4 unit tests for `notebooks/run_colab_v2.ipynb` structure, AST validity, and cell logic."""

from __future__ import annotations

import ast
import io
import json
from pathlib import Path
import re
import subprocess
import sys
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

from huggingface_hub.errors import EntryNotFoundError
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_V2_PATH = REPO_ROOT / "notebooks" / "run_colab_v2.ipynb"

DEFAULT_V1_REPO = "Seb567YU/sql-r1-qwen3-4b-lora"
DEFAULT_V2_REPO = "Seb567YU/sql-r1-qwen3-4b-lora-v2"


def _load_v2_notebook() -> tuple[dict[str, Any], list[str], list[str]]:
    """Parse `notebooks/run_colab_v2.ipynb` and return `(nb_dict, markdown_sources, code_sources)`."""
    raw_text = NOTEBOOK_V2_PATH.read_text(encoding="utf-8")
    nb = json.loads(raw_text)
    cells = nb["cells"]
    md_sources = ["".join(c.get("source", [])) for c in cells if c.get("cell_type") == "markdown"]
    code_sources = ["".join(c.get("source", [])) for c in cells if c.get("cell_type") == "code"]
    return nb, md_sources, code_sources


def _strip_notebook_shell_magics(src: str) -> str:
    """Strip leading `!` shell lines (such as `!nvidia-smi` or `!pip install`) for Python AST/exec."""
    return "\n".join(
        line for line in src.splitlines() if not line.lstrip().startswith("!")
    )


def _sample_eval_report(
    num_samples: int | None = 1034,
    ex: float = 0.82,
    safety: float = 0.96,
    fmt: float = 0.95,
    truncated_count: int | None = 12,
    total_failures: int | None = 186,
) -> dict[str, Any]:
    """Create a synthetic `eval_bench.py` JSON report payload for notebook cell tests."""
    payload: dict[str, Any] = {
        "execution_accuracy": ex,
        "syntax_safety_rate": safety,
        "format_compliance_rate": fmt,
        "failure_category_counts": {
            "missing_or_malformed_sql_tag": 12,
            "unsafe_or_syntax_timeout_error": 18,
            "result_mismatch_with_format_violation": 6,
            "result_set_mismatch": 150,
        },
    }
    if num_samples is not None:
        payload["num_samples"] = num_samples
    if truncated_count is not None and num_samples:
        payload["truncated_count"] = truncated_count
        payload["truncation_rate"] = round(truncated_count / num_samples, 6)
    if total_failures is not None:
        payload["total_failures"] = total_failures
    return payload


class TestColabV2NotebookStructure:
    """Validate nbformat v4 schema, cell layout, AST parsing, and safety invariants."""

    def test_valid_nbformat_json_intro_and_seven_ast_parseable_code_cells(self) -> None:
        nb, md_sources, code_sources = _load_v2_notebook()

        assert nb["nbformat"] == 4
        assert nb["nbformat_minor"] >= 4
        assert isinstance(nb.get("metadata"), dict)

        cells = nb["cells"]
        assert len(md_sources) == 1
        assert len(code_sources) == 7
        assert len(cells) == 8
        assert cells[0]["cell_type"] == "markdown"
        assert all(c["cell_type"] == "code" for c in cells[1:])

        seen_ids: set[str] = set()
        cell_id_pattern = re.compile(r"^[a-zA-Z0-9-_]{1,64}$")
        for cell in cells:
            cell_id = cell.get("id")
            assert isinstance(cell_id, str) and cell_id_pattern.match(cell_id)
            assert cell_id not in seen_ids
            seen_ids.add(cell_id)
            assert isinstance(cell.get("metadata"), dict)
            assert isinstance(cell.get("source"), list)
            assert all(isinstance(line, str) for line in cell["source"])
            if cell["cell_type"] == "code":
                assert isinstance(cell.get("outputs"), list)
                assert "execution_count" in cell

        intro_md = md_sources[0]
        assert (
            "Phase 4: Full-dev n=1,034 baseline matrix + GRPO v2 — "
            "run cells step by step, do not click Run all until ready"
        ) in intro_md

        for idx, src in enumerate(code_sources, start=1):
            python_only = _strip_notebook_shell_magics(src)
            tree = ast.parse(python_only, filename=f"run_colab_v2_cell_{idx}.py")
            assert isinstance(tree, ast.Module)
            # Cells 3-7 must be pure Python with zero `!` shell commands
            if idx >= 3:
                assert not any(
                    line.lstrip().startswith("!") for line in src.splitlines()
                ), f"Cell {idx} must not use `!` shell magic."

        joined_code = "\n".join(code_sources)
        assert "/content/" not in joined_code
        assert "D:\\" not in joined_code

    def test_cell_1_gpu_check_and_strict_v1_v2_secret_isolation(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        _, _, code_sources = _load_v2_notebook()
        cell_1_raw = code_sources[0]
        assert "!nvidia-smi" in cell_1_raw
        assert "!nvcc --version" in cell_1_raw
        assert "torch.cuda.is_available()" in cell_1_raw

        cell_1_py = _strip_notebook_shell_magics(cell_1_raw)

        def _exec_cell_1(secrets: dict[str, str | None]) -> dict[str, Any]:
            def _fake_get(key: str) -> str | None:
                if key not in secrets:
                    raise KeyError(f"Secret {key!r} not found")
                return secrets[key]

            fake_colab = SimpleNamespace(userdata=SimpleNamespace(get=_fake_get))
            fake_props = SimpleNamespace(total_memory=40 * (1024**3))
            fake_disk = SimpleNamespace(free=100 * (1024**3))

            monkeypatch.setitem(sys.modules, "google", SimpleNamespace(colab=fake_colab))
            monkeypatch.setitem(sys.modules, "google.colab", fake_colab)
            monkeypatch.delenv("HF_TOKEN", raising=False)
            monkeypatch.delenv("HF_MODEL_REPO", raising=False)
            monkeypatch.delenv("HF_MODEL_REPO_V2", raising=False)

            ns: dict[str, Any] = {}
            with (
                patch("torch.cuda.is_available", return_value=True),
                patch("torch.cuda.get_device_name", return_value="NVIDIA A100-SXM4-40GB"),
                patch("torch.cuda.get_device_properties", return_value=fake_props),
                patch("shutil.disk_usage", return_value=fake_disk),
            ):
                exec(compile(cell_1_py, "cell_1.py", "exec"), ns)
            return ns

        # 1. Missing or empty HF_TOKEN fails loudly
        with pytest.raises(RuntimeError, match="HF_TOKEN"):
            _exec_cell_1({})
        with pytest.raises(RuntimeError, match="HF_TOKEN"):
            _exec_cell_1({"HF_TOKEN": "   "})

        # 2. Default V1_REPO and V2_REPO when optional repo secrets are absent
        ns_defaults = _exec_cell_1({"HF_TOKEN": "hf_test_secret"})
        assert ns_defaults["V1_REPO"] == DEFAULT_V1_REPO
        assert ns_defaults["V2_REPO"] == DEFAULT_V2_REPO

        # 3. Setting HF_MODEL_REPO updates V1_REPO ONLY — V2_REPO NEVER falls back to HF_MODEL_REPO
        ns_v1_custom = _exec_cell_1(
            {
                "HF_TOKEN": "hf_test_secret",
                "HF_MODEL_REPO": "custom-org/custom-v1-repo",
            }
        )
        assert ns_v1_custom["V1_REPO"] == "custom-org/custom-v1-repo"
        assert ns_v1_custom["V2_REPO"] == DEFAULT_V2_REPO

        # 4. Setting HF_MODEL_REPO_V2 updates V2_REPO independently
        ns_v2_custom = _exec_cell_1(
            {
                "HF_TOKEN": "hf_test_secret",
                "HF_MODEL_REPO": "custom-org/custom-v1-repo",
                "HF_MODEL_REPO_V2": "custom-org/custom-v2-repo",
            }
        )
        assert ns_v2_custom["V1_REPO"] == "custom-org/custom-v1-repo"
        assert ns_v2_custom["V2_REPO"] == "custom-org/custom-v2-repo"

    def test_cell_2_prints_package_versions_and_logs_into_hf_hub(self) -> None:
        _, _, code_sources = _load_v2_notebook()
        cell_2_src = code_sources[1]

        assert "https://github.com/skylinegtr2511-creator/sql-r1-grpo.git" in cell_2_src
        assert "requirements.txt" in cell_2_src
        assert "gdown" in cell_2_src
        assert "vllm" in cell_2_src
        assert "from huggingface_hub import login" in cell_2_src
        assert "login(" in cell_2_src

        for expected_expr in (
            "torch.__version__",
            "torch.cuda.is_available()",
            "torch.version.cuda",
            "transformers.__version__",
            "trl.__version__",
            "datasets.__version__",
            "huggingface_hub.__version__",
            "vllm.__version__",
        ):
            assert expected_expr in cell_2_src

    def test_cell_3_verifies_spider_assets_and_preserves_ast_guard(self) -> None:
        _, _, code_sources = _load_v2_notebook()
        cell_3_src = code_sources[2]

        assert "1403EGqzIDoHMdQF4c9Bkyl7dZLZ5Wt6J" in cell_3_src
        assert '"dev.json"' in cell_3_src
        assert '"database"' in cell_3_src
        assert "strip_spider_sql_ast" in cell_3_src


class TestColabV2EvalAndTrainingCells:
    """Validate Cells 4, 5, 6, and 7 both structurally and via mocked execution."""

    def test_cell_4_streaming_full_matrix_v1_download_and_safe_hub_paths(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        _, _, code_sources = _load_v2_notebook()
        cell_4_src = code_sources[3]

        # Structural & AST assertions
        assert "def run_stream(" in cell_4_src
        assert "subprocess.Popen(" in cell_4_src
        assert "stdout=subprocess.PIPE" in cell_4_src
        assert "stderr=subprocess.STDOUT" in cell_4_src
        assert "text=True" in cell_4_src
        assert "bufsize=1" in cell_4_src
        assert '"PYTHONUNBUFFERED": "1"' in cell_4_src
        assert "CalledProcessError" in cell_4_src
        assert "RUN_FULL_BASE_MATRIX = True" in cell_4_src
        assert "RUN_V1_AT_1024 = True" in cell_4_src
        assert "--max-samples" not in cell_4_src
        assert '"--max-model-len"' in cell_4_src
        assert '"4096"' in cell_4_src
        assert '"--max-new-tokens"' in cell_4_src
        assert '"512"' in cell_4_src
        assert '"1024"' in cell_4_src
        assert '"last-checkpoint/*"' in cell_4_src
        assert '"eval/*"' in cell_4_src
        assert "eval/eval_base.json" not in cell_4_src
        assert "eval/eval_grpo.json" not in cell_4_src

        # Behavioral execution test of Cell 4 in tmp_path
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("HF_TOKEN", "hf_unit_test_token")
        monkeypatch.setenv("HF_MODEL_REPO", DEFAULT_V1_REPO)

        recorded_popen_calls: list[tuple[list[str], dict[str, Any]]] = []

        class _FakePopen:
            def __init__(self, cmd: list[str], **kwargs: Any) -> None:
                recorded_popen_calls.append((list(cmd), kwargs))
                out_idx = cmd.index("--output") + 1
                out_file = Path(cmd[out_idx])
                out_file.parent.mkdir(parents=True, exist_ok=True)
                out_file.write_text(
                    json.dumps(_sample_eval_report()),
                    encoding="utf-8",
                )
                self.stdout = io.StringIO(f"streamed log for {out_file.name}\n")
                self._returncode = 0

            def wait(self) -> int:
                return self._returncode

            def __enter__(self) -> "_FakePopen":
                return self

            def __exit__(self, *_: Any) -> None:
                return None

        fake_api = MagicMock()
        fake_snapshot = MagicMock()

        ns: dict[str, Any] = {}
        with (
            patch("subprocess.Popen", side_effect=_FakePopen),
            patch("huggingface_hub.HfApi", return_value=fake_api),
            patch("huggingface_hub.snapshot_download", side_effect=fake_snapshot),
        ):
            exec(compile(cell_4_src, "cell_4.py", "exec"), ns)

        assert len(recorded_popen_calls) == 3
        for cmd, kwargs in recorded_popen_calls:
            assert "--max-samples" not in cmd
            assert "--backend" in cmd and cmd[cmd.index("--backend") + 1] == "vllm"
            assert "--max-model-len" in cmd and cmd[cmd.index("--max-model-len") + 1] == "4096"
            assert "--greedy" in cmd
            assert kwargs["stdout"] == subprocess.PIPE
            assert kwargs["stderr"] == subprocess.STDOUT
            assert kwargs["text"] is True
            assert kwargs["bufsize"] == 1
            assert kwargs["env"]["PYTHONUNBUFFERED"] == "1"

        assert recorded_popen_calls[0][0][recorded_popen_calls[0][0].index("--max-new-tokens") + 1] == "512"
        assert recorded_popen_calls[0][0][recorded_popen_calls[0][0].index("--output") + 1] == "outputs/eval_base_full_512.json"
        assert recorded_popen_calls[1][0][recorded_popen_calls[1][0].index("--max-new-tokens") + 1] == "1024"
        assert recorded_popen_calls[1][0][recorded_popen_calls[1][0].index("--output") + 1] == "outputs/eval_base_full_1024.json"
        assert recorded_popen_calls[2][0][recorded_popen_calls[2][0].index("--adapter") + 1] == "outputs/colab_a100_v1"
        assert recorded_popen_calls[2][0][recorded_popen_calls[2][0].index("--max-new-tokens") + 1] == "1024"
        assert recorded_popen_calls[2][0][recorded_popen_calls[2][0].index("--output") + 1] == "outputs/eval_grpo_v1_1024.json"

        fake_snapshot.assert_called_once_with(
            repo_id=DEFAULT_V1_REPO,
            repo_type="model",
            local_dir="outputs/colab_a100_v1",
            ignore_patterns=["last-checkpoint/*", "eval/*"],
            token="hf_unit_test_token",
        )
        fake_api.create_repo.assert_called_once_with(
            repo_id=DEFAULT_V1_REPO,
            repo_type="model",
            private=True,
            exist_ok=True,
        )

        uploaded_paths = [
            call.kwargs["path_in_repo"] for call in fake_api.upload_file.call_args_list
        ]
        assert uploaded_paths == [
            "eval/eval_base_full_512.json",
            "eval/eval_base_full_1024.json",
            "eval/eval_grpo_v1_1024.json",
        ]
        assert "eval/eval_base.json" not in uploaded_paths
        assert "eval/eval_grpo.json" not in uploaded_paths

        stdout_text = capsys.readouterr().out
        assert "streamed log for eval_base_full_512.json" in stdout_text
        assert "Failure category counts:" in stdout_text

        # Verify run_stream raises CalledProcessError on non-zero exit
        class _FailingPopen:
            def __init__(self, *_: Any, **__: Any) -> None:
                self.stdout = io.StringIO("fatal error\n")

            def wait(self) -> int:
                return 2

            def __enter__(self) -> "_FailingPopen":
                return self

            def __exit__(self, *_: Any) -> None:
                return None

        with (
            patch("subprocess.Popen", side_effect=_FailingPopen),
            pytest.raises(subprocess.CalledProcessError),
        ):
            ns["run_stream"](["python", "-m", "src.eval_bench"])

        # Verify FileNotFoundError when eval_bench exits 0 without writing output JSON
        class _NoOutputPopen:
            def __init__(self, *_: Any, **__: Any) -> None:
                self.stdout = io.StringIO("")

            def wait(self) -> int:
                return 0

            def __enter__(self) -> "_NoOutputPopen":
                return self

            def __exit__(self, *_: Any) -> None:
                return None

        for existing in (tmp_path / "outputs").glob("*.json"):
            existing.unlink()
        with (
            patch("subprocess.Popen", side_effect=_NoOutputPopen),
            patch("huggingface_hub.HfApi", return_value=MagicMock()),
            pytest.raises(FileNotFoundError),
        ):
            exec(compile(cell_4_src, "cell_4_missing_out.py", "exec"), {})

        # Verify clear skip messages when both flags are False
        capsys.readouterr()
        cell_4_skipped = (
            cell_4_src.replace("RUN_FULL_BASE_MATRIX = True", "RUN_FULL_BASE_MATRIX = False", 1)
            .replace("RUN_V1_AT_1024 = True", "RUN_V1_AT_1024 = False", 1)
        )
        exec(compile(cell_4_skipped, "cell_4_skipped.py", "exec"), {})
        skip_out = capsys.readouterr().out
        assert "RUN_FULL_BASE_MATRIX=False" in skip_out
        assert "RUN_V1_AT_1024=False" in skip_out

    def test_cell_5_v2_training_post_eval_strict_v2_repo_and_error_guards(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        _, _, code_sources = _load_v2_notebook()
        cell_5_src = code_sources[4]

        # Structural checks: Cell 5 must point to v2 config/output/repo and never mention HF_MODEL_REPO
        assert "RUN_V2_TRAINING = True" in cell_5_src
        assert "RUN_V2_POST_EVAL = True" in cell_5_src
        assert "configs/colab_a100_v2.yaml" in cell_5_src
        assert "outputs/colab_a100_v2" in cell_5_src
        assert "outputs/eval_grpo_v2.json" in cell_5_src
        assert "eval/eval_grpo_v2.json" in cell_5_src
        assert DEFAULT_V2_REPO in cell_5_src
        assert "HF_MODEL_REPO_V2" in cell_5_src
        assert re.search(r"\bHF_MODEL_REPO\b", cell_5_src) is None
        assert "FileNotFoundError" in cell_5_src
        assert "HF_TOKEN" in cell_5_src

        # Runtime check 1: Even when HF_MODEL_REPO points to a v1 repo and HF_MODEL_REPO_V2 is unset,
        # Cell 5 uploads strictly to DEFAULT_V2_REPO ("Seb567YU/sql-r1-qwen3-4b-lora-v2").
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("HF_TOKEN", "hf_v2_token")
        monkeypatch.setenv("HF_MODEL_REPO", "trap-user/v1-repo-should-never-be-used")
        monkeypatch.delenv("HF_MODEL_REPO_V2", raising=False)

        recorded_cmds: list[list[str]] = []

        def _fake_run_stream(cmd: list[str]) -> None:
            cmd_list = [str(x) for x in cmd]
            recorded_cmds.append(cmd_list)
            if "src.eval_bench" in cmd_list:
                out_file = Path(cmd_list[cmd_list.index("--output") + 1])
                out_file.parent.mkdir(parents=True, exist_ok=True)
                out_file.write_text(
                    json.dumps(_sample_eval_report(ex=0.86)),
                    encoding="utf-8",
                )

        fake_api = MagicMock()
        with patch("huggingface_hub.HfApi", return_value=fake_api):
            exec(compile(cell_5_src, "cell_5.py", "exec"), {"run_stream": _fake_run_stream})

        assert len(recorded_cmds) == 2
        assert recorded_cmds[0][-3:] == ["src.train_grpo", "--config", "configs/colab_a100_v2.yaml"]
        eval_cmd = recorded_cmds[1]
        assert eval_cmd[eval_cmd.index("--adapter") + 1] == "outputs/colab_a100_v2"
        assert eval_cmd[eval_cmd.index("--max-model-len") + 1] == "4096"
        assert eval_cmd[eval_cmd.index("--max-new-tokens") + 1] == "1024"
        assert "--greedy" in eval_cmd
        assert eval_cmd[eval_cmd.index("--output") + 1] == "outputs/eval_grpo_v2.json"

        fake_api.create_repo.assert_called_once_with(
            repo_id=DEFAULT_V2_REPO,
            repo_type="model",
            private=True,
            exist_ok=True,
        )
        fake_api.upload_file.assert_called_once_with(
            path_or_fileobj="outputs/eval_grpo_v2.json",
            path_in_repo="eval/eval_grpo_v2.json",
            repo_id=DEFAULT_V2_REPO,
            repo_type="model",
        )
        out_text = capsys.readouterr().out
        assert "86.00%" in out_text
        assert "Failure category counts:" in out_text

        # Runtime check 2: Missing outputs/eval_grpo_v2.json raises FileNotFoundError
        (tmp_path / "outputs" / "eval_grpo_v2.json").unlink()
        with pytest.raises(FileNotFoundError, match="eval_grpo_v2.json"):
            exec(
                compile(cell_5_src, "cell_5.py", "exec"),
                {"run_stream": lambda _cmd: None},
            )

        # Runtime check 3: Missing HF_TOKEN fails loudly
        monkeypatch.delenv("HF_TOKEN", raising=False)
        with pytest.raises(RuntimeError, match="HF_TOKEN"):
            exec(
                compile(cell_5_src, "cell_5.py", "exec"),
                {"run_stream": lambda _cmd: None},
            )

        # Runtime check 4: Clear skip messages when both flags are False
        capsys.readouterr()
        cell_5_skipped = (
            cell_5_src.replace("RUN_V2_TRAINING = True", "RUN_V2_TRAINING = False", 1)
            .replace("RUN_V2_POST_EVAL = True", "RUN_V2_POST_EVAL = False", 1)
        )
        exec(compile(cell_5_skipped, "cell_5_skipped.py", "exec"), {})
        skip_v2_out = capsys.readouterr().out
        assert "RUN_V2_TRAINING=False" in skip_v2_out
        assert "RUN_V2_POST_EVAL=False" in skip_v2_out

    def test_cell_6_reads_v1_eval_readonly_and_handles_missing_files_gracefully(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        _, _, code_sources = _load_v2_notebook()
        cell_6_src = code_sources[5]

        # Must be strictly read-only (hf_hub_download only; no upload_file / create_repo)
        assert "hf_hub_download" in cell_6_src
        assert '"eval/eval_grpo.json"' in cell_6_src
        assert "upload_file" not in cell_6_src
        assert "create_repo" not in cell_6_src
        for expected_json in (
            "eval_base_full_512.json",
            "eval_base_full_1024.json",
            "eval_grpo_v1_1024.json",
            "eval_grpo_v2.json",
        ):
            assert expected_json in cell_6_src

        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("HF_MODEL_REPO", DEFAULT_V1_REPO)
        outputs_dir = tmp_path / "outputs"
        outputs_dir.mkdir()

        # Case 1: All 4 local files + cached Hub v1 file exist (with v1 omitting optional Phase 4 fields)
        (outputs_dir / "eval_base_full_512.json").write_text(
            json.dumps(_sample_eval_report(ex=0.78, truncated_count=90, total_failures=227)),
            encoding="utf-8",
        )
        (outputs_dir / "eval_base_full_1024.json").write_text(
            json.dumps(_sample_eval_report(ex=0.81, truncated_count=15, total_failures=196)),
            encoding="utf-8",
        )
        (outputs_dir / "eval_grpo_v1_1024.json").write_text(
            json.dumps(_sample_eval_report(ex=0.83, truncated_count=10, total_failures=176)),
            encoding="utf-8",
        )
        (outputs_dir / "eval_grpo_v2.json").write_text(
            json.dumps(_sample_eval_report(ex=0.855, truncated_count=4, total_failures=150)),
            encoding="utf-8",
        )

        cached_v1_eval = tmp_path / "hub_cached_eval_grpo.json"
        cached_v1_eval.write_text(
            json.dumps(
                _sample_eval_report(
                    num_samples=100,
                    ex=0.80,
                    truncated_count=None,
                    total_failures=None,
                )
            ),
            encoding="utf-8",
        )

        with patch(
            "huggingface_hub.hf_hub_download",
            return_value=str(cached_v1_eval),
        ) as mock_dl:
            exec(compile(cell_6_src, "cell_6.py", "exec"), {})

        mock_dl.assert_called_once()
        assert mock_dl.call_args.kwargs["repo_id"] == DEFAULT_V1_REPO
        assert mock_dl.call_args.kwargs["filename"] == "eval/eval_grpo.json"

        table_out = capsys.readouterr().out
        for expected_snippet in (
            "Base @ 512",
            "Base @ 1024",
            "GRPO v1 @ 512 (Hub)",
            "GRPO v1 @ 1024",
            "GRPO v2 @ 1024",
            "78.00%",
            "81.00%",
            "80.00%",
            "83.00%",
            "85.50%",
        ):
            assert expected_snippet in table_out

        # Case 2: Missing Hub file (EntryNotFoundError) + missing local file handled gracefully without error
        (outputs_dir / "eval_grpo_v2.json").unlink()
        with patch(
            "huggingface_hub.hf_hub_download",
            side_effect=EntryNotFoundError("eval/eval_grpo.json not found"),
        ):
            exec(compile(cell_6_src, "cell_6.py", "exec"), {})

        missing_out = capsys.readouterr().out
        assert "Note: Could not download" in missing_out
        assert "MISSING" in missing_out

    def test_cell_7_auto_unassign_defaults_true_and_warns_when_disabled(
        self,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        _, _, code_sources = _load_v2_notebook()
        cell_7_src = code_sources[6]

        assert "AUTO_UNASSIGN_RUNTIME = True" in cell_7_src
        assert 'print("Disconnecting Colab runtime...")' in cell_7_src
        assert "runtime.unassign()" in cell_7_src

        events: list[str] = []

        def _fake_unassign() -> None:
            # Confirm "Disconnecting Colab runtime..." was already printed before unassign() runs
            captured_so_far = capsys.readouterr().out
            events.append(captured_so_far.strip())
            events.append("unassigned")

        fake_runtime = SimpleNamespace(unassign=_fake_unassign)
        fake_colab = SimpleNamespace(runtime=fake_runtime)
        monkeypatch.setitem(sys.modules, "google", SimpleNamespace(colab=fake_colab))
        monkeypatch.setitem(sys.modules, "google.colab", fake_colab)

        # 1. Default AUTO_UNASSIGN_RUNTIME = True prints message before calling runtime.unassign()
        exec(compile(cell_7_src, "cell_7.py", "exec"), {})
        assert events == ["Disconnecting Colab runtime...", "unassigned"]

        # 2. When AUTO_UNASSIGN_RUNTIME = False, does not unassign and prints single-line warning
        events.clear()
        disabled_src = cell_7_src.replace(
            "AUTO_UNASSIGN_RUNTIME = True",
            "AUTO_UNASSIGN_RUNTIME = False",
            1,
        )
        exec(compile(disabled_src, "cell_7_disabled.py", "exec"), {})
        out_false = capsys.readouterr().out.strip().splitlines()
        assert events == []
        assert len(out_false) == 1
        assert "WARNING" in out_false[0]
        assert "AUTO_UNASSIGN_RUNTIME=False" in out_false[0]
