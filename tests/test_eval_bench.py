"""Phase 3 unit tests for Colab YAML configs, Hub checkpoint resume, `eval_bench.py`, and `run_colab.ipynb`."""

from __future__ import annotations

from collections.abc import Sequence
import ast
import copy
import json
from pathlib import Path
import sqlite3
import sys
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from src.eval_bench import (
    DEFAULT_MAX_MODEL_LEN,
    DEFAULT_MAX_NEW_TOKENS,
    DEFAULT_TEMPERATURE,
    DEFAULT_TOP_K,
    DEFAULT_TOP_P,
    build_transformers_generator,
    build_vllm_generator,
    evaluate_examples,
    load_eval_examples,
    main as eval_main,
    parse_args as parse_eval_args,
    run_benchmark,
)
from src.train_grpo import (
    build_grpo_config,
    build_lora_config,
    load_training_config,
    resolve_dataset_seed,
    resolve_effective_training_kwargs,
    resolve_resume_checkpoint,
    validate_batch_divisibility,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
PILOT_CONFIG_PATH = REPO_ROOT / "configs" / "colab_pilot.yaml"
FULL_CONFIG_PATH = REPO_ROOT / "configs" / "colab_a100.yaml"
NOTEBOOK_PATH = REPO_ROOT / "notebooks" / "run_colab.ipynb"


@pytest.fixture()
def spider_eval_env(tmp_path: Path) -> tuple[Path, Path]:
    """Create a temporary Spider-style `database/` directory and `dev.json` file."""
    db_dir = tmp_path / "spider_data" / "database"
    concert_dir = db_dir / "concert"
    concert_dir.mkdir(parents=True)
    db_file = concert_dir / "concert.sqlite"

    conn = sqlite3.connect(db_file)
    try:
        conn.executescript(
            """
            CREATE TABLE singers (
                singer_id INTEGER PRIMARY KEY,
                name TEXT NOT NULL,
                country TEXT NOT NULL,
                age INTEGER NOT NULL
            );

            INSERT INTO singers (singer_id, name, country, age) VALUES
                (1, 'Nina', 'USA', 31),
                (2, 'Liam', 'UK', 27),
                (3, 'Maya', 'USA', 24),
                (4, 'Ken', 'Japan', 35);
            """
        )
        conn.commit()
    finally:
        conn.close()

    dev_examples = [
        {
            "db_id": "concert",
            "question": "How many singers are from the USA?",
            "query": "SELECT COUNT(*) FROM singers WHERE country = 'USA';",
        },
        {
            "db_id": "concert",
            "question": "List singer names ordered by age descending.",
            "query": "SELECT name FROM singers ORDER BY age DESC;",
        },
        {
            "db_id": "concert",
            "question": "What is the minimum singer age?",
            "query": "SELECT MIN(age) FROM singers;",
        },
        {
            "db_id": "concert",
            "question": "List all distinct countries of singers.",
            "query": "SELECT DISTINCT country FROM singers;",
        },
    ]
    dev_json = tmp_path / "spider_data" / "dev.json"
    dev_json.write_text(json.dumps(dev_examples), encoding="utf-8")
    return dev_json, db_dir


class TestColabConfigsAndResume:
    """Validate `colab_pilot.yaml`, `colab_a100.yaml`, `wandb` fallback, and Hub checkpoint resume."""

    @pytest.mark.parametrize(
        (
            "config_path",
            "expected_steps",
            "expected_num_gen",
            "expected_save_steps",
            "expected_lr",
        ),
        [
            (PILOT_CONFIG_PATH, 50, 4, 25, 5.0e-6),
            (FULL_CONFIG_PATH, 400, 8, 50, 3.0e-6),
        ],
    )
    def test_colab_configs_load_and_pass_divisibility(
        self,
        config_path: Path,
        expected_steps: int,
        expected_num_gen: int,
        expected_save_steps: int,
        expected_lr: float,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        cfg = load_training_config(config_path)
        assert cfg["model_name"] == "Qwen/Qwen3-4B-Instruct-2507"
        assert cfg["data"]["max_prompt_tokens"] == 1024
        assert cfg["data"]["dataset_seed"] == 42
        assert resolve_dataset_seed(cfg) == 42

        lora_cfg = build_lora_config(cfg["lora"])
        assert lora_cfg.r == 16
        assert lora_cfg.lora_alpha == 32

        train_cfg = cfg["training"]
        assert train_cfg["bf16"] is True
        assert train_cfg["use_cpu"] is False
        assert train_cfg["gradient_checkpointing"] is True
        assert train_cfg["use_vllm"] is True
        assert train_cfg["vllm_mode"] == "colocate"
        assert train_cfg["vllm_gpu_memory_utilization"] == pytest.approx(0.3)
        assert train_cfg["vllm_max_model_length"] == 1536
        assert train_cfg["vllm_enable_sleep_mode"] is False
        assert train_cfg["max_steps"] == expected_steps
        assert train_cfg["num_generations"] == expected_num_gen
        assert train_cfg["max_completion_length"] == 512
        assert train_cfg["temperature"] == pytest.approx(1.0)
        assert train_cfg["top_p"] == pytest.approx(1.0)
        assert train_cfg["top_k"] == 0
        assert train_cfg["learning_rate"] == pytest.approx(expected_lr)
        assert train_cfg["beta"] == pytest.approx(0.02)
        assert train_cfg["logging_steps"] == 5
        assert train_cfg["save_steps"] == expected_save_steps
        assert train_cfg["push_to_hub"] is True
        assert train_cfg["hub_strategy"] == "checkpoint"
        assert train_cfg["hub_private_repo"] is True

        # Verify GRPOConfig receives the exact anti-collapse sampling & optimizer settings
        local_check_cfg = copy.deepcopy(cfg)
        local_check_cfg["training"]["use_vllm"] = False
        local_check_cfg["training"]["use_cpu"] = True
        local_check_cfg["training"]["bf16"] = False
        grpo_obj = build_grpo_config(local_check_cfg, env_vars={})
        assert grpo_obj.temperature == pytest.approx(1.0)
        assert grpo_obj.top_p == pytest.approx(1.0)
        assert grpo_obj.top_k == 0
        assert grpo_obj.learning_rate == pytest.approx(expected_lr)
        assert grpo_obj.beta == pytest.approx(0.02)
        assert grpo_obj.gradient_checkpointing is True

        eff_batch = validate_batch_divisibility(train_cfg)
        assert eff_batch % expected_num_gen == 0

        # Without WANDB_API_KEY, report_to="wandb" falls back cleanly to "none"
        monkeypatch.delenv("WANDB_API_KEY", raising=False)
        resolved_no_wandb = resolve_effective_training_kwargs(
            cfg,
            env_vars={"hf_model_repo": "env-user/env-repo", "hf_token": "hf_dummy"},
        )
        assert resolved_no_wandb["report_to"] == "none"

        # With WANDB_API_KEY present, report_to remains "wandb"
        resolved_with_wandb = resolve_effective_training_kwargs(
            cfg,
            env_vars={"wandb_api_key": "wandb_dummy_key"},
        )
        assert resolved_with_wandb["report_to"] == "wandb"

    def test_pilot_and_full_do_not_collide_and_yaml_hub_id_takes_precedence(
        self,
    ) -> None:
        pilot_cfg = load_training_config(PILOT_CONFIG_PATH)
        full_cfg = load_training_config(FULL_CONFIG_PATH)

        assert pilot_cfg["training"]["output_dir"] != full_cfg["training"]["output_dir"]
        assert (
            pilot_cfg["training"]["hub_model_id"]
            != full_cfg["training"]["hub_model_id"]
        )
        assert (
            pilot_cfg["training"]["hub_model_id"]
            == "Seb567YU/sql-r1-qwen3-4b-lora-pilot"
        )

        # Pilot resume_from_checkpoint must be null/disabled so pilot always starts fresh
        assert pilot_cfg["training"]["resume_from_checkpoint"] is None
        assert full_cfg["training"]["resume_from_checkpoint"] == "last-checkpoint"

        # Explicit YAML hub_model_id takes precedence over HF_MODEL_REPO env var
        env_vars = {
            "hf_model_repo": "other-org/full-run-repo",
            "hf_token": "hf_dummy",
        }
        resolved_pilot = resolve_effective_training_kwargs(pilot_cfg, env_vars=env_vars)
        assert (
            resolved_pilot["hub_model_id"] == "Seb567YU/sql-r1-qwen3-4b-lora-pilot"
        )

        # When YAML hub_model_id is null/missing, HF_MODEL_REPO is used as fallback
        null_hub_cfg = copy.deepcopy(full_cfg)
        null_hub_cfg["training"]["hub_model_id"] = None
        resolved_fallback = resolve_effective_training_kwargs(
            null_hub_cfg, env_vars=env_vars
        )
        assert resolved_fallback["hub_model_id"] == "other-org/full-run-repo"

    def test_resolve_resume_checkpoint_local_and_hub(self, tmp_path: Path) -> None:
        out_dir = tmp_path / "outputs" / "colab_a100"

        # 0. Null / disabled resume_spec -> None immediately without touching Hub
        with patch("src.train_grpo.HfApi") as mock_api_cls:
            assert (
                resolve_resume_checkpoint(
                    None,
                    output_dir=out_dir,
                    hub_model_id="user/repo",
                    hf_token="hf_tok",
                )
                is None
            )
            mock_api_cls.assert_not_called()

        # 1. No local checkpoint and no Hub checkpoint -> None (clean step-0 start)
        with patch("src.train_grpo.HfApi") as mock_api_cls:
            mock_api = MagicMock()
            mock_api.list_repo_files.return_value = ["README.md"]
            mock_api_cls.return_value = mock_api

            assert (
                resolve_resume_checkpoint(
                    "last-checkpoint",
                    output_dir=out_dir,
                    hub_model_id="user/repo",
                    hf_token="hf_tok",
                )
                is None
            )

        # 2. Hub `last-checkpoint/trainer_state.json` exists -> downloads & returns path
        def _fake_snapshot_download(
            repo_id: str,
            local_dir: str,
            **kwargs: Any,
        ) -> str:
            del repo_id, kwargs
            ckpt_dir = Path(local_dir) / "last-checkpoint"
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            (ckpt_dir / "trainer_state.json").write_text("{}", encoding="utf-8")
            return str(ckpt_dir)

        with (
            patch("src.train_grpo.HfApi") as mock_api_cls,
            patch("src.train_grpo.snapshot_download", side_effect=_fake_snapshot_download),
        ):
            mock_api = MagicMock()
            mock_api.list_repo_files.return_value = [
                "README.md",
                "last-checkpoint/trainer_state.json",
            ]
            mock_api_cls.return_value = mock_api

            resumed = resolve_resume_checkpoint(
                "last-checkpoint",
                output_dir=out_dir,
                hub_model_id="user/repo",
                hf_token="hf_tok",
            )
            assert resumed == str(out_dir / "last-checkpoint")

        # 3. Explicit local checkpoint folder resolves directly
        explicit_ckpt = tmp_path / "checkpoint-100"
        explicit_ckpt.mkdir()
        assert (
            resolve_resume_checkpoint(str(explicit_ckpt), output_dir=out_dir)
            == str(explicit_ckpt)
        )


class TestColabNotebookStructure:
    """Validate `notebooks/run_colab.ipynb` is well-formed JSON with all 7 workflow cells & Hub eval uploads."""

    def test_run_colab_notebook_is_valid_json_with_expected_cells_and_eval_uploads(
        self,
    ) -> None:
        raw_text = NOTEBOOK_PATH.read_text(encoding="utf-8")
        nb = json.loads(raw_text)

        assert nb["nbformat"] == 4
        cells = nb["cells"]
        markdown_cells = [c for c in cells if c.get("cell_type") == "markdown"]
        code_cells = [c for c in cells if c.get("cell_type") == "code"]
        assert len(markdown_cells) == 1
        assert len(code_cells) == 7

        cell_sources = ["".join(c.get("source", [])) for c in code_cells]
        for idx, src in enumerate(cell_sources, start=1):
            python_only = "\n".join(
                line for line in src.splitlines() if not line.lstrip().startswith("!")
            )
            ast.parse(python_only, filename=f"run_colab_cell_{idx}.py")

        joined_code = "\n".join(cell_sources)

        assert "nvidia-smi" in joined_code
        assert "nvcc --version" in joined_code
        assert "google.colab" in joined_code
        assert "hf auth login" in joined_code
        assert "huggingface-cli login" not in joined_code or "deprecated" in joined_code
        assert "https://github.com/skylinegtr2511-creator/sql-r1-grpo.git" in joined_code
        assert "1403EGqzIDoHMdQF4c9Bkyl7dZLZ5Wt6J" in joined_code
        assert "src.eval_bench" in joined_code
        assert "configs/colab_pilot.yaml" in joined_code
        assert "configs/colab_a100.yaml" in joined_code
        assert "runtime.unassign()" in joined_code
        assert "/content/" not in joined_code

        # Cell 2 (index 1) prints installed versions of core ML/RL dependencies before Cell 3
        cell_2_src = cell_sources[1]
        for pkg_token in (
            "torch.__version__",
            "torch.cuda.is_available()",
            "torch.version.cuda",
            "transformers.__version__",
            "trl.__version__",
            "datasets.__version__",
            "huggingface_hub.__version__",
            "vllm.__version__",
        ):
            assert pkg_token in cell_2_src

        # Cell 4 (index 3) runs eval_bench via subprocess.run(..., check=True) with --max-model-len 4096,
        # creates repo, and uploads eval/eval_base.json under repo_type="model"
        cell_4_src = cell_sources[3]
        assert "subprocess.run(" in cell_4_src
        assert "check=True" in cell_4_src
        assert "!python" not in cell_4_src
        assert '"--max-model-len"' in cell_4_src
        assert '"4096"' in cell_4_src
        assert "create_repo(" in cell_4_src
        assert "exist_ok=True" in cell_4_src
        assert "HfApi" in cell_4_src
        assert "upload_file(" in cell_4_src
        assert 'path_in_repo="eval/eval_base.json"' in cell_4_src
        assert 'repo_type="model"' in cell_4_src
        assert "FileNotFoundError" in cell_4_src

        # Cell 6 (index 5) uses RUN_FULL_TRAINING / RUN_POST_EVAL flags, subprocess.run(..., check=True),
        # passes --max-model-len 4096, prints explicit skip/errors, and uploads eval/eval_grpo.json
        cell_6_src = cell_sources[5]
        assert "RUN_FULL_TRAINING = True" in cell_6_src
        assert "RUN_POST_EVAL = True" in cell_6_src
        assert "# !python" not in cell_6_src
        assert cell_6_src.count("subprocess.run(") == 2
        assert cell_6_src.count("check=True") == 2
        assert '"--max-model-len"' in cell_6_src
        assert '"4096"' in cell_6_src
        assert "create_repo(" in cell_6_src
        assert "exist_ok=True" in cell_6_src
        assert "HfApi" in cell_6_src
        assert "upload_file(" in cell_6_src
        assert 'path_in_repo="eval/eval_grpo.json"' in cell_6_src
        assert 'repo_type="model"' in cell_6_src

        # Cell 7 (index 6) defaults AUTO_UNASSIGN_RUNTIME = True and has an explicit else warning (no silent no-op)
        cell_7_src = cell_sources[6]
        assert "AUTO_UNASSIGN_RUNTIME = True" in cell_7_src
        assert 'print("Disconnecting Colab runtime...")' in cell_7_src
        assert "runtime.unassign()" in cell_7_src
        assert "else:" in cell_7_src
        assert (
            "WARNING: Runtime NOT disconnected (AUTO_UNASSIGN_RUNTIME=False) — "
            "disconnect manually to stop burning A100 units."
        ) in cell_7_src


class TestEvalBench:
    """Unit tests for `src/eval_bench.py` CLI defaults, metric aggregation, and JSON output."""

    def test_qwen3_cli_defaults_and_greedy_flag(self, tmp_path: Path) -> None:
        args = parse_eval_args(
            [
                "--model",
                "Qwen/Qwen3-4B-Instruct-2507",
                "--data",
                "spider_data/dev.json",
                "--db-dir",
                str(tmp_path),
                "--output",
                str(tmp_path / "out.json"),
            ]
        )
        assert args.temperature == pytest.approx(DEFAULT_TEMPERATURE)
        assert args.top_p == pytest.approx(DEFAULT_TOP_P)
        assert args.top_k == DEFAULT_TOP_K
        assert args.max_new_tokens == DEFAULT_MAX_NEW_TOKENS == 512
        assert args.max_model_len == DEFAULT_MAX_MODEL_LEN == 4096
        assert args.backend == "transformers"
        assert args.greedy is False

        custom_args = parse_eval_args(
            [
                "--model",
                "Qwen/Qwen3-4B-Instruct-2507",
                "--data",
                "spider_data/dev.json",
                "--db-dir",
                str(tmp_path),
                "--backend",
                "vllm",
                "--max-new-tokens",
                "1024",
                "--max-model-len",
                "2048",
                "--output",
                str(tmp_path / "out.json"),
            ]
        )
        assert custom_args.backend == "vllm"
        assert custom_args.max_new_tokens == 1024
        assert custom_args.max_model_len == 2048

    def test_vllm_backend_forwards_max_model_len(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        fake_llm_cls = MagicMock()
        fake_sampling_cls = MagicMock()
        fake_lora_req_cls = MagicMock()

        fake_vllm_mod = MagicMock(LLM=fake_llm_cls, SamplingParams=fake_sampling_cls)
        fake_vllm_lora_mod = MagicMock()
        fake_vllm_lora_req_mod = MagicMock(LoRARequest=fake_lora_req_cls)

        monkeypatch.setitem(sys.modules, "vllm", fake_vllm_mod)
        monkeypatch.setitem(sys.modules, "vllm.lora", fake_vllm_lora_mod)
        monkeypatch.setitem(sys.modules, "vllm.lora.request", fake_vllm_lora_req_mod)

        with (
            patch("src.eval_bench.importlib.util.find_spec", return_value=MagicMock()),
            patch("transformers.AutoTokenizer.from_pretrained", return_value=MagicMock()),
        ):
            build_vllm_generator(
                model_name_or_path="Qwen/Qwen3-4B-Instruct-2507",
                temperature=0.0,
                max_model_len=4096,
            )

        fake_llm_cls.assert_called_once()
        assert fake_llm_cls.call_args.kwargs["max_model_len"] == 4096

    def test_eval_bench_aggregation_and_json_export(
        self,
        tmp_path: Path,
        spider_eval_env: tuple[Path, Path],
    ) -> None:
        dev_json, db_dir = spider_eval_env
        out_json = tmp_path / "outputs" / "eval_mock.json"

        def _mock_generator(
            prompts: Sequence[list[dict[str, str]] | str],
        ) -> tuple[list[str], list[int]]:
            assert len(prompts) == 4
            completions = [
                "<reasoning>\nFilter USA singers and count.\n</reasoning>\n<sql>\nSELECT COUNT(*) FROM singers WHERE country = 'USA';\n</sql>",
                "<reasoning>\nOrder singers by age ascending.\n</reasoning>\n<sql>\nSELECT name FROM singers ORDER BY age ASC;\n</sql>",
                "<sql>SELECT MIN(age) FROM singers;</sql>",
                "<reasoning>\nAttempt destructive table drop.\n</reasoning>\n<sql>\nDROP TABLE singers;\n</sql>",
            ]
            token_counts = [12, 16, 8, 10]
            return completions, token_counts

        report = run_benchmark(
            model="Qwen/Qwen3-4B-Instruct-2507",
            adapter=None,
            data=dev_json,
            db_dir=db_dir,
            max_samples=4,
            backend="transformers",
            output=out_json,
            greedy=True,
            generate_fn=_mock_generator,
        )

        assert out_json.is_file()
        saved = json.loads(out_json.read_text(encoding="utf-8"))
        assert saved == report
        assert "vllm" not in sys.modules

        assert saved["num_samples"] == 4
        assert saved["execution_accuracy"] == pytest.approx(0.5)
        assert saved["syntax_safety_rate"] == pytest.approx(0.75)
        assert saved["format_compliance_rate"] == pytest.approx(0.75)
        assert saved["total_failures"] == 2
        assert saved["failure_category_counts"] == {
            "missing_or_malformed_sql_tag": 0,
            "unsafe_or_syntax_timeout_error": 1,
            "result_mismatch_with_format_violation": 0,
            "result_set_mismatch": 1,
        }
        assert saved["truncated_count"] == 0
        assert saved["truncation_rate"] == 0.0
        assert saved["avg_completion_tokens"] == pytest.approx(11.5)
        assert saved["median_completion_tokens"] == pytest.approx(11.0)
        assert saved["total_seconds"] > 0.0
        assert saved["throughput_tokens_per_sec"] > 0.0

        traces = saved["failure_traces"]
        assert len(traces) == 2
        assert traces[0]["index"] == 1
        assert traces[0]["failure_category"] == "result_set_mismatch"
        assert traces[1]["index"] == 3
        assert traces[1]["failure_category"] == "unsafe_or_syntax_timeout_error"

    def test_failure_traces_capped_at_20_while_failure_counts_cover_full_dataset(
        self,
        spider_eval_env: tuple[Path, Path],
    ) -> None:
        dev_json, db_dir = spider_eval_env
        base_examples = load_eval_examples(dev_json, db_dir=db_dir)
        # 30 examples total: 3 correct + 27 failures across all 4 categories (exceeding 20-trace cap)
        repeated_examples = [base_examples[0] for _ in range(30)]

        correct_comp = (
            "<reasoning>Count USA singers.</reasoning>"
            "<sql>SELECT COUNT(*) FROM singers WHERE country = 'USA';</sql>"
        )
        malformed_comp = "<reasoning>Truncated before closing sql tag... <sql>SELECT 1"
        unsafe_comp = "<reasoning>Bad table</reasoning><sql>SELECT * FROM missing_tbl;</sql>"
        format_viol_mismatch = "Extra prefix <reasoning>x</reasoning><sql>SELECT 999;</sql>"
        strict_mismatch = "<reasoning>Wrong count</reasoning><sql>SELECT 999;</sql>"

        planned_completions = (
            [correct_comp] * 3
            + [strict_mismatch] * 10
            + [malformed_comp] * 8
            + [unsafe_comp] * 5
            + [format_viol_mismatch] * 4
        )
        assert len(planned_completions) == 30

        def _mixed_gen(
            prompts: Sequence[list[dict[str, str]] | str],
        ) -> tuple[list[str], list[int]]:
            assert len(prompts) == 30
            # Make the 8 malformed completions hit max_new_tokens=256
            tok_counts = [
                256 if comp == malformed_comp else 48 for comp in planned_completions
            ]
            return planned_completions, tok_counts

        metrics = evaluate_examples(
            repeated_examples,
            generate_fn=_mixed_gen,
            max_new_tokens=256,
        )
        assert metrics["num_samples"] == 30
        assert metrics["execution_accuracy"] == pytest.approx(3 / 30)
        assert len(metrics["failure_traces"]) == 20
        assert metrics["total_failures"] == 27
        assert sum(metrics["failure_category_counts"].values()) == 27
        assert metrics["failure_category_counts"] == {
            "missing_or_malformed_sql_tag": 8,
            "unsafe_or_syntax_timeout_error": 5,
            "result_mismatch_with_format_violation": 4,
            "result_set_mismatch": 10,
        }
        assert metrics["truncated_count"] == 8
        assert metrics["truncation_rate"] == pytest.approx(8 / 30, abs=1e-6)

    def test_truncation_uses_finish_reason_length_when_available(
        self,
        spider_eval_env: tuple[Path, Path],
    ) -> None:
        dev_json, db_dir = spider_eval_env
        examples = load_eval_examples(dev_json, db_dir=db_dir)
        assert len(examples) == 4

        def _gen_with_finish_reasons(
            prompts: Sequence[list[dict[str, str]] | str],
        ) -> tuple[list[str], list[int], list[str | None]]:
            assert len(prompts) == 4
            comps = [
                "<reasoning>ok</reasoning><sql>SELECT COUNT(*) FROM singers WHERE country = 'USA';</sql>",
                "<reasoning>cut off",
                "<reasoning>stopped exactly on cap</reasoning><sql>SELECT MIN(age) FROM singers;</sql>",
                "<reasoning>fallback token count cap",
            ]
            # Index 1: finish_reason="length" (even if token count < 512) -> truncated
            # Index 2: finish_reason="stop" (even if token count == 512) -> NOT truncated
            # Index 3: finish_reason=None and token count >= 512 -> truncated via fallback
            counts = [40, 510, 512, 512]
            reasons: list[str | None] = ["stop", "length", "stop", None]
            return comps, counts, reasons

        metrics = evaluate_examples(
            examples,
            generate_fn=_gen_with_finish_reasons,
            max_new_tokens=512,
        )
        assert metrics["truncated_count"] == 2
        assert metrics["truncation_rate"] == pytest.approx(0.5)

    def test_max_new_tokens_cli_flag_wired_to_vllm_and_transformers_backends(
        self,
        tmp_path: Path,
        spider_eval_env: tuple[Path, Path],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        dev_json, db_dir = spider_eval_env

        # 1. Verify CLI -> run_benchmark -> build_vllm_generator -> SamplingParams(max_tokens=1024)
        fake_llm_instance = MagicMock()
        fake_out_entry = MagicMock()
        fake_out_entry.text = (
            "<reasoning>Count USA</reasoning>"
            "<sql>SELECT COUNT(*) FROM singers WHERE country = 'USA';</sql>"
        )
        fake_out_entry.token_ids = list(range(1024))
        fake_out_entry.finish_reason = "length"
        fake_req_out = MagicMock(outputs=[fake_out_entry])
        fake_llm_instance.generate.return_value = [fake_req_out]

        fake_llm_cls = MagicMock(return_value=fake_llm_instance)
        fake_sampling_cls = MagicMock()
        fake_vllm_mod = MagicMock(LLM=fake_llm_cls, SamplingParams=fake_sampling_cls)
        monkeypatch.setitem(sys.modules, "vllm", fake_vllm_mod)
        monkeypatch.setitem(sys.modules, "vllm.lora", MagicMock())
        monkeypatch.setitem(sys.modules, "vllm.lora.request", MagicMock())

        fake_tok = MagicMock()
        fake_tok.apply_chat_template.return_value = "rendered prompt"

        vllm_out_path = tmp_path / "eval_vllm_1024.json"
        with (
            patch("src.eval_bench.importlib.util.find_spec", return_value=MagicMock()),
            patch("transformers.AutoTokenizer.from_pretrained", return_value=fake_tok),
        ):
            eval_main(
                [
                    "--model",
                    "Qwen/Qwen3-4B-Instruct-2507",
                    "--data",
                    str(dev_json),
                    "--db-dir",
                    str(db_dir),
                    "--max-samples",
                    "1",
                    "--backend",
                    "vllm",
                    "--greedy",
                    "--max-new-tokens",
                    "1024",
                    "--output",
                    str(vllm_out_path),
                ]
            )

        fake_sampling_cls.assert_called_once_with(temperature=0.0, max_tokens=1024)
        vllm_report = json.loads(vllm_out_path.read_text(encoding="utf-8"))
        assert vllm_report["generation_config"]["max_new_tokens"] == 1024
        assert vllm_report["truncated_count"] == 1
        assert vllm_report["truncation_rate"] == pytest.approx(1.0)

        # 2. Verify CLI -> run_benchmark -> build_transformers_generator -> model.generate(..., max_new_tokens=768)
        import torch

        fake_tf_tok = MagicMock()
        fake_tf_tok.pad_token = "<pad>"
        fake_tf_tok.pad_token_id = 0
        fake_tf_tok.eos_token = "<eos>"
        fake_tf_tok.apply_chat_template.return_value = "rendered prompt"

        class _FakeBatchEncoding(dict):  # type: ignore[type-arg]
            def to(self, _device: Any) -> "_FakeBatchEncoding":
                return self

        fake_tf_tok.side_effect = lambda texts, **kwargs: _FakeBatchEncoding(
            input_ids=torch.tensor([[11, 12]] * len(texts), dtype=torch.long)
        )
        fake_tf_tok.decode.return_value = (
            "<reasoning>Count USA</reasoning>"
            "<sql>SELECT COUNT(*) FROM singers WHERE country = 'USA';</sql>"
        )

        fake_tf_model = MagicMock()
        fake_tf_model.device = torch.device("cpu")
        fake_tf_model.eval.return_value = fake_tf_model
        # Input width 2 + 768 non-pad generated tokens -> hits max_new_tokens=768
        fake_tf_model.generate.return_value = torch.tensor(
            [[11, 12] + [42] * 768], dtype=torch.long
        )

        tf_out_path = tmp_path / "eval_tf_768.json"
        with (
            patch(
                "transformers.AutoTokenizer.from_pretrained",
                return_value=fake_tf_tok,
            ),
            patch(
                "transformers.AutoModelForCausalLM.from_pretrained",
                return_value=fake_tf_model,
            ),
        ):
            eval_main(
                [
                    "--model",
                    "Qwen/Qwen3-4B-Instruct-2507",
                    "--data",
                    str(dev_json),
                    "--db-dir",
                    str(db_dir),
                    "--max-samples",
                    "1",
                    "--backend",
                    "transformers",
                    "--greedy",
                    "--max-new-tokens",
                    "768",
                    "--output",
                    str(tf_out_path),
                ]
            )

        assert fake_tf_model.generate.call_args.kwargs["max_new_tokens"] == 768
        tf_report = json.loads(tf_out_path.read_text(encoding="utf-8"))
        assert tf_report["generation_config"]["max_new_tokens"] == 768
        assert tf_report["truncated_count"] == 1
        assert tf_report["truncation_rate"] == pytest.approx(1.0)
        assert callable(build_transformers_generator)
