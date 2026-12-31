"""Spider 1.0 Execution Accuracy (EX) benchmark evaluator (`transformers` & `vllm` backends)."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping, Sequence
import importlib.util
import json
import logging
from pathlib import Path
import statistics
import time
from typing import Any

from datasets import Dataset, DatasetDict, load_from_disk

from src.data import (
    format_spider_example,
    load_hf_env,
    load_schemas_from_tables_json,
    pull_dataset_from_hub,
)
from src.rewards import (
    DEFAULT_SQL_TIMEOUT_SECONDS,
    compute_execution_accuracy_reward,
    compute_safety_syntax_reward,
    extract_sql,
    parse_strict_completion,
    resolve_db_path,
)

logger = logging.getLogger(__name__)

# Qwen/Qwen3-4B-Instruct-2507 recommended sampling defaults (use --greedy / --temperature 0.0 for deterministic EX)
DEFAULT_TEMPERATURE: float = 0.7
DEFAULT_TOP_P: float = 0.8
DEFAULT_TOP_K: int = 20
DEFAULT_MAX_NEW_TOKENS: int = 512
DEFAULT_MAX_MODEL_LEN: int = 4096
DEFAULT_BATCH_SIZE: int = 8
MAX_FAILURE_TRACES: int = 20

FAILURE_CATEGORIES: tuple[str, ...] = (
    "missing_or_malformed_sql_tag",
    "unsafe_or_syntax_timeout_error",
    "result_mismatch_with_format_violation",
    "result_set_mismatch",
)

GenerateFn = Callable[
    [Sequence[list[dict[str, str]] | str]],
    Sequence[str]
    | tuple[Sequence[str], Sequence[int]]
    | tuple[Sequence[str], Sequence[int], Sequence[str | None]],
]


def load_eval_examples(
    data_source: Path | str,
    db_dir: Path | str,
    max_samples: int | None = None,
    tables_json: Path | str | None = None,
    split: str = "validation",
    hf_token: str | None = None,
) -> list[dict[str, Any]]:
    """Load and format Spider dev examples from a `.json` file, local dataset directory, or HF Hub repo."""
    resolved_db_dir = Path(db_dir)
    if not resolved_db_dir.is_dir():
        raise FileNotFoundError(f"Spider database directory not found: {resolved_db_dir}")

    schemas_by_db: dict[str, str] | None = None
    if tables_json is not None and Path(tables_json).is_file():
        schemas_by_db = load_schemas_from_tables_json(Path(tables_json))
    else:
        sibling_tables = resolved_db_dir.parent / "tables.json"
        if sibling_tables.is_file():
            schemas_by_db = load_schemas_from_tables_json(sibling_tables)

    source_path = Path(data_source)
    raw_records: list[Mapping[str, Any]]

    if source_path.is_file() and source_path.suffix.lower() == ".json":
        loaded_json = json.loads(source_path.read_text(encoding="utf-8"))
        if not isinstance(loaded_json, list):
            raise ValueError(f"Expected JSON list of Spider examples in {source_path}.")
        raw_records = list(loaded_json)
    elif source_path.is_dir():
        loaded_ds = load_from_disk(str(source_path))
        if isinstance(loaded_ds, DatasetDict):
            chosen_split = (
                split
                if split in loaded_ds
                else next((s for s in ("validation", "dev", "test", "train") if s in loaded_ds), next(iter(loaded_ds.keys())))
            )
            ds_obj: Dataset = loaded_ds[chosen_split]
        else:
            ds_obj = loaded_ds
        raw_records = [dict(row) for row in ds_obj]
    else:
        pulled = pull_dataset_from_hub(
            repo_id=str(data_source),
            split=None,
            token=hf_token,
        )
        if isinstance(pulled, DatasetDict):
            chosen_split = (
                split
                if split in pulled
                else next((s for s in ("validation", "dev", "test", "train") if s in pulled), next(iter(pulled.keys())))
            )
            ds_obj = pulled[chosen_split]
        else:
            ds_obj = pulled
        raw_records = [dict(row) for row in ds_obj]

    if max_samples is not None:
        if max_samples <= 0:
            raise ValueError(f"`max_samples` must be positive, got {max_samples}.")
        raw_records = raw_records[:max_samples]

    formatted: list[dict[str, Any]] = []
    for item in raw_records:
        if "prompt" in item and "gold_sql" in item and "db_id" in item:
            row = dict(item)
        else:
            row = format_spider_example(
                item,
                schemas_by_db=schemas_by_db,
                db_dir=resolved_db_dir,
                as_messages=True,
            )
        db_file = resolve_db_path(
            db_path=row.get("db_path"),
            db_id=str(row["db_id"]),
            db_dir=resolved_db_dir,
        ).resolve()
        row["db_path"] = str(db_file)
        formatted.append(row)

    return formatted


def _classify_failure(
    completion: str,
    format_compliant: bool,
    syntax_safe: bool,
) -> str:
    """Categorize a non-accurate completion for structured error analysis."""
    extracted = extract_sql(completion)
    if extracted is None:
        return "missing_or_malformed_sql_tag"
    if not syntax_safe:
        return "unsafe_or_syntax_timeout_error"
    if not format_compliant:
        return "result_mismatch_with_format_violation"
    return "result_set_mismatch"


def evaluate_examples(
    examples: Sequence[Mapping[str, Any]],
    generate_fn: GenerateFn,
    sql_timeout: float = DEFAULT_SQL_TIMEOUT_SECONDS,
    max_failure_traces: int = MAX_FAILURE_TRACES,
    token_counter: Callable[[str], int] | None = None,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
) -> dict[str, Any]:
    """Run generation + Phase 1 SQLite scoring across formatted Spider examples and aggregate metrics."""
    if not examples:
        raise ValueError("Cannot evaluate an empty list of examples.")
    if max_new_tokens <= 0:
        raise ValueError(f"`max_new_tokens` must be positive, got {max_new_tokens}.")

    prompts = [ex["prompt"] for ex in examples]

    start_time = time.perf_counter()
    gen_result = generate_fn(prompts)

    finish_reasons: list[str | None]
    if (
        isinstance(gen_result, tuple)
        and len(gen_result) == 3
        and not isinstance(gen_result[0], str)
    ):
        completions = [str(c) for c in gen_result[0]]
        completion_token_counts = [int(n) for n in gen_result[1]]
        finish_reasons = [
            str(r) if isinstance(r, str) else None for r in gen_result[2]
        ]
    elif (
        isinstance(gen_result, tuple)
        and len(gen_result) == 2
        and not isinstance(gen_result[0], str)
    ):
        completions = [str(c) for c in gen_result[0]]
        completion_token_counts = [int(n) for n in gen_result[1]]
        finish_reasons = [None] * len(completions)
    else:
        completions = [str(c) for c in gen_result]  # type: ignore[arg-type]
        if token_counter is not None:
            completion_token_counts = [int(token_counter(c)) for c in completions]
        else:
            completion_token_counts = [len(c.split()) for c in completions]
        finish_reasons = [None] * len(completions)

    if (
        len(completions) != len(examples)
        or len(completion_token_counts) != len(examples)
        or len(finish_reasons) != len(examples)
    ):
        raise ValueError(
            f"Expected {len(examples)} completions/token counts/finish reasons, got "
            f"{len(completions)} completions, {len(completion_token_counts)} token counts, "
            f"and {len(finish_reasons)} finish reasons."
        )

    num_samples = len(examples)
    ex_hits = 0
    safe_hits = 0
    format_hits = 0
    total_failures = 0
    truncated_count = 0
    failure_category_counts: dict[str, int] = {cat: 0 for cat in FAILURE_CATEGORIES}
    failure_traces: list[dict[str, Any]] = []

    for idx, (example, completion, tok_len, finish_reason) in enumerate(
        zip(examples, completions, completion_token_counts, finish_reasons)
    ):
        db_path = Path(str(example["db_path"]))
        gold_sql = str(example["gold_sql"])

        is_truncated = (
            finish_reason == "length"
            if finish_reason is not None
            else tok_len >= max_new_tokens
        )
        truncated_count += int(is_truncated)

        format_ok = parse_strict_completion(completion) is not None
        safety_ok = (
            compute_safety_syntax_reward(
                completion, db_path=db_path, timeout=sql_timeout
            )
            > 0.0
        )
        accuracy_ok = (
            compute_execution_accuracy_reward(
                completion,
                gold_sql=gold_sql,
                db_path=db_path,
                timeout=sql_timeout,
            )
            > 0.0
        )

        format_hits += int(format_ok)
        safe_hits += int(safety_ok)
        ex_hits += int(accuracy_ok)

        if not accuracy_ok:
            total_failures += 1
            failure_category = _classify_failure(
                completion,
                format_compliant=format_ok,
                syntax_safe=safety_ok,
            )
            failure_category_counts[failure_category] = (
                failure_category_counts.get(failure_category, 0) + 1
            )
            if len(failure_traces) < max_failure_traces:
                failure_traces.append(
                    {
                        "index": idx,
                        "db_id": str(example.get("db_id", "")),
                        "question": str(example.get("question", "")),
                        "gold_sql": gold_sql,
                        "predicted_sql": extract_sql(completion),
                        "completion_tokens": tok_len,
                        "format_compliant": format_ok,
                        "syntax_safe": safety_ok,
                        "failure_category": failure_category,
                        "raw_completion": completion,
                    }
                )

    total_seconds = max(time.perf_counter() - start_time, 1e-6)
    total_tokens = sum(completion_token_counts)
    avg_tokens = float(total_tokens / num_samples)
    median_tokens = float(statistics.median(completion_token_counts))
    throughput = float(total_tokens / total_seconds)

    return {
        "num_samples": num_samples,
        "execution_accuracy": round(ex_hits / num_samples, 6),
        "syntax_safety_rate": round(safe_hits / num_samples, 6),
        "format_compliance_rate": round(format_hits / num_samples, 6),
        "total_failures": total_failures,
        "failure_category_counts": failure_category_counts,
        "truncated_count": truncated_count,
        "truncation_rate": round(truncated_count / num_samples, 6),
        "avg_completion_tokens": round(avg_tokens, 2),
        "median_completion_tokens": round(median_tokens, 2),
        "total_completion_tokens": total_tokens,
        "total_seconds": round(total_seconds, 6),
        "throughput_tokens_per_sec": round(throughput, 2),
        "failure_traces": failure_traces,
    }


def _render_prompts_for_tokenizer(
    prompts: Sequence[list[dict[str, str]] | str],
    tokenizer: Any,
) -> list[str]:
    """Render conversational message lists into generation-ready strings via `apply_chat_template`."""
    rendered: list[str] = []
    for prompt in prompts:
        if isinstance(prompt, str):
            rendered.append(prompt)
        else:
            rendered.append(
                tokenizer.apply_chat_template(
                    list(prompt),
                    tokenize=False,
                    add_generation_prompt=True,
                )
            )
    return rendered


def build_transformers_generator(
    model_name_or_path: str,
    adapter_path: str | None = None,
    temperature: float = DEFAULT_TEMPERATURE,
    top_p: float = DEFAULT_TOP_P,
    top_k: int = DEFAULT_TOP_K,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    hf_token: str | None = None,
) -> GenerateFn:
    """Create a batched Hugging Face `transformers` (+ optional `peft` LoRA) generator."""
    from peft import PeftModel
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, token=hf_token)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    use_cuda = torch.cuda.is_available()
    dtype = (
        torch.bfloat16
        if (use_cuda and torch.cuda.is_bf16_supported())
        else (torch.float16 if use_cuda else torch.float32)
    )
    device_map: str | None = "auto" if use_cuda else None

    model = AutoModelForCausalLM.from_pretrained(
        model_name_or_path,
        dtype=dtype,
        device_map=device_map,
        token=hf_token,
    )
    if adapter_path:
        model = PeftModel.from_pretrained(model, adapter_path, token=hf_token)
    model.eval()

    do_sample = temperature > 0.0

    def _generate(
        prompts: Sequence[list[dict[str, str]] | str],
    ) -> tuple[list[str], list[int]]:
        texts = _render_prompts_for_tokenizer(prompts, tokenizer)
        completions: list[str] = []
        token_counts: list[int] = []

        for start_idx in range(0, len(texts), batch_size):
            batch_texts = texts[start_idx : start_idx + batch_size]
            inputs = tokenizer(
                batch_texts,
                return_tensors="pt",
                padding=True,
            ).to(model.device)
            input_width = inputs["input_ids"].shape[1]

            gen_kwargs: dict[str, Any] = {
                "max_new_tokens": max_new_tokens,
                "do_sample": do_sample,
                "pad_token_id": tokenizer.pad_token_id,
            }
            if do_sample:
                gen_kwargs["temperature"] = temperature
                gen_kwargs["top_p"] = top_p
                gen_kwargs["top_k"] = top_k

            with torch.inference_mode():
                output_ids = model.generate(**inputs, **gen_kwargs)

            for seq in output_ids:
                new_tokens = seq[input_width:]
                non_pad = [
                    tok_id
                    for tok_id in new_tokens.tolist()
                    if tok_id != tokenizer.pad_token_id
                ]
                token_counts.append(len(non_pad))
                completions.append(
                    tokenizer.decode(new_tokens, skip_special_tokens=True)
                )

        return completions, token_counts

    return _generate


def build_vllm_generator(
    model_name_or_path: str,
    adapter_path: str | None = None,
    temperature: float = DEFAULT_TEMPERATURE,
    top_p: float = DEFAULT_TOP_P,
    top_k: int = DEFAULT_TOP_K,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    max_model_len: int = DEFAULT_MAX_MODEL_LEN,
    gpu_memory_utilization: float = 0.85,
    hf_token: str | None = None,
) -> GenerateFn:
    """Create a high-throughput `vllm` (+ optional LoRA adapter) generator, guarded cleanly."""
    if importlib.util.find_spec("vllm") is None:
        raise RuntimeError(
            "`--backend vllm` was selected, but `vllm` is not installed. "
            "Use `--backend transformers` locally or install `vllm` on Colab A100."
        )

    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, token=hf_token)

    resolved_adapter_dir: str | None = None
    if adapter_path:
        local_candidate = Path(adapter_path)
        if local_candidate.is_dir():
            resolved_adapter_dir = str(local_candidate.resolve())
        else:
            resolved_adapter_dir = snapshot_download(
                repo_id=adapter_path,
                token=hf_token,
            )

    llm = LLM(
        model=model_name_or_path,
        dtype="bfloat16",
        gpu_memory_utilization=gpu_memory_utilization,
        max_model_len=max_model_len,
        enable_lora=bool(resolved_adapter_dir),
        max_lora_rank=64,
    )

    if temperature <= 0.0:
        sampling_params = SamplingParams(
            temperature=0.0,
            max_tokens=max_new_tokens,
        )
    else:
        sampling_params = SamplingParams(
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            max_tokens=max_new_tokens,
        )

    lora_request = (
        LoRARequest("sql_r1_lora", 1, resolved_adapter_dir)
        if resolved_adapter_dir
        else None
    )

    def _generate(
        prompts: Sequence[list[dict[str, str]] | str],
    ) -> tuple[list[str], list[int], list[str | None]]:
        texts = _render_prompts_for_tokenizer(prompts, tokenizer)
        outputs = llm.generate(
            texts,
            sampling_params=sampling_params,
            lora_request=lora_request,
        )
        completions = [out.outputs[0].text for out in outputs]
        token_counts = [len(out.outputs[0].token_ids) for out in outputs]
        finish_reasons: list[str | None] = [
            raw_reason if isinstance(raw_reason, str) else None
            for raw_reason in (
                getattr(out.outputs[0], "finish_reason", None) for out in outputs
            )
        ]
        return completions, token_counts, finish_reasons

    return _generate


def run_benchmark(
    model: str,
    data: Path | str,
    db_dir: Path | str,
    output: Path | str,
    adapter: str | None = None,
    max_samples: int | None = None,
    backend: str = "transformers",
    temperature: float = DEFAULT_TEMPERATURE,
    top_p: float = DEFAULT_TOP_P,
    top_k: int = DEFAULT_TOP_K,
    greedy: bool = False,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    max_model_len: int = DEFAULT_MAX_MODEL_LEN,
    batch_size: int = DEFAULT_BATCH_SIZE,
    tables_json: Path | str | None = None,
    split: str = "validation",
    sql_timeout: float = DEFAULT_SQL_TIMEOUT_SECONDS,
    generate_fn: GenerateFn | None = None,
) -> dict[str, Any]:
    """End-to-end Spider benchmark runner writing JSON metrics and failure traces to `output`."""
    env_cfg = load_hf_env()
    hf_token = env_cfg.get("hf_token")
    effective_temp = 0.0 if greedy else temperature

    examples = load_eval_examples(
        data_source=data,
        db_dir=db_dir,
        max_samples=max_samples,
        tables_json=tables_json,
        split=split,
        hf_token=hf_token,
    )

    if generate_fn is None:
        if backend == "vllm":
            generate_fn = build_vllm_generator(
                model_name_or_path=model,
                adapter_path=adapter,
                temperature=effective_temp,
                top_p=top_p,
                top_k=top_k,
                max_new_tokens=max_new_tokens,
                max_model_len=max_model_len,
                hf_token=hf_token,
            )
        elif backend == "transformers":
            generate_fn = build_transformers_generator(
                model_name_or_path=model,
                adapter_path=adapter,
                temperature=effective_temp,
                top_p=top_p,
                top_k=top_k,
                max_new_tokens=max_new_tokens,
                batch_size=batch_size,
                hf_token=hf_token,
            )
        else:
            raise ValueError(
                f"Unsupported backend {backend!r}. Choose 'transformers' or 'vllm'."
            )

    metrics = evaluate_examples(
        examples=examples,
        generate_fn=generate_fn,
        sql_timeout=sql_timeout,
        max_new_tokens=max_new_tokens,
    )
    gen_config: dict[str, Any] = {
        "temperature": effective_temp,
        "top_p": 1.0 if effective_temp == 0.0 else top_p,
        "top_k": -1 if effective_temp == 0.0 else top_k,
        "greedy": effective_temp == 0.0,
        "max_new_tokens": max_new_tokens,
    }
    if backend == "vllm":
        gen_config["max_model_len"] = max_model_len

    report: dict[str, Any] = {
        "model": model,
        "adapter": adapter,
        "backend": backend,
        "data": str(data),
        "generation_config": gen_config,
        **metrics,
    }

    output_path = Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(
        f"[SQL-R1 Eval] samples={report['num_samples']} | "
        f"EX={report['execution_accuracy']:.4f} | "
        f"safety={report['syntax_safety_rate']:.4f} | "
        f"format={report['format_compliance_rate']:.4f} | "
        f"avg_tokens={report['avg_completion_tokens']:.1f} | "
        f"tok/s={report['throughput_tokens_per_sec']:.1f} -> {output_path}",
        flush=True,
    )
    return report


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for `python -m src.eval_bench`."""
    parser = argparse.ArgumentParser(
        description="Evaluate Text-to-SQL Execution Accuracy (EX) on Spider 1.0."
    )
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="Base Hugging Face model ID or local path (e.g. Qwen/Qwen3-4B-Instruct-2507).",
    )
    parser.add_argument(
        "--adapter",
        type=str,
        default=None,
        help="Optional PEFT LoRA adapter repo ID or local checkpoint directory.",
    )
    parser.add_argument(
        "--data",
        type=str,
        required=True,
        help="Path to Spider dev.json, local dataset directory, or HF Hub dataset repo ID.",
    )
    parser.add_argument(
        "--db-dir",
        type=Path,
        required=True,
        help="Path to Spider SQLite `database/` directory.",
    )
    parser.add_argument(
        "--tables-json",
        type=Path,
        default=None,
        help="Optional path to Spider `tables.json`.",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Optional cap on evaluated dev samples (omit for full split).",
    )
    parser.add_argument(
        "--backend",
        type=str,
        choices=("transformers", "vllm"),
        default="transformers",
        help="Inference engine (`transformers` works locally without vllm; `vllm` for Colab A100).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Path to write output evaluation JSON metrics and failure traces.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=DEFAULT_TEMPERATURE,
        help="Sampling temperature (Qwen3-4B-Instruct-2507 default: 0.7; 0.0 for greedy).",
    )
    parser.add_argument(
        "--top-p",
        type=float,
        default=DEFAULT_TOP_P,
        help="Nucleus sampling top_p (Qwen3-4B-Instruct-2507 default: 0.8).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_TOP_K,
        help="Top-k sampling filter (Qwen3-4B-Instruct-2507 default: 20).",
    )
    parser.add_argument(
        "--greedy",
        action="store_true",
        help="Force deterministic greedy decoding (temperature=0.0) for reproducible EX.",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=DEFAULT_MAX_NEW_TOKENS,
        help="Maximum generated completion tokens per example.",
    )
    parser.add_argument(
        "--max-model-len",
        type=int,
        default=DEFAULT_MAX_MODEL_LEN,
        help="Maximum context length passed to `vllm.LLM(max_model_len=...)` (ignored for transformers).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help="Batch size when using `--backend transformers`.",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="validation",
        help="Dataset split name when `--data` is a Hugging Face dataset.",
    )
    parser.add_argument(
        "--sql-timeout",
        type=float,
        default=DEFAULT_SQL_TIMEOUT_SECONDS,
        help="Per-query read-only SQLite execution timeout in seconds.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entrypoint for Spider execution accuracy benchmarking."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    args = parse_args(argv)
    run_benchmark(
        model=args.model,
        adapter=args.adapter,
        data=args.data,
        db_dir=args.db_dir,
        tables_json=args.tables_json,
        max_samples=args.max_samples,
        backend=args.backend,
        output=args.output,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        greedy=args.greedy,
        max_new_tokens=args.max_new_tokens,
        max_model_len=args.max_model_len,
        batch_size=args.batch_size,
        split=args.split,
        sql_timeout=args.sql_timeout,
    )


if __name__ == "__main__":
    main()
