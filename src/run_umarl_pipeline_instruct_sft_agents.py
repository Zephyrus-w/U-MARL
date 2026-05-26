#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import copy
import json
import os
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Sequence

from qe_pipeline.common import (
    derive_checkpoint_path,
    derive_metrics_path,
    derive_state_path,
    derive_trace_path,
    load_input_data,
    save_json,
    str2bool,
    utcnow_iso,
)
from qe_pipeline.constants import AGENT_SPECS, AGENT_SPEC_BY_ID, SYSTEM_PROMPT
from qe_pipeline.judge_metrics import compute_direct_judger_unsure_token_metrics
from qe_pipeline.parsers import parse_agent_response
from qe_pipeline.prompts import load_prompt_template, load_prompt_templates
from qe_pipeline.span_validation import validate_primary_agent_mt_spans
from qe_pipeline.workspace import (
    agent_output_is_final,
    initialize_rows as initialize_primary_rows,
    persist_updated_rows,
    refresh_final_summary as refresh_primary_final_summary,
    rewrite_latest_output,
    set_primary_required_agent_ids,
    summarize_rows as summarize_primary_rows,
)

from run_qe_direct_judger import (  # noqa: E402
    build_metrics_payload as build_direct_metrics_payload,
    initialize_rows as initialize_direct_rows,
    print_summary as print_direct_summary,
    refresh_final_summary as refresh_direct_final_summary,
    rewrite_latest_output as rewrite_direct_output,
    run_direct_judger_stage,
    summarize_rows as summarize_direct_rows,
    write_state as write_direct_state,
)
from build_direct_aggregator_metrics import compute_word_metrics_dataset  # noqa: E402


SCRIPT_DIR = Path(__file__).resolve().parent
SYSTEM_ROOT = SCRIPT_DIR.parent
PROMPTS_DIR = SYSTEM_ROOT / "prompts" / "for_instruct"

DEFAULT_AGENT_MODEL_PATHS = {
    "omission": SYSTEM_ROOT / "post_training/sft_for_instruct/models/instruct_oms_format",
    "grammatical": SYSTEM_ROOT / "post_training/sft_for_instruct/models/instruct_grammar_format",
    "factual": SYSTEM_ROOT / "post_training/sft_for_instruct/models/instruct_fact_format",
    "term": SYSTEM_ROOT / "post_training/sft_for_instruct/models/instruct_term_format",
    "loanword": SYSTEM_ROOT / "post_training/sft_for_instruct/models/instruct_loanword_format",
}
DEFAULT_JUDGE_MODEL_PATH = Path("${MODEL_ROOT}/instruct-2507_mr_3b_delta")
DEFAULT_PROMPT_CONFIG_PATH = PROMPTS_DIR / "agent_prompts_instruct.json"
DEFAULT_DIRECT_JUDGER_PROMPT_PATH = PROMPTS_DIR / "direct_judge_instruct.txt"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run U-MARL with five specialized instruct SFT primary agents and an instruct direct judge."
    )
    parser.add_argument("--input_path", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--output_suffix", default="")
    parser.add_argument("--prompt_config_path", default=str(DEFAULT_PROMPT_CONFIG_PATH))
    parser.add_argument("--direct_judger_prompt_path", default=str(DEFAULT_DIRECT_JUDGER_PROMPT_PATH))
    parser.add_argument("--judge_model_path", default=str(DEFAULT_JUDGE_MODEL_PATH))
    parser.add_argument("--omission_model_path", default=str(DEFAULT_AGENT_MODEL_PATHS["omission"]))
    parser.add_argument("--grammatical_model_path", default=str(DEFAULT_AGENT_MODEL_PATHS["grammatical"]))
    parser.add_argument("--factual_model_path", default=str(DEFAULT_AGENT_MODEL_PATHS["factual"]))
    parser.add_argument("--term_model_path", default=str(DEFAULT_AGENT_MODEL_PATHS["term"]))
    parser.add_argument("--loanword_model_path", default=str(DEFAULT_AGENT_MODEL_PATHS["loanword"]))
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--primary_batch_size", type=int, default=128)
    parser.add_argument("--judger_batch_size", type=int, default=256)
    parser.add_argument("--max_length", type=int, default=1024)
    parser.add_argument("--max_model_len", type=int, default=4096)
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.9)
    parser.add_argument(
        "--vllm_max_num_seqs",
        type=int,
        default=0,
        help="vLLM max_num_seqs. 0 uses the current stage batch size.",
    )
    parser.add_argument(
        "--vllm_enforce_eager",
        type=str,
        default="true",
        help="Whether to disable vLLM cudagraph capture. true reduces eval-time memory spikes.",
    )
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--top_p", type=float, default=0.8)
    parser.add_argument("--thinking", choices=["yes", "no"], default="no")
    parser.add_argument("--max_attempts", type=int, default=3)
    parser.add_argument("--parser_profile", default="instruct_no_reason")
    parser.add_argument("--resume", default="true")
    parser.add_argument("--max_samples", type=int, default=0)
    parser.add_argument("--max_items", type=int, default=0)
    parser.add_argument("--ray_address", default="")
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument(
        "--skip_judge",
        action="store_true",
        help="Run only the five primary instruct SFT agents and skip the direct judge stage.",
    )
    return parser.parse_args()


def build_paths(input_path: Path, output_dir: Path, output_suffix: str) -> Dict[str, Path]:
    base_name = f"output_{input_path.stem}"
    return {
        "primary_output_path": output_dir / f"{base_name}.primary_only{output_suffix}.jsonl",
        "final_output_path": output_dir / f"{base_name}{output_suffix}.jsonl",
    }


def remove_if_exists(path: str) -> None:
    if path and os.path.exists(path):
        os.remove(path)


def print_primary_summary(label: str, rows: Sequence[Dict[str, Any]]) -> None:
    summary = summarize_primary_rows(rows)
    print(
        f"[{label}] samples_total={summary['sample_count']} "
        f"samples_completed={summary['record_completed_count']} "
        f"samples_pending={summary['pending_sample_count']} "
        f"next_pending_stage={summary['next_pending_stage']}"
    )
    print(f"[{label}] final_status_counts={summary['final_status_counts']}")
    print(
        f"[{label}] primary_complete={summary['primary_complete_count']} "
        f"primary_valid={summary['primary_valid_count']}"
    )


def render_base_prompt(template: str, row: Dict[str, Any]) -> str:
    rendered = template
    replacements = {
        "src_sentence": str(row.get("src", "") or ""),
        "mt_sentence": str(row.get("mt", "") or ""),
        "src": str(row.get("src", "") or ""),
        "mt": str(row.get("mt", "") or ""),
    }
    for key, value in replacements.items():
        rendered = rendered.replace("{" + key + "}", value)
    return rendered


def invalidate_primary_result_for_span_grounding(agent_id: str, row: Dict[str, Any], parsed: Any) -> Any:
    if not bool(getattr(parsed, "is_valid", False)):
        return parsed
    span_errors = validate_primary_agent_mt_spans(
        row,
        {
            "is_valid": True,
            "sure_items": list(parsed.sure_items or []),
            "unsure_items": list(parsed.unsure_items or []),
            "sure_mt_spans": list(parsed.sure_mt_spans or []),
        },
    )
    if not span_errors:
        return parsed
    parsed.is_valid = False
    parsed.parse_errors = list(dict.fromkeys(
        list(parsed.parse_errors or []) + [str(error.get("parse_error", "") or "") for error in span_errors]
    ))
    setattr(parsed, "span_grounding_errors", [dict(error) for error in span_errors])
    parsed.sure_items = []
    parsed.unsure_items = []
    parsed.sure_mt_spans = []
    parsed.validated_lines = []
    parsed.has_unsure = False
    return parsed


def run_primary_stage_instruct(
    args: Any,
    role_to_template: Dict[str, str],
    rows: List[Dict[str, Any]],
    backend: Any,
    checkpoint_path: str,
    trace_path: str,
    stage_timings: Dict[str, float],
) -> None:
    requested_agent_ids = set(getattr(args, "primary_agent_ids", None) or [])
    agent_specs = [spec for spec in AGENT_SPECS if not requested_agent_ids or spec["agent_id"] in requested_agent_ids]
    for spec in agent_specs:
        agent_id = spec["agent_id"]
        template = role_to_template[spec["config_role"]]
        round_idx = 0
        while True:
            retry_indices = [
                idx
                for idx, row in enumerate(rows)
                if (
                    not bool(row.get("record_completed"))
                    or str((row.get("final") or {}).get("status", "") or "") == "pending_primary"
                )
                and not agent_output_is_final(
                    (((row.get("primary") or {}).get("agent_outputs") or {}).get(agent_id, {}) or {})
                )
            ]
            if not retry_indices:
                break
            round_idx += 1
            indexed_prompts = [(idx, render_base_prompt(template, rows[idx])) for idx in retry_indices]

            def handle_batch_outputs(batch_outputs: Dict[int, str], batch_meta: Dict[str, int]) -> None:
                updated_indices = set()
                for idx, raw_response in batch_outputs.items():
                    parsed = parse_agent_response(
                        agent_id=agent_id,
                        raw_response=raw_response,
                        thinking=args.thinking,
                        parser_profile=getattr(args, "parser_profile", "instruct_no_reason"),
                    )
                    parsed = invalidate_primary_result_for_span_grounding(agent_id, rows[idx], parsed)
                    agent_output = rows[idx]["primary"]["agent_outputs"][agent_id]
                    previous_attempt = int(agent_output.get("attempt_count", 0) or 0)
                    max_attempt_count = max(1, int(agent_output.get("max_attempt_count", args.max_attempts) or args.max_attempts))
                    rows[idx]["primary"]["agent_outputs"][agent_id] = {
                        "agent_id": agent_id,
                        "role_name": spec["role_name"],
                        "attempt_count": previous_attempt + 1,
                        "max_attempt_count": max_attempt_count,
                        "raw_response": parsed.raw_response,
                        "final_response": parsed.final_response,
                        "has_think_tag": parsed.has_think_tag,
                        "is_valid": parsed.is_valid,
                        "parse_errors": parsed.parse_errors,
                        "span_grounding_errors": list(getattr(parsed, "span_grounding_errors", []) or []),
                        "sure_items": parsed.sure_items,
                        "unsure_items": parsed.unsure_items,
                        "sure_mt_spans": parsed.sure_mt_spans,
                        "validated_lines": parsed.validated_lines,
                        "has_unsure": parsed.has_unsure,
                    }
                    refresh_primary_final_summary(rows[idx])
                    updated_indices.add(idx)
                persist_updated_rows(
                    checkpoint_path=checkpoint_path,
                    trace_path=trace_path,
                    all_rows=rows,
                    updated_indices=sorted(updated_indices),
                    stage=f"primary.{agent_id}",
                    message=(
                        f"round={round_idx} worker={batch_meta['worker_id']} "
                        f"worker_batch={batch_meta['worker_batch_index']} prompts={batch_meta['prompt_count']}"
                    ),
                )

            elapsed = backend.run_generation_stage_incremental(
                stage_name=f"primary.{agent_id}.round_{round_idx}",
                indexed_user_prompts=indexed_prompts,
                system_prompt=SYSTEM_PROMPT,
                batch_size=args.batch_size,
                thinking=args.thinking,
                on_batch_done=handle_batch_outputs,
            )
            stage_timings[f"primary.{agent_id}"] = stage_timings.get(f"primary.{agent_id}", 0.0) + elapsed


def agent_model_paths(args: argparse.Namespace) -> Dict[str, str]:
    return {
        "omission": args.omission_model_path,
        "grammatical": args.grammatical_model_path,
        "factual": args.factual_model_path,
        "term": args.term_model_path,
        "loanword": args.loanword_model_path,
    }


def model_dir_is_loadable(path: Path) -> bool:
    config_path = path / "config.json"
    if not config_path.exists():
        return False
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except Exception:
        return False
    return bool(str(config.get("model_type", "") or "").strip())


def resolve_model_path(path: str) -> str:
    model_path = Path(path).resolve()
    if model_dir_is_loadable(model_path):
        return str(model_path)
    checkpoint_dirs = sorted(model_path.glob("checkpoint-*"), key=lambda p: p.name)
    loadable = [candidate for candidate in checkpoint_dirs if model_dir_is_loadable(candidate)]
    if len(loadable) == 1:
        return str(loadable[0].resolve())
    if len(loadable) > 1:
        def checkpoint_num(candidate: Path) -> int:
            try:
                return int(candidate.name.rsplit("-", 1)[1])
            except Exception:
                return -1
        return str(sorted(loadable, key=checkpoint_num)[-1].resolve())
    return str(model_path)


def resolved_agent_model_paths(args: argparse.Namespace) -> Dict[str, str]:
    return {agent_id: resolve_model_path(path) for agent_id, path in agent_model_paths(args).items()}


def validate_paths(paths: Sequence[Path]) -> None:
    missing = [path for path in paths if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing required paths:\n" + "\n".join(str(path) for path in missing))


def primary_format_stats(rows: Sequence[Dict[str, Any]], max_attempts: int) -> Dict[str, Any]:
    per_agent: Dict[str, Any] = {}
    for spec in AGENT_SPECS:
        agent_id = spec["agent_id"]
        total = len(rows)
        attempts = Counter()
        errors = Counter()
        valid_count = 0
        for row in rows:
            info = (((row.get("primary") or {}).get("agent_outputs") or {}).get(agent_id) or {})
            attempt_count = int(info.get("attempt_count", 0) or 0)
            attempts[attempt_count] += 1
            if bool(info.get("is_valid")):
                valid_count += 1
            else:
                for error in info.get("parse_errors") or []:
                    errors[str(error)] += 1
        cumulative = {}
        for attempt in range(1, max_attempts + 1):
            ok = sum(
                1
                for row in rows
                if bool(((((row.get("primary") or {}).get("agent_outputs") or {}).get(agent_id) or {})).get("is_valid"))
                and int(((((row.get("primary") or {}).get("agent_outputs") or {}).get(agent_id) or {})).get("attempt_count", 0) or 0)
                <= attempt
            )
            cumulative[str(attempt)] = {
                "ok": ok,
                "total": total,
                "rate": ok / total if total else 0.0,
            }
        per_agent[agent_id] = {
            "valid_count": valid_count,
            "total": total,
            "valid_rate": valid_count / total if total else 0.0,
            "attempt_count_distribution": dict(sorted(attempts.items())),
            "format_ok_after_attempt": cumulative,
            "parse_error_counts": dict(errors.most_common()),
        }
    return per_agent


def direct_format_stats(rows: Sequence[Dict[str, Any]], max_attempts: int) -> Dict[str, Any]:
    items = [
        item
        for row in rows
        for item in ((row.get("direct_judger") or {}).get("items") or [])
        if isinstance(item, dict)
    ]
    total = len(items)
    errors = Counter()
    attempts = Counter()
    valid_count = 0
    for item in items:
        state = item.get("target_14b") or {}
        attempt_count = int(state.get("attempt_count", 0) or 0)
        attempts[attempt_count] += 1
        if bool(state.get("is_valid")):
            valid_count += 1
        else:
            for error in state.get("parse_errors") or []:
                errors[str(error)] += 1
    cumulative = {}
    for attempt in range(1, max_attempts + 1):
        ok = sum(
            1
            for item in items
            if bool((item.get("target_14b") or {}).get("is_valid"))
            and int((item.get("target_14b") or {}).get("attempt_count", 0) or 0) <= attempt
        )
        cumulative[str(attempt)] = {"ok": ok, "total": total, "rate": ok / total if total else 0.0}
    return {
        "valid_count": valid_count,
        "total": total,
        "valid_rate": valid_count / total if total else 0.0,
        "attempt_count_distribution": dict(sorted(attempts.items())),
        "format_ok_after_attempt": cumulative,
        "parse_error_counts": dict(errors.most_common()),
    }


def primary_only_word_metrics(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    metric_items = [
        {
            "sample": row,
            "is_valid": str((row.get("final") or {}).get("status", "") or "") == "final",
            "spans": list((row.get("final") or {}).get("final_spans") or []),
        }
        for row in rows
    ]
    word_level, _ = compute_word_metrics_dataset(metric_items)
    return word_level


def make_primary_args(args: argparse.Namespace, model_path: str, agent_id: str) -> SimpleNamespace:
    primary_args = SimpleNamespace(**vars(args))
    primary_args.model_path = model_path
    primary_args.batch_size = int(args.primary_batch_size)
    primary_args.primary_agent_ids = [agent_id]
    return primary_args


def make_direct_args(
    args: argparse.Namespace,
    paths: Dict[str, Path],
    checkpoint_path: str,
    trace_path: str,
    state_path: str,
    metrics_path: str,
) -> SimpleNamespace:
    return SimpleNamespace(
        source_output_path=str(paths["primary_output_path"]),
        model_path=str(Path(args.judge_model_path).resolve()),
        prompt_path=str(Path(args.direct_judger_prompt_path).resolve()),
        output_path=str(paths["final_output_path"]),
        checkpoint_path=checkpoint_path,
        trace_path=trace_path,
        state_path=state_path,
        metrics_path=metrics_path,
        batch_size=int(args.judger_batch_size),
        num_workers=int(args.num_workers),
        max_length=int(args.max_length),
        max_model_len=int(args.max_model_len),
        gpu_memory_utilization=float(args.gpu_memory_utilization),
        vllm_max_num_seqs=int(args.vllm_max_num_seqs),
        vllm_enforce_eager=str(args.vllm_enforce_eager),
        temperature=float(args.temperature),
        top_p=float(args.top_p),
        thinking=str(args.thinking),
        max_attempts=int(args.max_attempts),
        primary_agent_ids=",".join(spec["agent_id"] for spec in AGENT_SPECS),
        max_samples=int(args.max_samples),
        max_items=int(args.max_items),
        resume=bool(args.resume),
        ray_address=str(args.ray_address or ""),
        ignore_attempt_count=False,
        include_unsure_reason="false",
    )


def run_primary(args: argparse.Namespace, paths: Dict[str, Path]) -> List[Dict[str, Any]]:
    input_data = load_input_data(str(Path(args.input_path).resolve()))
    if args.max_samples > 0:
        input_data = input_data[: args.max_samples]
    if not input_data:
        raise ValueError("Input dataset is empty.")

    output_path = str(paths["primary_output_path"])
    checkpoint_path = derive_checkpoint_path(output_path)
    trace_path = derive_trace_path(output_path)
    state_path = derive_state_path(output_path)
    metrics_path = derive_metrics_path(output_path)

    if not args.resume:
        for path in (output_path, checkpoint_path, trace_path, state_path, metrics_path):
            remove_if_exists(path)

    rows = initialize_primary_rows(
        input_data=input_data,
        output_path=output_path,
        checkpoint_path=checkpoint_path,
        resume=args.resume,
    )
    primary_agent_ids = [spec["agent_id"] for spec in AGENT_SPECS]
    for row in rows:
        set_primary_required_agent_ids(row, primary_agent_ids)
        for agent_id in primary_agent_ids:
            row["primary"]["agent_outputs"][agent_id]["max_attempt_count"] = max(1, int(args.max_attempts))
        refresh_primary_final_summary(row)

    role_to_template = load_prompt_templates(
        str(Path(args.prompt_config_path).resolve()),
        roles=[spec["config_role"] for spec in AGENT_SPECS],
    )
    stage_timings: Dict[str, float] = {}
    model_paths = resolved_agent_model_paths(args)

    print("============================================================")
    print("[primary-run-config]")
    print(f"input_path={args.input_path}")
    print(f"output_path={output_path}")
    print(f"checkpoint_path={checkpoint_path}")
    print(f"prompt_config_path={args.prompt_config_path}")
    print(f"max_attempts={args.max_attempts} parser_profile={args.parser_profile}")
    print(f"batch_size={args.primary_batch_size} num_workers={args.num_workers}")
    print("agent_model_paths=" + json.dumps(model_paths, ensure_ascii=False, indent=2))
    print("============================================================")
    print_primary_summary("primary.before", rows)

    if args.dry_run:
        return rows

    from qe_pipeline.inference import RayVLLMContext

    for spec in AGENT_SPECS:
        agent_id = spec["agent_id"]
        agent_args = make_primary_args(args, model_paths[agent_id], agent_id)
        print("============================================================")
        print(f"[primary-agent] agent_id={agent_id} model_path={agent_args.model_path}")
        print("============================================================")
        with RayVLLMContext(agent_args) as backend:
            run_primary_stage_instruct(
                args=agent_args,
                role_to_template=role_to_template,
                rows=rows,
                backend=backend,
                checkpoint_path=checkpoint_path,
                trace_path=trace_path,
                stage_timings=stage_timings,
            )
        rewrite_latest_output(output_path, rows)

    for row in rows:
        refresh_primary_final_summary(row)
    rewrite_latest_output(output_path, rows)
    metrics_payload = {
        "metric_name": "qe_primary_only_instruct_sft_agents",
        "generated_at": utcnow_iso(),
        "input_path": str(Path(args.input_path).resolve()),
        "prompt_config_path": str(Path(args.prompt_config_path).resolve()),
        "agent_model_paths": {key: str(Path(value).resolve()) for key, value in model_paths.items()},
        "output_path": output_path,
        "summary": summarize_primary_rows(rows),
        "word_level": primary_only_word_metrics(rows),
        "primary_format": primary_format_stats(rows, max_attempts=int(args.max_attempts)),
        "timing_sec": stage_timings,
    }
    save_json(metrics_path, metrics_payload)
    save_json(
        state_path,
        {
            "generated_at": utcnow_iso(),
            "mode": "primary_only_instruct_sft_agents",
            "resume": bool(args.resume),
            "input_path": str(Path(args.input_path).resolve()),
            "output_path": output_path,
            "checkpoint_path": checkpoint_path,
            "trace_path": trace_path,
            "metrics_path": metrics_path,
            "summary": summarize_primary_rows(rows),
        },
    )
    print_primary_summary("primary.after", rows)
    print(f"primary_output_path={output_path}")
    print(f"primary_metrics_path={metrics_path}")
    return rows


def run_direct(args: argparse.Namespace, paths: Dict[str, Path], source_rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    output_path = str(paths["final_output_path"])
    checkpoint_path = derive_checkpoint_path(output_path)
    trace_path = derive_trace_path(output_path)
    state_path = derive_state_path(output_path)
    metrics_path = derive_metrics_path(output_path)

    if not args.resume:
        for path in (output_path, checkpoint_path, trace_path, state_path, metrics_path):
            remove_if_exists(path)

    primary_agent_ids = [spec["agent_id"] for spec in AGENT_SPECS]
    rows = initialize_direct_rows(
        source_rows=[copy.deepcopy(row) for row in source_rows],
        output_path=output_path,
        checkpoint_path=checkpoint_path,
        resume=bool(args.resume),
        max_samples=int(args.max_samples),
        primary_agent_ids=primary_agent_ids,
    )
    for row in rows:
        for item in ((row.get("direct_judger") or {}).get("items") or []):
            target_state = item.get("target_14b") or {}
            target_state["max_attempt_count"] = max(1, int(args.max_attempts))
            item["target_14b"] = target_state
        refresh_direct_final_summary(row)

    direct_args = make_direct_args(args, paths, checkpoint_path, trace_path, state_path, metrics_path)
    prompt_template = load_prompt_template(str(Path(args.direct_judger_prompt_path).resolve()))
    stage_timings: Dict[str, float] = {}
    run_started_at = utcnow_iso()

    print("============================================================")
    print("[direct-judger-run-config]")
    print(f"source_output_path={paths['primary_output_path']}")
    print(f"model_path={direct_args.model_path}")
    print(f"prompt_path={direct_args.prompt_path}")
    print(f"output_path={output_path}")
    print(f"checkpoint_path={checkpoint_path}")
    print(f"include_unsure_reason={direct_args.include_unsure_reason}")
    print(f"max_attempts={direct_args.max_attempts} batch_size={direct_args.batch_size}")
    print("============================================================")
    print_direct_summary("direct.before", rows)

    llm_prompt_count = 0
    if not args.dry_run:
        llm_prompt_count = run_direct_judger_stage(
            args=direct_args,
            prompt_template=prompt_template,
            rows=rows,
            checkpoint_path=checkpoint_path,
            trace_path=trace_path,
            stage_timings=stage_timings,
        )

    for row in rows:
        refresh_direct_final_summary(row)
    rewrite_direct_output(output_path, rows)
    metrics_payload = build_direct_metrics_payload(
        args=direct_args,
        rows=rows,
        stage_timings=stage_timings,
        llm_prompt_count=llm_prompt_count,
        run_started_at=run_started_at,
    )
    metrics_payload["primary_format"] = primary_format_stats(source_rows, max_attempts=int(args.max_attempts))
    metrics_payload["direct_judger_format"] = direct_format_stats(rows, max_attempts=int(args.max_attempts))
    metrics_payload["judge_unsure_token_level"] = {
        "candidate_invalid_skipped": compute_direct_judger_unsure_token_metrics(rows, invalid_as_drop=False),
        "candidate_invalid_as_drop": compute_direct_judger_unsure_token_metrics(rows, invalid_as_drop=True),
    }
    save_json(metrics_path, metrics_payload)
    write_direct_state(
        state_path,
        args=direct_args,
        output_path=output_path,
        checkpoint_path=checkpoint_path,
        trace_path=trace_path,
        metrics_path=metrics_path,
        run_started_at=run_started_at,
        rows=rows,
    )
    print_direct_summary("direct.after", rows)
    print(f"final_output_path={output_path}")
    print(f"final_metrics_path={metrics_path}")
    return rows


def main() -> None:
    args = parse_args()
    args.resume = str2bool(args.resume)
    input_path = Path(args.input_path).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = build_paths(input_path=input_path, output_dir=output_dir, output_suffix=args.output_suffix)
    required_paths = [
        input_path,
        Path(args.prompt_config_path).resolve(),
        *[Path(path).resolve() for path in resolved_agent_model_paths(args).values()],
    ]
    if not args.skip_judge:
        required_paths.extend(
            [
                Path(args.direct_judger_prompt_path).resolve(),
                Path(args.judge_model_path).resolve(),
            ]
        )
    validate_paths(required_paths)

    source_rows = run_primary(args, paths)
    if args.skip_judge:
        print("skip_judge=true; direct judge stage skipped.")
        return
    run_direct(args, paths, source_rows)


if __name__ == "__main__":
    main()
