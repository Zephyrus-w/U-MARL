from __future__ import annotations

import copy
from typing import Any, Dict, List, Sequence, Set, Tuple

from .common import (
    derive_advanced_batch_error_path,
    derive_advanced_batch_input_path,
    derive_advanced_batch_output_path,
    derive_advanced_batch_state_path,
    derive_checkpoint_path,
    derive_metrics_path,
    derive_state_path,
    derive_trace_path,
    get_sample_id,
    load_input_data,
    load_jsonl_rows,
    load_latest_jsonl_map,
    merge_sample_with_existing,
    save_json,
    str2bool,
    utcnow_iso,
)
from .constants import AGENT_SPEC_BY_ID, DEFAULT_PROMPT_CONFIG_PATH, MAX_PARSE_ATTEMPTS, SYSTEM_PROMPT
from .inference import RayVLLMContext
from .parsers import parse_agent_response_no_unsure
from .pipeline import _invalidate_primary_result_for_placeholder, _print_summary, _remove_if_exists, _render_base_prompt
from .prompts import load_prompt_template, load_prompt_templates
from .workspace import (
    agent_output_is_final,
    build_metrics_payload,
    ensure_row_schema,
    make_empty_agent_output,
    persist_updated_rows,
    refresh_final_summary,
    rewrite_latest_output,
    summarize_rows,
)


DIRECT_AGENTS_ABLATION_MODE = "direct_agents_ablation_no_pipeline"
REUSED_AGENT_IDS: Tuple[str, ...] = ()
RERUN_AGENT_IDS = ("omission", "grammatical", "factual", "term", "loanword")


def _load_source_rows(input_path: str) -> List[Dict[str, Any]]:
    if input_path.endswith(".jsonl"):
        rows = load_jsonl_rows(input_path)
    else:
        rows = load_input_data(input_path)
    if not rows:
        raise ValueError("Input dataset is empty.")
    if not all(isinstance(row, dict) for row in rows):
        raise ValueError(f"Input must contain JSON objects only: {input_path}")
    return rows


def _make_empty_search_state() -> Dict[str, Any]:
    return {
        "initialized": True,
        "complete": True,
        "items": [],
        "summary": {},
    }


def _make_cleared_final_state() -> Dict[str, Any]:
    return {
        "status": "pending_primary",
        "aggregator_mode": DIRECT_AGENTS_ABLATION_MODE,
        "sure_spans": [],
        "resolved_unsure_spans": [],
        "final_spans": [],
        "pending_item_ids": [],
        "resolved_keep_item_ids": [],
        "resolved_drop_item_ids": [],
        "invalid_primary_agents": [],
        "word_metrics": None,
        "last_built_at": "",
    }


def _prepare_fresh_row(sample: Dict[str, Any], sample_id: str, sample_index: int) -> Dict[str, Any]:
    row = copy.deepcopy(sample)
    row["sample_id"] = sample_id
    row["sample_index"] = sample_index
    ensure_row_schema(row)

    row["search"] = _make_empty_search_state()
    row["final"] = _make_cleared_final_state()

    primary = row["primary"]
    for agent_id in RERUN_AGENT_IDS:
        primary["agent_outputs"][agent_id] = make_empty_agent_output(agent_id)
    primary["complete"] = False
    primary["all_agents_valid"] = False
    primary["sure_spans"] = []
    primary["validated_findings"] = ""

    row["record_completed"] = False
    row["last_updated_at"] = ""
    refresh_final_summary(row)
    return row


def initialize_rows_for_direct_agents_ablation(
    input_data: Sequence[Dict[str, Any]],
    output_path: str,
    checkpoint_path: str,
    resume: bool,
) -> Tuple[List[Dict[str, Any]], List[int]]:
    existing_output_map = load_latest_jsonl_map([output_path, checkpoint_path]) if resume else {}
    all_rows: List[Dict[str, Any]] = []
    prepared_indices: List[int] = []
    for idx, sample in enumerate(input_data):
        sample_id = get_sample_id(sample, idx)
        existing = existing_output_map.get(sample_id) or existing_output_map.get(f"idx_{idx}")
        if existing is not None:
            row = merge_sample_with_existing(sample, existing, sample_id, idx)
            ensure_row_schema(row)
            refresh_final_summary(row)
        else:
            row = _prepare_fresh_row(sample, sample_id, idx)
            prepared_indices.append(idx)
        all_rows.append(row)
    return all_rows, prepared_indices


def _reparse_invalid_rows_with_current_parser(rows: Sequence[Dict[str, Any]], thinking: str) -> List[int]:
    updated_indices: List[int] = []
    for idx, row in enumerate(rows):
        row_changed = False
        agent_outputs = ((row.get("primary") or {}).get("agent_outputs") or {})
        for agent_id in RERUN_AGENT_IDS:
            agent_output = agent_outputs.get(agent_id) or {}
            raw_response = str(agent_output.get("raw_response", "") or "")
            if not raw_response or bool(agent_output.get("is_valid")):
                continue

            parsed = parse_agent_response_no_unsure(
                agent_id=agent_id,
                raw_response=raw_response,
                thinking=thinking,
            )
            parsed = _invalidate_primary_result_for_placeholder(
                agent_id=agent_id,
                row=row,
                parsed=parsed,
            )

            new_payload = {
                "agent_id": agent_id,
                "role_name": AGENT_SPEC_BY_ID[agent_id]["role_name"],
                "attempt_count": int(agent_output.get("attempt_count", 0) or 0),
                "max_attempt_count": int(agent_output.get("max_attempt_count", MAX_PARSE_ATTEMPTS) or MAX_PARSE_ATTEMPTS),
                "raw_response": raw_response,
                "final_response": parsed.final_response,
                "has_think_tag": parsed.has_think_tag,
                "is_valid": parsed.is_valid,
                "parse_errors": parsed.parse_errors,
                "sure_items": parsed.sure_items,
                "unsure_items": [],
                "sure_mt_spans": parsed.sure_mt_spans,
                "validated_lines": parsed.validated_lines,
                "has_unsure": False,
            }
            comparable_old = {
                "final_response": str(agent_output.get("final_response", "") or ""),
                "has_think_tag": bool(agent_output.get("has_think_tag", False)),
                "is_valid": bool(agent_output.get("is_valid", False)),
                "parse_errors": list(agent_output.get("parse_errors") or []),
                "sure_items": list(agent_output.get("sure_items") or []),
                "sure_mt_spans": list(agent_output.get("sure_mt_spans") or []),
                "validated_lines": list(agent_output.get("validated_lines") or []),
            }
            comparable_new = {
                "final_response": new_payload["final_response"],
                "has_think_tag": new_payload["has_think_tag"],
                "is_valid": new_payload["is_valid"],
                "parse_errors": new_payload["parse_errors"],
                "sure_items": new_payload["sure_items"],
                "sure_mt_spans": new_payload["sure_mt_spans"],
                "validated_lines": new_payload["validated_lines"],
            }
            if comparable_new != comparable_old:
                agent_outputs[agent_id] = new_payload
                row_changed = True

        if row_changed:
            refresh_final_summary(row)
            updated_indices.append(idx)
    return updated_indices


def _reopen_invalid_rows(
    rows: Sequence[Dict[str, Any]],
    extra_attempts: int = MAX_PARSE_ATTEMPTS,
) -> List[int]:
    reopened_indices: List[int] = []
    extra_attempts = max(1, int(extra_attempts))
    for idx, row in enumerate(rows):
        if str((row.get("final") or {}).get("status", "") or "") != "invalid_primary":
            continue

        agent_outputs = ((row.get("primary") or {}).get("agent_outputs") or {})
        row_changed = False
        for agent_id in RERUN_AGENT_IDS:
            agent_output = agent_outputs.get(agent_id) or {}
            if bool(agent_output.get("is_valid")):
                continue
            if not agent_output_is_final(agent_output):
                continue
            try:
                attempt_count = int(agent_output.get("attempt_count", 0))
            except Exception:
                attempt_count = 0
            try:
                max_attempt_count = int(agent_output.get("max_attempt_count", MAX_PARSE_ATTEMPTS))
            except Exception:
                max_attempt_count = MAX_PARSE_ATTEMPTS
            max_attempt_count = max(MAX_PARSE_ATTEMPTS, max_attempt_count)
            if attempt_count >= max_attempt_count:
                agent_output["max_attempt_count"] = attempt_count + extra_attempts
                row_changed = True

        if row_changed:
            row["record_completed"] = False
            refresh_final_summary(row)
            reopened_indices.append(idx)
    return reopened_indices


def _run_agent_stage(
    *,
    args: Any,
    agent_id: str,
    template: str,
    rows: List[Dict[str, Any]],
    backend: RayVLLMContext,
    checkpoint_path: str,
    trace_path: str,
    stage_timings: Dict[str, float],
) -> None:
    spec = AGENT_SPEC_BY_ID[agent_id]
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
        indexed_prompts = [(idx, _render_base_prompt(template, rows[idx])) for idx in retry_indices]
        outputs, elapsed = backend.run_generation_stage(
            stage_name=f"primary.{agent_id}.round_{round_idx}",
            indexed_user_prompts=indexed_prompts,
            system_prompt=SYSTEM_PROMPT,
            batch_size=args.batch_size,
            thinking=args.thinking,
        )
        stage_timings[f"primary.{agent_id}"] = stage_timings.get(f"primary.{agent_id}", 0.0) + elapsed

        updated_indices: Set[int] = set()
        for idx in retry_indices:
            raw_response = outputs.get(idx, "")
            parsed = parse_agent_response_no_unsure(
                agent_id=agent_id,
                raw_response=raw_response,
                thinking=args.thinking,
            )
            parsed = _invalidate_primary_result_for_placeholder(
                agent_id=agent_id,
                row=rows[idx],
                parsed=parsed,
            )
            agent_output = rows[idx]["primary"]["agent_outputs"][agent_id]
            previous_attempt = int(agent_output.get("attempt_count", 0))
            try:
                max_attempt_count = max(
                    MAX_PARSE_ATTEMPTS,
                    int(agent_output.get("max_attempt_count", MAX_PARSE_ATTEMPTS)),
                )
            except Exception:
                max_attempt_count = MAX_PARSE_ATTEMPTS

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
                "sure_items": parsed.sure_items,
                "unsure_items": [],
                "sure_mt_spans": parsed.sure_mt_spans,
                "validated_lines": parsed.validated_lines,
                "has_unsure": False,
            }
            refresh_final_summary(rows[idx])
            updated_indices.add(idx)

        persist_updated_rows(
            checkpoint_path=checkpoint_path,
            trace_path=trace_path,
            all_rows=rows,
            updated_indices=sorted(updated_indices),
            stage=f"primary.{agent_id}",
            message=f"round={round_idx}",
        )


def _has_pending_agent_work(rows: Sequence[Dict[str, Any]], agent_id: str) -> bool:
    return any(
        (
            not bool(row.get("record_completed"))
            or str((row.get("final") or {}).get("status", "") or "") == "pending_primary"
        )
        and not agent_output_is_final(
            (((row.get("primary") or {}).get("agent_outputs") or {}).get(agent_id, {}) or {})
        )
        for row in rows
    )


def _write_direct_agents_ablation_state(
    *,
    state_path: str,
    source_output_path: str,
    output_path: str,
    checkpoint_path: str,
    trace_path: str,
    metrics_path: str,
    factual_prompt_path: str,
    term_prompt_path: str,
    loanword_prompt_path: str,
    model_path: str,
    resume: bool,
    run_started_at: str,
    run_finished_at: str,
    rows: Sequence[Dict[str, Any]],
) -> None:
    payload = {
        "generated_at": utcnow_iso(),
        "run_started_at": run_started_at,
        "run_finished_at": run_finished_at,
        "mode": DIRECT_AGENTS_ABLATION_MODE,
        "resume": resume,
        "source_output_path": source_output_path,
        "input_path": source_output_path,
        "output_path": output_path,
        "checkpoint_path": checkpoint_path,
        "trace_path": trace_path,
        "advanced_batch_state_path": derive_advanced_batch_state_path(output_path),
        "metrics_path": metrics_path,
        "model_path": model_path,
        "reused_primary_agents": list(REUSED_AGENT_IDS),
        "rerun_primary_agents": list(RERUN_AGENT_IDS),
        "prompt_paths": {
            "factual": factual_prompt_path,
            "term": term_prompt_path,
            "loanword": loanword_prompt_path,
        },
        "summary": summarize_rows(rows),
    }
    save_json(state_path, payload)


def run_direct_agents_ablation(args: Any) -> Dict[str, Any]:
    run_started_at = utcnow_iso()
    args.resume = str2bool(getattr(args, "resume", True))
    if not getattr(args, "prompt_config_path", ""):
        args.prompt_config_path = DEFAULT_PROMPT_CONFIG_PATH

    checkpoint_path = getattr(args, "checkpoint_path", "") or derive_checkpoint_path(args.output_path)
    trace_path = getattr(args, "trace_path", "") or derive_trace_path(args.output_path)
    state_path = getattr(args, "state_path", "") or derive_state_path(args.output_path)
    metrics_path = getattr(args, "metrics_path", "") or derive_metrics_path(args.output_path)

    if not args.resume:
        for path in (
            args.output_path,
            checkpoint_path,
            trace_path,
            state_path,
            metrics_path,
            derive_advanced_batch_state_path(args.output_path),
            derive_advanced_batch_input_path(args.output_path),
            derive_advanced_batch_output_path(args.output_path),
            derive_advanced_batch_error_path(args.output_path),
        ):
            _remove_if_exists(path)

    input_data = _load_source_rows(args.input_path)
    if args.max_samples > 0:
        input_data = input_data[: args.max_samples]
    if not input_data:
        raise ValueError("Input dataset is empty after applying max_samples.")

    rows, prepared_indices = initialize_rows_for_direct_agents_ablation(
        input_data=input_data,
        output_path=args.output_path,
        checkpoint_path=checkpoint_path,
        resume=args.resume,
    )
    reparsed_invalid_indices = _reparse_invalid_rows_with_current_parser(rows, args.thinking) if args.resume else []
    reopened_invalid_indices = _reopen_invalid_rows(rows) if args.resume else []

    print("============================================================")
    print("[run-config]")
    print(
        f"input_path={args.input_path}\n"
        f"model_path={args.model_path}\n"
        f"output_path={args.output_path}\n"
        f"checkpoint_path={checkpoint_path}\n"
        f"trace_path={trace_path}\n"
        f"state_path={state_path}\n"
        f"metrics_path={metrics_path}\n"
        f"factual_prompt_path={args.factual_prompt_path}\n"
        f"term_prompt_path={args.term_prompt_path}\n"
        f"loanword_prompt_path={args.loanword_prompt_path}"
    )
    print(
        f"mode={DIRECT_AGENTS_ABLATION_MODE} resume={args.resume} "
        f"max_samples={args.max_samples} prepared_rows={len(prepared_indices)} "
        f"reparsed_invalid_rows={len(reparsed_invalid_indices)} "
        f"reopened_invalid_rows={len(reopened_invalid_indices)} "
        f"reused_agents={','.join(REUSED_AGENT_IDS) or 'none'} "
        f"rerun_agents={','.join(RERUN_AGENT_IDS)}"
    )
    print(
        f"num_workers={args.num_workers} batch_size={args.batch_size} "
        f"max_length={args.max_length} thinking={args.thinking} "
        f"temperature={args.temperature} top_p={args.top_p}"
    )
    print("============================================================")
    _print_summary("before", rows)

    if prepared_indices or reparsed_invalid_indices or reopened_invalid_indices:
        rewrite_latest_output(args.output_path, rows)

    if prepared_indices:
        persist_updated_rows(
            checkpoint_path=checkpoint_path,
            trace_path=trace_path,
            all_rows=rows,
            updated_indices=prepared_indices,
            stage="prepare.initialize_from_raw_input",
            message="initialized_fresh_rows_for_all_primary_agents",
        )

    if reparsed_invalid_indices:
        persist_updated_rows(
            checkpoint_path=checkpoint_path,
            trace_path=trace_path,
            all_rows=rows,
            updated_indices=reparsed_invalid_indices,
            stage="prepare.reparse_invalid_raw",
            message="reparsed_existing_invalid_raw_response_with_current_parser",
        )

    if reopened_invalid_indices:
        persist_updated_rows(
            checkpoint_path=checkpoint_path,
            trace_path=trace_path,
            all_rows=rows,
            updated_indices=reopened_invalid_indices,
            stage="prepare.reopen_invalid_primary",
            message="extended_retry_budget_for_invalid_rerun_agents",
        )

    role_to_template = load_prompt_templates(
        args.prompt_config_path,
        roles=(
            AGENT_SPEC_BY_ID["omission"]["config_role"],
            AGENT_SPEC_BY_ID["grammatical"]["config_role"],
        ),
    )
    role_to_template.update({
        AGENT_SPEC_BY_ID["factual"]["config_role"]: load_prompt_template(args.factual_prompt_path),
        AGENT_SPEC_BY_ID["term"]["config_role"]: load_prompt_template(args.term_prompt_path),
        AGENT_SPEC_BY_ID["loanword"]["config_role"]: load_prompt_template(args.loanword_prompt_path),
    })

    stage_timings: Dict[str, float] = {}
    pending_agent_ids = [agent_id for agent_id in RERUN_AGENT_IDS if _has_pending_agent_work(rows, agent_id)]
    if pending_agent_ids:
        with RayVLLMContext(args) as backend:
            for agent_id in RERUN_AGENT_IDS:
                if agent_id not in pending_agent_ids:
                    continue
                _run_agent_stage(
                    args=args,
                    agent_id=agent_id,
                    template=role_to_template[AGENT_SPEC_BY_ID[agent_id]["config_role"]],
                    rows=rows,
                    backend=backend,
                    checkpoint_path=checkpoint_path,
                    trace_path=trace_path,
                    stage_timings=stage_timings,
                )
    else:
        print("[local] no pending ablation work.")

    for row in rows:
        refresh_final_summary(row)

    rewrite_latest_output(args.output_path, rows)
    metrics_payload = build_metrics_payload(args.output_path, rows)
    metrics_payload["timing_sec"] = stage_timings
    metrics_payload["mode"] = DIRECT_AGENTS_ABLATION_MODE
    metrics_payload["source_output_path"] = args.input_path
    metrics_payload["reused_primary_agents"] = list(REUSED_AGENT_IDS)
    metrics_payload["rerun_primary_agents"] = list(RERUN_AGENT_IDS)
    metrics_payload["prompt_paths"] = {
        "factual": args.factual_prompt_path,
        "term": args.term_prompt_path,
        "loanword": args.loanword_prompt_path,
    }
    save_json(metrics_path, metrics_payload)

    run_finished_at = utcnow_iso()
    _write_direct_agents_ablation_state(
        state_path=state_path,
        source_output_path=args.input_path,
        output_path=args.output_path,
        checkpoint_path=checkpoint_path,
        trace_path=trace_path,
        metrics_path=metrics_path,
        factual_prompt_path=args.factual_prompt_path,
        term_prompt_path=args.term_prompt_path,
        loanword_prompt_path=args.loanword_prompt_path,
        model_path=args.model_path,
        resume=args.resume,
        run_started_at=run_started_at,
        run_finished_at=run_finished_at,
        rows=rows,
    )

    _print_summary("after", rows)
    print(f"output_path={args.output_path}")
    print(f"checkpoint_path={checkpoint_path}")
    print(f"trace_path={trace_path}")
    print(f"state_path={state_path}")
    print(f"metrics_path={metrics_path}")
    return {
        "output_path": args.output_path,
        "checkpoint_path": checkpoint_path,
        "trace_path": trace_path,
        "state_path": state_path,
        "metrics_path": metrics_path,
        "summary": summarize_rows(rows),
    }
