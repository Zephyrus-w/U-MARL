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
from .parsers import parse_agent_response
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


OMISSION_AGENT_ID = "omission"
OMISSION_ROLE = AGENT_SPEC_BY_ID[OMISSION_AGENT_ID]["config_role"]
OMISSION_RERUN_MODE = "rerun_omission_only"


def _load_source_rows(input_path: str) -> List[Dict[str, Any]]:
    if input_path.endswith(".jsonl"):
        rows = load_jsonl_rows(input_path)
    else:
        rows = load_input_data(input_path)
    if not rows:
        raise ValueError("Input dataset is empty.")
    if not all(isinstance(row, dict) for row in rows):
        raise ValueError(f"Input must contain JSON objects only: {input_path}")
    if not all(isinstance((row.get("primary") or {}).get("agent_outputs"), dict) for row in rows):
        raise ValueError(
            "The omission-only rerun expects an existing QE pipeline output file with `primary.agent_outputs`."
        )
    return rows


def _make_cleared_final_state(existing_final: Dict[str, Any] | None) -> Dict[str, Any]:
    existing_final = existing_final or {}
    return {
        "status": "pending_primary",
        "aggregator_mode": str(existing_final.get("aggregator_mode", "") or "direct"),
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


def _prepare_fresh_rerun_row(sample: Dict[str, Any], sample_id: str, sample_index: int) -> Dict[str, Any]:
    row = copy.deepcopy(sample)
    row["sample_id"] = sample_id
    row["sample_index"] = sample_index
    ensure_row_schema(row)

    primary = row["primary"]
    primary["agent_outputs"][OMISSION_AGENT_ID] = make_empty_agent_output(OMISSION_AGENT_ID)
    primary["complete"] = False
    primary["all_agents_valid"] = False
    primary["sure_spans"] = []
    primary["validated_findings"] = ""

    row["final"] = _make_cleared_final_state(row.get("final") or {})
    row["record_completed"] = False
    row["last_updated_at"] = ""
    refresh_final_summary(row)
    return row


def initialize_rows_for_omission_rerun(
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
            row = _prepare_fresh_rerun_row(sample, sample_id, idx)
            prepared_indices.append(idx)
        all_rows.append(row)
    return all_rows, prepared_indices


def _reset_row_for_omission_retry(row: Dict[str, Any]) -> None:
    primary = row["primary"]
    primary["agent_outputs"][OMISSION_AGENT_ID] = make_empty_agent_output(OMISSION_AGENT_ID)
    primary["complete"] = False
    primary["all_agents_valid"] = False
    primary["sure_spans"] = []
    primary["validated_findings"] = ""

    row["final"] = _make_cleared_final_state(row.get("final") or {})
    row["record_completed"] = False
    row["last_updated_at"] = ""
    refresh_final_summary(row)


def _reopen_invalid_omission_rows(rows: Sequence[Dict[str, Any]]) -> List[int]:
    reopened_indices: List[int] = []
    for idx, row in enumerate(rows):
        final = row.get("final") or {}
        if str(final.get("status", "") or "") != "invalid_primary":
            continue
        omission_output = (((row.get("primary") or {}).get("agent_outputs") or {}).get(OMISSION_AGENT_ID, {}) or {})
        if bool(omission_output.get("is_valid")):
            continue
        if not agent_output_is_final(omission_output):
            continue
        _reset_row_for_omission_retry(row)
        reopened_indices.append(idx)
    return reopened_indices


def _run_single_omission_stage(
    args: Any,
    template: str,
    rows: List[Dict[str, Any]],
    backend: RayVLLMContext,
    checkpoint_path: str,
    trace_path: str,
    stage_timings: Dict[str, float],
) -> None:
    spec = AGENT_SPEC_BY_ID[OMISSION_AGENT_ID]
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
                (((row.get("primary") or {}).get("agent_outputs") or {}).get(OMISSION_AGENT_ID, {}) or {})
            )
        ]
        if not retry_indices:
            break

        round_idx += 1
        indexed_prompts = [(idx, _render_base_prompt(template, rows[idx])) for idx in retry_indices]
        outputs, elapsed = backend.run_generation_stage(
            stage_name=f"primary.{OMISSION_AGENT_ID}.round_{round_idx}",
            indexed_user_prompts=indexed_prompts,
            system_prompt=SYSTEM_PROMPT,
            batch_size=args.batch_size,
            thinking=args.thinking,
        )
        stage_timings[f"primary.{OMISSION_AGENT_ID}"] = (
            stage_timings.get(f"primary.{OMISSION_AGENT_ID}", 0.0) + elapsed
        )
        updated_indices: Set[int] = set()
        for idx in retry_indices:
            raw_response = outputs.get(idx, "")
            parsed = parse_agent_response(
                agent_id=OMISSION_AGENT_ID,
                raw_response=raw_response,
                thinking=args.thinking,
            )
            parsed = _invalidate_primary_result_for_placeholder(
                agent_id=OMISSION_AGENT_ID,
                row=rows[idx],
                parsed=parsed,
            )
            agent_output = rows[idx]["primary"]["agent_outputs"][OMISSION_AGENT_ID]
            previous_attempt = int(agent_output.get("attempt_count", 0))
            try:
                max_attempt_count = max(
                    MAX_PARSE_ATTEMPTS,
                    int(agent_output.get("max_attempt_count", MAX_PARSE_ATTEMPTS)),
                )
            except Exception:
                max_attempt_count = MAX_PARSE_ATTEMPTS
            rows[idx]["primary"]["agent_outputs"][OMISSION_AGENT_ID] = {
                "agent_id": OMISSION_AGENT_ID,
                "role_name": spec["role_name"],
                "attempt_count": previous_attempt + 1,
                "max_attempt_count": max_attempt_count,
                "raw_response": parsed.raw_response,
                "final_response": parsed.final_response,
                "has_think_tag": parsed.has_think_tag,
                "is_valid": parsed.is_valid,
                "parse_errors": parsed.parse_errors,
                "sure_items": parsed.sure_items,
                "unsure_items": parsed.unsure_items,
                "sure_mt_spans": parsed.sure_mt_spans,
                "validated_lines": parsed.validated_lines,
                "has_unsure": parsed.has_unsure,
            }
            refresh_final_summary(rows[idx])
            updated_indices.add(idx)
        persist_updated_rows(
            checkpoint_path=checkpoint_path,
            trace_path=trace_path,
            all_rows=rows,
            updated_indices=sorted(updated_indices),
            stage=f"primary.{OMISSION_AGENT_ID}",
            message=f"round={round_idx}",
        )


def _has_pending_omission_work(rows: Sequence[Dict[str, Any]]) -> bool:
    return any(
        (
            not bool(row.get("record_completed"))
            or str((row.get("final") or {}).get("status", "") or "") == "pending_primary"
        )
        and not agent_output_is_final(
            (((row.get("primary") or {}).get("agent_outputs") or {}).get(OMISSION_AGENT_ID, {}) or {})
        )
        for row in rows
    )


def _write_omission_rerun_state(
    *,
    state_path: str,
    source_output_path: str,
    output_path: str,
    checkpoint_path: str,
    trace_path: str,
    metrics_path: str,
    omission_prompt_path: str,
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
        "mode": OMISSION_RERUN_MODE,
        "resume": resume,
        "source_output_path": source_output_path,
        "input_path": source_output_path,
        "output_path": output_path,
        "checkpoint_path": checkpoint_path,
        "trace_path": trace_path,
        "advanced_batch_state_path": derive_advanced_batch_state_path(output_path),
        "metrics_path": metrics_path,
        "omission_prompt_path": omission_prompt_path,
        "model_path": model_path,
        "summary": summarize_rows(rows),
    }
    save_json(state_path, payload)


def run_omission_rerun(args: Any) -> Dict[str, Any]:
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

    rows, prepared_indices = initialize_rows_for_omission_rerun(
        input_data=input_data,
        output_path=args.output_path,
        checkpoint_path=checkpoint_path,
        resume=args.resume,
    )
    reopened_invalid_indices = _reopen_invalid_omission_rows(rows) if args.resume else []

    print("============================================================")
    print("[run-config]")
    print(
        f"source_output_path={args.input_path}\n"
        f"model_path={args.model_path}\n"
        f"output_path={args.output_path}\n"
        f"checkpoint_path={checkpoint_path}\n"
        f"trace_path={trace_path}\n"
        f"state_path={state_path}\n"
        f"metrics_path={metrics_path}\n"
        f"omission_prompt_path={args.omission_prompt_path}"
    )
    print(
        f"mode={OMISSION_RERUN_MODE} resume={args.resume} "
        f"max_samples={args.max_samples} prepared_rows={len(prepared_indices)} "
        f"reopened_invalid_rows={len(reopened_invalid_indices)}"
    )
    print(
        f"num_workers={args.num_workers} batch_size={args.batch_size} "
        f"max_length={args.max_length} thinking={args.thinking} "
        f"temperature={args.temperature} top_p={args.top_p}"
    )
    print("============================================================")
    _print_summary("before", rows)

    if prepared_indices or reopened_invalid_indices:
        rewrite_latest_output(args.output_path, rows)

    if prepared_indices:
        persist_updated_rows(
            checkpoint_path=checkpoint_path,
            trace_path=trace_path,
            all_rows=rows,
            updated_indices=prepared_indices,
            stage="prepare.reset_omission",
            message="seeded_from_source_output_and_cleared_omission_and_final",
        )

    if reopened_invalid_indices:
        persist_updated_rows(
            checkpoint_path=checkpoint_path,
            trace_path=trace_path,
            all_rows=rows,
            updated_indices=reopened_invalid_indices,
            stage="prepare.reopen_invalid_omission",
            message="reopened_invalid_omission_rows_for_retry",
        )

    role_to_template = load_prompt_templates(args.prompt_config_path)
    role_to_template[OMISSION_ROLE] = load_prompt_template(args.omission_prompt_path)
    omission_template = role_to_template[OMISSION_ROLE]

    stage_timings: Dict[str, float] = {}
    if _has_pending_omission_work(rows):
        with RayVLLMContext(args) as backend:
            _run_single_omission_stage(
                args=args,
                template=omission_template,
                rows=rows,
                backend=backend,
                checkpoint_path=checkpoint_path,
                trace_path=trace_path,
                stage_timings=stage_timings,
            )
    else:
        print("[local] no pending omission work.")

    for row in rows:
        refresh_final_summary(row)

    rewrite_latest_output(args.output_path, rows)
    metrics_payload = build_metrics_payload(args.output_path, rows)
    metrics_payload["timing_sec"] = stage_timings
    metrics_payload["mode"] = OMISSION_RERUN_MODE
    metrics_payload["source_output_path"] = args.input_path
    metrics_payload["omission_prompt_path"] = args.omission_prompt_path
    save_json(metrics_path, metrics_payload)

    run_finished_at = utcnow_iso()
    _write_omission_rerun_state(
        state_path=state_path,
        source_output_path=args.input_path,
        output_path=args.output_path,
        checkpoint_path=checkpoint_path,
        trace_path=trace_path,
        metrics_path=metrics_path,
        omission_prompt_path=args.omission_prompt_path,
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
