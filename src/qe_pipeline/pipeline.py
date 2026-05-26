from __future__ import annotations

import os
import time
from typing import Any, Dict, List, Sequence, Set, Tuple

try:
    from tqdm import tqdm
except Exception:
    tqdm = None

from .advanced_api import build_advanced_client, call_advanced_model, resolve_advanced_api_config
from .advanced_batch_api import mark_batch_state_consumed, run_or_resume_batch_job
from .common import (
    derive_advanced_batch_error_path,
    derive_advanced_batch_input_path,
    derive_advanced_batch_output_path,
    derive_advanced_batch_state_path,
    derive_checkpoint_path,
    derive_metrics_path,
    derive_state_path,
    derive_trace_path,
    load_input_data,
    load_json_if_exists,
    save_json,
    str2bool,
    utcnow_iso,
    unique_keep_order,
)
from .constants import (
    AGENT_SPECS,
    DEFAULT_ADVANCED_PROMPT_PATH,
    DEFAULT_PROMPT_CONFIG_PATH,
    DEFAULT_QUERYLESS_PROMPT_PATH,
    FILTER_ROLE,
    MAX_PARSE_ATTEMPTS,
    MODE_INCLUDE_API,
    MODE_NO_API,
    MODE_ONLY_API,
    SYSTEM_PROMPT,
)
from .inference import RayVLLMContext
from .lookup import LookupCache, build_lookup_detail, choose_item_hit_bucket, format_lookup_evidence
from .parsers import (
    build_unsure_item_xml,
    parse_advanced_response,
    parse_agent_response,
    parse_filter_response,
    parse_queryless_response,
)
from .prompts import load_prompt_template, load_prompt_templates, render_prompt
from .span_validation import validate_primary_agent_mt_spans
from .workspace import (
    agent_output_is_final,
    build_metrics_payload,
    collect_pending_api_items,
    ensure_search_items_initialized,
    extend_invalid_primary_attempt_budget,
    filter_state_is_final,
    initialize_rows,
    judger_state_is_final,
    local_non_api_flow_is_complete,
    make_empty_advanced_state,
    make_empty_filter_state,
    make_empty_judger_state,
    make_empty_resolution,
    persist_updated_rows,
    refresh_final_summary,
    refresh_search_summary,
    rewrite_latest_output,
    summarize_rows,
    update_rows_after_item_changes,
    write_state,
)


def _remove_if_exists(path: str) -> None:
    if path and os.path.exists(path):
        os.remove(path)


def _render_base_prompt(template: str, row: Dict[str, Any]) -> str:
    return render_prompt(
        template,
        {
            "src_sentence": str(row.get("src", "") or ""),
            "mt_sentence": str(row.get("mt", "") or ""),
            "src": str(row.get("src", "") or ""),
            "mt": str(row.get("mt", "") or ""),
            "validated_findings": str(((row.get("primary") or {}).get("validated_findings", "")) or ""),
            "unsure_items": "",
            "lookup_evidence": "",
            "external_llm_responses": "",
        },
    )


def _invalidate_primary_result_for_strict_span_grounding(agent_id: str, row: Dict[str, Any], parsed: Any) -> Any:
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
    parsed.parse_errors = unique_keep_order(
        list(parsed.parse_errors or []) + [str(error.get("parse_error", "") or "") for error in span_errors]
    )
    setattr(parsed, "span_grounding_errors", [dict(error) for error in span_errors])
    parsed.sure_items = []
    parsed.unsure_items = []
    parsed.sure_mt_spans = []
    parsed.validated_lines = []
    parsed.has_unsure = False
    return parsed


def _item_builder(row: Dict[str, Any], base_item: Dict[str, Any], existing_item: Dict[str, Any], lookup_cache: LookupCache) -> Dict[str, Any]:
    error_src = str(base_item.get("error_src", "") or "")
    error_mt = str(base_item.get("error_mt", "") or "")
    src_lookup = build_lookup_detail(lookup_cache, error_src)
    mt_lookup = build_lookup_detail(lookup_cache, error_mt)
    bucket = choose_item_hit_bucket(src_lookup, mt_lookup)
    any_hit = bucket != "none"
    metrics = dict((existing_item.get("metrics") or {})) if isinstance(existing_item, dict) else {}
    if "original_unsure_span_word_level" not in metrics:
        from build_direct_aggregator_metrics import compute_unsure_subset_metrics_per_sample

        metrics["original_unsure_span_word_level"] = compute_unsure_subset_metrics_per_sample(
            sample=row,
            spans=[error_mt],
        )

    filter_agent = dict((existing_item.get("filter_agent") or {})) if isinstance(existing_item, dict) else {}
    if not filter_agent:
        filter_agent = make_empty_filter_state(asked=any_hit)
    filter_agent["asked"] = any_hit

    judger = dict((existing_item.get("judger") or {})) if isinstance(existing_item, dict) else {}
    if not judger:
        judger = make_empty_judger_state()

    advanced = dict((existing_item.get("advanced") or {})) if isinstance(existing_item, dict) else {}
    if not advanced:
        advanced = make_empty_advanced_state()

    routing = dict((existing_item.get("routing") or {})) if isinstance(existing_item, dict) else {}
    if not any_hit:
        routing = {"branch": "advanced", "reason": "no_lookup_hit"}
        filter_agent["is_valid"] = True
        filter_agent["decision"] = "SKIPPED_NO_LOOKUP_HIT"
        filter_agent["parse_errors"] = []
        filter_agent["final_response"] = ""
        filter_agent["raw_response"] = ""
    resolution = dict((existing_item.get("resolution") or {})) if isinstance(existing_item, dict) else {}
    if not resolution:
        resolution = make_empty_resolution()

    return {
        "item_id": str(base_item["item_id"]),
        "sample_id": row["sample_id"],
        "sample_index": row["sample_index"],
        "agent_id": str(base_item["agent_id"]),
        "agent_name": str(base_item["agent_name"]),
        "agent_tag": str(base_item["agent_tag"]),
        "local_item_index": int(base_item["local_item_index"]),
        "error_src": error_src,
        "error_mt": error_mt,
        "reason": str(base_item.get("reason", "") or ""),
        "lookup": {
            "item_hit_bucket": bucket,
            "any_hit": any_hit,
            "error_src": src_lookup,
            "error_mt": mt_lookup,
        },
        "lookup_evidence": format_lookup_evidence(src_lookup, mt_lookup),
        "filter_agent": filter_agent,
        "routing": routing,
        "judger": judger,
        "advanced": advanced,
        "resolution": resolution,
        "metrics": metrics,
    }


def _apply_routing_for_row(row: Dict[str, Any]) -> None:
    for item in (row.get("search") or {}).get("items") or []:
        lookup = item.get("lookup") or {}
        filter_agent = item.get("filter_agent") or {}
        if not bool(lookup.get("any_hit")):
            item["routing"] = {"branch": "advanced", "reason": "no_lookup_hit"}
        elif bool(filter_agent.get("is_valid")) and str(filter_agent.get("decision", "") or "") == "USEFUL":
            item["routing"] = {"branch": "judger", "reason": "filter_useful"}
        elif bool(filter_agent.get("is_valid")) and str(filter_agent.get("decision", "") or "") == "USELESS":
            item["routing"] = {"branch": "advanced", "reason": "filter_useless"}
        elif filter_state_is_final(item):
            item["routing"] = {"branch": "advanced", "reason": "filter_invalid"}
    refresh_search_summary(row)
    refresh_final_summary(row)


def _print_summary(label: str, rows: Sequence[Dict[str, Any]]) -> None:
    summary = summarize_rows(rows)
    print(
        f"[{label}] samples_total={summary['sample_count']} "
        f"samples_completed={summary['record_completed_count']} "
        f"samples_pending={summary['pending_sample_count']} "
        f"next_pending_stage={summary['next_pending_stage']}"
    )
    print(f"[{label}] final_status_counts={summary['final_status_counts']}")
    print(
        f"[{label}] primary_complete={summary['primary_complete_count']} "
        f"primary_valid={summary['primary_valid_count']} "
        f"search_initialized={summary['search_initialized_count']} "
        f"search_complete={summary['search_complete_count']}"
    )
    print(
        f"[{label}] unsure_items={summary['total_unsure_item_count']} "
        f"resolved_keep={summary['resolved_keep_item_count']} "
        f"resolved_drop={summary['resolved_drop_item_count']} "
        f"unresolved_items={summary['unresolved_item_count']}"
    )


def _record_advanced_result(
    item: Dict[str, Any],
    raw_response: str,
    error_message: str,
    latency_sec: float,
) -> Any:
    parsed = parse_advanced_response(raw_response)
    previous_attempt = int((item.get("advanced") or {}).get("attempt_count", 0))
    item["advanced"] = {
        "attempt_count": previous_attempt + 1,
        "raw_response": raw_response,
        "final_response": parsed.final_response,
        "error_message": error_message,
        "is_valid": parsed.is_valid,
        "strict_valid": parsed.strict_valid,
        "parse_mode": parsed.parse_mode,
        "parse_errors": parsed.parse_errors,
        "decision": parsed.decision,
        "latency_sec": float(latency_sec),
    }
    return parsed


def _consume_existing_batch_state_if_needed(batch_state_path: str) -> None:
    existing_batch_state = load_json_if_exists(batch_state_path) or {}
    if existing_batch_state and not str(existing_batch_state.get("consumed_at", "") or ""):
        mark_batch_state_consumed(batch_state_path=batch_state_path, state=existing_batch_state)
        print(
            "[advanced] advanced_batch_api=false; marked existing batch state as consumed "
            f"so regular API mode can proceed independently. state_path={batch_state_path}"
        )


def _run_primary_stage(
    args: Any,
    role_to_template: Dict[str, str],
    rows: List[Dict[str, Any]],
    backend: RayVLLMContext,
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
            indexed_prompts = [(idx, _render_base_prompt(template, rows[idx])) for idx in retry_indices]
            def handle_batch_outputs(batch_outputs: Dict[int, str], batch_meta: Dict[str, int]) -> None:
                updated_indices: Set[int] = set()
                for idx, raw_response in batch_outputs.items():
                    parsed = parse_agent_response(
                        agent_id=agent_id,
                        raw_response=raw_response,
                        thinking=args.thinking,
                        parser_profile=getattr(args, "parser_profile", "default"),
                    )
                    parsed = _invalidate_primary_result_for_strict_span_grounding(agent_id=agent_id, row=rows[idx], parsed=parsed)
                    agent_output = rows[idx]["primary"]["agent_outputs"][agent_id]
                    previous_attempt = int(agent_output.get("attempt_count", 0))
                    try:
                        max_attempt_count = max(1, int(agent_output.get("max_attempt_count", MAX_PARSE_ATTEMPTS)))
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
                        "span_grounding_errors": list(getattr(parsed, "span_grounding_errors", []) or []),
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


def _initialize_search_stage(
    rows: List[Dict[str, Any]],
    checkpoint_path: str,
    trace_path: str,
) -> None:
    lookup_cache = LookupCache()
    updated_indices: Set[int] = set()
    for row in rows:
        changed = ensure_search_items_initialized(
            row,
            item_builder=lambda row=row, base_item=None, existing_item=None: _item_builder(
                row=row,
                base_item=base_item,
                existing_item=existing_item,
                lookup_cache=lookup_cache,
            ),
        )
        if changed:
            updated_indices.add(int(row["sample_index"]))
    if updated_indices:
        persist_updated_rows(
            checkpoint_path=checkpoint_path,
            trace_path=trace_path,
            all_rows=rows,
            updated_indices=sorted(updated_indices),
            stage="search.initialize",
            message="initialized_search_items",
        )


def _run_filter_stage(
    args: Any,
    filter_template: str,
    rows: List[Dict[str, Any]],
    backend: RayVLLMContext,
    checkpoint_path: str,
    trace_path: str,
    stage_timings: Dict[str, float],
) -> None:
    round_idx = 0
    while True:
        prompt_map: Dict[int, Tuple[int, Dict[str, Any]]] = {}
        indexed_prompts: List[Tuple[int, str]] = []
        prompt_idx = 0
        for sample_index, row in enumerate(rows):
            for item in ((row.get("search") or {}).get("items") or []):
                if not bool((item.get("lookup") or {}).get("any_hit")) or filter_state_is_final(item):
                    continue
                indexed_prompts.append(
                    (
                        prompt_idx,
                        render_prompt(
                            filter_template,
                            {
                                "src_sentence": str(row.get("src", "") or ""),
                                "mt_sentence": str(row.get("mt", "") or ""),
                                "potential_error": build_unsure_item_xml(
                                    str(item.get("agent_tag", "") or ""),
                                    str(item.get("error_src", "") or ""),
                                    str(item.get("error_mt", "") or ""),
                                    str(item.get("reason", "") or ""),
                                ),
                                "lookup_evidence": str(item.get("lookup_evidence", "") or ""),
                            },
                        ),
                    )
                )
                prompt_map[prompt_idx] = (sample_index, item)
                prompt_idx += 1
        if not indexed_prompts:
            break

        round_idx += 1
        outputs, elapsed = backend.run_generation_stage(
            stage_name=f"filter.round_{round_idx}",
            indexed_user_prompts=indexed_prompts,
            system_prompt=SYSTEM_PROMPT,
            batch_size=args.batch_size,
            thinking=args.thinking,
        )
        stage_timings["filter"] = stage_timings.get("filter", 0.0) + elapsed
        changed_sample_indices: Set[int] = set()
        for prompt_id, (sample_index, item) in prompt_map.items():
            raw_response = outputs.get(prompt_id, "")
            parsed = parse_filter_response(raw_response, args.thinking)
            previous_attempt = int((item.get("filter_agent") or {}).get("attempt_count", 0))
            item["filter_agent"] = {
                "asked": True,
                "attempt_count": previous_attempt + 1,
                "raw_response": parsed.raw_response,
                "final_response": parsed.final_response,
                "has_think_tag": parsed.has_think_tag,
                "is_valid": parsed.is_valid,
                "parse_errors": parsed.parse_errors,
                "decision": parsed.decision,
            }
            changed_sample_indices.add(sample_index)
        for sample_index in changed_sample_indices:
            _apply_routing_for_row(rows[sample_index])
        persist_updated_rows(
            checkpoint_path=checkpoint_path,
            trace_path=trace_path,
            all_rows=rows,
            updated_indices=sorted(changed_sample_indices),
            stage="filter",
            message=f"round={round_idx}",
        )

    final_changed_indices: Set[int] = set()
    for sample_index, row in enumerate(rows):
        before = str((row.get("final") or {}).get("status", ""))
        _apply_routing_for_row(row)
        after = str((row.get("final") or {}).get("status", ""))
        if before != after:
            final_changed_indices.add(sample_index)
    if final_changed_indices:
        persist_updated_rows(
            checkpoint_path=checkpoint_path,
            trace_path=trace_path,
            all_rows=rows,
            updated_indices=sorted(final_changed_indices),
            stage="filter.route_finalize",
            message="applied_filter_routing",
        )


def _run_queryless_stage(
    args: Any,
    queryless_template: str,
    rows: List[Dict[str, Any]],
    backend: RayVLLMContext,
    checkpoint_path: str,
    trace_path: str,
    stage_timings: Dict[str, float],
) -> None:
    round_idx = 0
    while True:
        prompt_map: Dict[int, Tuple[int, Dict[str, Any]]] = {}
        indexed_prompts: List[Tuple[int, str]] = []
        prompt_idx = 0
        for sample_index, row in enumerate(rows):
            for item in ((row.get("search") or {}).get("items") or []):
                if str(((item.get("routing") or {}).get("branch") or "")) != "judger":
                    continue
                if judger_state_is_final(item):
                    continue
                indexed_prompts.append(
                    (
                        prompt_idx,
                        render_prompt(
                            queryless_template,
                            {
                                "src_sentence": str(row.get("src", "") or ""),
                                "mt_sentence": str(row.get("mt", "") or ""),
                                "unsure_item": build_unsure_item_xml(
                                    str(item.get("agent_tag", "") or ""),
                                    str(item.get("error_src", "") or ""),
                                    str(item.get("error_mt", "") or ""),
                                    str(item.get("reason", "") or ""),
                                ),
                                "lookup_evidence": str(item.get("lookup_evidence", "") or ""),
                            },
                        ),
                    )
                )
                prompt_map[prompt_idx] = (sample_index, item)
                prompt_idx += 1
        if not indexed_prompts:
            break

        round_idx += 1
        outputs, elapsed = backend.run_generation_stage(
            stage_name=f"judger.round_{round_idx}",
            indexed_user_prompts=indexed_prompts,
            system_prompt=SYSTEM_PROMPT,
            batch_size=args.batch_size,
            thinking=args.thinking,
        )
        stage_timings["judger"] = stage_timings.get("judger", 0.0) + elapsed
        changed_sample_indices: Set[int] = set()
        for prompt_id, (sample_index, item) in prompt_map.items():
            raw_response = outputs.get(prompt_id, "")
            parsed = parse_queryless_response(raw_response, args.thinking)
            previous_attempt = int((item.get("judger") or {}).get("attempt_count", 0))
            item["judger"] = {
                "attempt_count": previous_attempt + 1,
                "raw_response": parsed.raw_response,
                "final_response": parsed.final_response,
                "has_think_tag": parsed.has_think_tag,
                "is_valid": parsed.is_valid,
                "parse_tier": parsed.parse_tier,
                "parse_errors": parsed.parse_errors,
                "strict_xml_valid": parsed.strict_xml_valid,
                "strict_xml_errors": parsed.strict_xml_errors,
                "tolerant_valid": parsed.tolerant_valid,
                "tolerant_errors": parsed.tolerant_errors,
                "evidence_useful": parsed.evidence_useful,
                "decision": parsed.decision,
            }
            changed_sample_indices.add(sample_index)
        update_rows_after_item_changes(rows, changed_sample_indices)
        persist_updated_rows(
            checkpoint_path=checkpoint_path,
            trace_path=trace_path,
            all_rows=rows,
            updated_indices=sorted(changed_sample_indices),
            stage="judger",
            message=f"round={round_idx}",
        )


def _run_advanced_stage(
    args: Any,
    advanced_template: str,
    rows: List[Dict[str, Any]],
    checkpoint_path: str,
    trace_path: str,
    stage_timings: Dict[str, float],
) -> Dict[str, Any]:
    advanced_config = resolve_advanced_api_config(args)
    pending_items = collect_pending_api_items(rows)
    if not pending_items:
        return advanced_config.public_dict()

    client = build_advanced_client(advanced_config)
    if client is None:
        print(
            "[advanced] pending_api items exist, but the advanced client is not configured yet. "
            "Please fill ADVANCED_API_KEY in run_qe_pipeline.sh or pass --advanced_api_key."
        )
        return advanced_config.public_dict()

    request_entries: List[Dict[str, str]] = []
    for item in pending_items:
        sample_index = int(item["sample_index"])
        row = rows[sample_index]
        request_entries.append(
            {
                "custom_id": str(item.get("item_id", "") or ""),
                "prompt": render_prompt(
                    advanced_template,
                    {
                        "src_sentence": str(row.get("src", "") or ""),
                        "mt_sentence": str(row.get("mt", "") or ""),
                        "unsure_item": build_unsure_item_xml(
                            str(item.get("agent_tag", "") or ""),
                            str(item.get("error_src", "") or ""),
                            str(item.get("error_mt", "") or ""),
                            str(item.get("reason", "") or ""),
                        ),
                    },
                ),
            }
        )

    print(
        f"[advanced] pending_items={len(pending_items)} "
        f"transport={'batch_api' if advanced_config.use_batch_api else 'regular_api'}"
    )

    batch_state_path = derive_advanced_batch_state_path(args.output_path)

    if advanced_config.use_batch_api:
        batch_input_path = derive_advanced_batch_input_path(args.output_path)
        batch_output_path = derive_advanced_batch_output_path(args.output_path)
        batch_error_path = derive_advanced_batch_error_path(args.output_path)

        t0 = time.perf_counter()
        batch_state = run_or_resume_batch_job(
            client=client,
            config=advanced_config,
            batch_state_path=batch_state_path,
            batch_input_path=batch_input_path,
            batch_output_path=batch_output_path,
            batch_error_path=batch_error_path,
            request_entries=request_entries,
        )
        stage_timings["advanced"] = stage_timings.get("advanced", 0.0) + (time.perf_counter() - t0)

        batch_status = str(batch_state.get("status", "") or "")
        if batch_status != "completed":
            print(
                f"[advanced-batch] batch_id={batch_state.get('batch_id')} status={batch_status}; "
                "pending_api items are kept for the next resume run."
            )
            if batch_status in {"failed", "expired", "cancelled"}:
                mark_batch_state_consumed(batch_state_path=batch_state_path, state=batch_state)
            return advanced_config.public_dict()

        response_map = batch_state.get("response_map") or {}
        changed_sample_indices: Set[int] = set()
        for call_idx, item in enumerate(pending_items, start=1):
            sample_index = int(item["sample_index"])
            batch_result = response_map.get(str(item.get("item_id", "") or "")) or {}
            raw_response = str(batch_result.get("raw_response", "") or "")
            error_message = str(batch_result.get("error_message", "") or "")
            if not raw_response and error_message:
                raw_response = f"ERROR: batch API call failed: {error_message}"
            parsed = _record_advanced_result(
                item=item,
                raw_response=raw_response,
                error_message=error_message,
                latency_sec=0.0,
            )
            changed_sample_indices.add(sample_index)
            update_rows_after_item_changes(rows, {sample_index})
            if args.advanced_save_every > 0 and call_idx % args.advanced_save_every == 0:
                persist_updated_rows(
                    checkpoint_path=checkpoint_path,
                    trace_path=trace_path,
                    all_rows=rows,
                    updated_indices=sorted(changed_sample_indices),
                    stage="advanced",
                    message=f"calls={call_idx}",
                )
                changed_sample_indices.clear()
            print(
                f"[advanced] item={call_idx}/{len(pending_items)} "
                f"item_id={item.get('item_id')} valid={parsed.is_valid} decision={parsed.decision or 'INVALID'}"
            )

        if changed_sample_indices:
            persist_updated_rows(
                checkpoint_path=checkpoint_path,
                trace_path=trace_path,
                all_rows=rows,
                updated_indices=sorted(changed_sample_indices),
                stage="advanced",
                message="final_flush",
            )
        mark_batch_state_consumed(batch_state_path=batch_state_path, state=batch_state)
        return advanced_config.public_dict()

    _consume_existing_batch_state_if_needed(batch_state_path=batch_state_path)
    show_progress = args.mode == MODE_ONLY_API and tqdm is not None
    if args.mode == MODE_ONLY_API and tqdm is None:
        print("[advanced-api] tqdm is unavailable; falling back to per-item logs.")
    progress_bar = None
    if show_progress:
        progress_bar = tqdm(
            total=len(pending_items),
            desc="advanced-api",
            unit="item",
            dynamic_ncols=True,
            leave=True,
        )

    t0 = time.perf_counter()
    changed_sample_indices: Set[int] = set()
    try:
        for call_idx, (item, request_entry) in enumerate(zip(pending_items, request_entries), start=1):
            sample_index = int(item["sample_index"])
            raw_response = ""
            error_message = ""
            call_started = time.perf_counter()
            try:
                raw_response = call_advanced_model(
                    client=client,
                    config=advanced_config,
                    user_prompt=str(request_entry.get("prompt", "") or ""),
                )
            except Exception as exc:
                error_message = str(exc)
            latency_sec = time.perf_counter() - call_started
            if not raw_response and error_message:
                raw_response = f"ERROR: advanced API call failed: {error_message}"
            parsed = _record_advanced_result(
                item=item,
                raw_response=raw_response,
                error_message=error_message,
                latency_sec=latency_sec,
            )
            changed_sample_indices.add(sample_index)
            update_rows_after_item_changes(rows, {sample_index})
            if args.advanced_save_every > 0 and call_idx % args.advanced_save_every == 0:
                persist_updated_rows(
                    checkpoint_path=checkpoint_path,
                    trace_path=trace_path,
                    all_rows=rows,
                    updated_indices=sorted(changed_sample_indices),
                    stage="advanced",
                    message=f"calls={call_idx}",
                )
                changed_sample_indices.clear()

            if progress_bar is not None:
                progress_bar.set_postfix_str(parsed.decision or "INVALID")
                progress_bar.update(1)
                if error_message:
                    progress_bar.write(
                        f"[advanced-api] item_id={item.get('item_id')} error={error_message}"
                    )
            else:
                print(
                    f"[advanced-api] item={call_idx}/{len(pending_items)} "
                    f"item_id={item.get('item_id')} valid={parsed.is_valid} "
                    f"decision={parsed.decision or 'INVALID'} latency_sec={latency_sec:.2f}"
                )
    finally:
        if progress_bar is not None:
            progress_bar.close()

    stage_timings["advanced"] = stage_timings.get("advanced", 0.0) + (time.perf_counter() - t0)
    if changed_sample_indices:
        persist_updated_rows(
            checkpoint_path=checkpoint_path,
            trace_path=trace_path,
            all_rows=rows,
            updated_indices=sorted(changed_sample_indices),
            stage="advanced",
            message="final_flush",
        )
    return advanced_config.public_dict()


def run_pipeline(args: Any) -> Dict[str, Any]:
    run_started_at = utcnow_iso()
    args.resume = str2bool(getattr(args, "resume", True))
    if not getattr(args, "prompt_config_path", ""):
        args.prompt_config_path = DEFAULT_PROMPT_CONFIG_PATH
    if not getattr(args, "queryless_prompt_path", ""):
        args.queryless_prompt_path = DEFAULT_QUERYLESS_PROMPT_PATH
    if not getattr(args, "advanced_prompt_path", ""):
        args.advanced_prompt_path = DEFAULT_ADVANCED_PROMPT_PATH

    checkpoint_path = getattr(args, "checkpoint_path", "") or derive_checkpoint_path(args.output_path)
    trace_path = getattr(args, "trace_path", "") or derive_trace_path(args.output_path)
    state_path = getattr(args, "state_path", "") or derive_state_path(args.output_path)
    metrics_path = getattr(args, "metrics_path", "") or derive_metrics_path(args.output_path)

    if not args.resume:
        for path in (args.output_path, checkpoint_path, trace_path, state_path, metrics_path):
            _remove_if_exists(path)

    input_data = load_input_data(args.input_path)
    if args.max_samples > 0:
        input_data = input_data[: args.max_samples]
    if not input_data:
        raise ValueError("Input dataset is empty.")

    rows = initialize_rows(
        input_data=input_data,
        output_path=args.output_path,
        checkpoint_path=checkpoint_path,
        resume=args.resume,
    )

    print("============================================================")
    print("[run-config]")
    print(
        f"input_path={args.input_path}\n"
        f"model_path={args.model_path}\n"
        f"output_path={args.output_path}\n"
        f"checkpoint_path={checkpoint_path}\n"
        f"trace_path={trace_path}\n"
        f"state_path={state_path}\n"
        f"metrics_path={metrics_path}"
    )
    print(
        f"mode={args.mode} resume={args.resume} "
        f"ignore_attempt_count={bool(getattr(args, 'ignore_attempt_count', False))} "
        f"max_samples={args.max_samples}"
    )
    print(
        f"num_workers={args.num_workers} batch_size={args.batch_size} "
        f"max_length={args.max_length} thinking={args.thinking} "
        f"temperature={args.temperature} top_p={args.top_p}"
    )
    print("============================================================")
    _print_summary("before", rows)

    stage_timings: Dict[str, float] = {}
    advanced_api_info: Dict[str, Any] = {}

    if args.mode != MODE_ONLY_API:
        local_flow_complete_before_unlock = local_non_api_flow_is_complete(rows)
        if bool(getattr(args, "ignore_attempt_count", False)):
            if local_flow_complete_before_unlock:
                unlocked_indices = extend_invalid_primary_attempt_budget(rows)
                if unlocked_indices:
                    persist_updated_rows(
                        checkpoint_path=checkpoint_path,
                        trace_path=trace_path,
                        all_rows=rows,
                        updated_indices=unlocked_indices,
                        stage="primary.ignore_attempt_count",
                        message=f"extended_retry_budget_by=3 rows={len(unlocked_indices)}",
                    )
                print(
                    "[primary] --ignore_attempt_count enabled after a completed local pass; "
                    f"unlocked_invalid_rows={len(unlocked_indices)}"
                )
            else:
                print(
                    "[primary] --ignore_attempt_count was passed, but local non-API flow is not complete yet; "
                    "ignoring this flag for the current run."
                )

        role_to_template = load_prompt_templates(args.prompt_config_path)
        queryless_template = load_prompt_template(args.queryless_prompt_path)
        filter_template = role_to_template[FILTER_ROLE]

        has_local_pending = any(
            not bool((row.get("primary") or {}).get("complete"))
            or (
                bool((row.get("primary") or {}).get("all_agents_valid"))
                and not bool((row.get("search") or {}).get("initialized"))
            )
            or any(bool((item.get("lookup") or {}).get("any_hit")) and not filter_state_is_final(item) for item in ((row.get("search") or {}).get("items") or []))
            or any(str(((item.get("routing") or {}).get("branch") or "")) == "judger" and not judger_state_is_final(item) for item in ((row.get("search") or {}).get("items") or []))
            for row in rows
        )
        if has_local_pending:
            with RayVLLMContext(args) as backend:
                _run_primary_stage(
                    args=args,
                    role_to_template=role_to_template,
                    rows=rows,
                    backend=backend,
                    checkpoint_path=checkpoint_path,
                    trace_path=trace_path,
                    stage_timings=stage_timings,
                )
                _initialize_search_stage(rows=rows, checkpoint_path=checkpoint_path, trace_path=trace_path)
                _run_filter_stage(
                    args=args,
                    filter_template=filter_template,
                    rows=rows,
                    backend=backend,
                    checkpoint_path=checkpoint_path,
                    trace_path=trace_path,
                    stage_timings=stage_timings,
                )
                _run_queryless_stage(
                    args=args,
                    queryless_template=queryless_template,
                    rows=rows,
                    backend=backend,
                    checkpoint_path=checkpoint_path,
                    trace_path=trace_path,
                    stage_timings=stage_timings,
                )
        else:
            print("[local] no pending primary/search/judger work.")
    else:
        print("[mode] only_api: skipping primary/search/judger stages.")

    if args.mode in {MODE_INCLUDE_API, MODE_ONLY_API}:
        advanced_template = load_prompt_template(args.advanced_prompt_path)
        advanced_api_info = _run_advanced_stage(
            args=args,
            advanced_template=advanced_template,
            rows=rows,
            checkpoint_path=checkpoint_path,
            trace_path=trace_path,
            stage_timings=stage_timings,
        )
    else:
        advanced_api_info = resolve_advanced_api_config(args).public_dict()

    for row in rows:
        refresh_final_summary(row)

    rewrite_latest_output(args.output_path, rows)
    metrics_payload = build_metrics_payload(args.output_path, rows)
    metrics_payload["timing_sec"] = stage_timings
    metrics_payload["mode"] = args.mode
    metrics_payload["advanced_api"] = advanced_api_info
    save_json(metrics_path, metrics_payload)

    run_finished_at = utcnow_iso()
    write_state(
        state_path=state_path,
        output_path=args.output_path,
        checkpoint_path=checkpoint_path,
        trace_path=trace_path,
        metrics_path=metrics_path,
        input_path=args.input_path,
        mode=args.mode,
        resume=args.resume,
        run_started_at=run_started_at,
        run_finished_at=run_finished_at,
        advanced_api_info=advanced_api_info,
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
