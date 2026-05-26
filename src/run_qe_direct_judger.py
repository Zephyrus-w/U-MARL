#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import copy
import os
import re
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from build_direct_aggregator_metrics import (
    _sort_and_dedup_spans,
    compute_unsure_subset_metrics_per_sample,
    compute_word_metrics_dataset,
    compute_word_metrics_per_sample,
)
from qe_pipeline.common import (
    append_jsonl,
    derive_checkpoint_path,
    derive_metrics_path,
    derive_state_path,
    derive_trace_path,
    load_latest_jsonl_map,
    save_json,
    save_jsonl,
    str2bool,
    utcnow_iso,
)
from qe_pipeline.constants import SYSTEM_PROMPT
from qe_pipeline.parsers import build_unsure_item_xml, extract_final_answer
from qe_pipeline.prompts import load_prompt_template, render_prompt
from qe_pipeline.workspace import (
    extract_primary_unsure_items,
    get_primary_required_agent_ids,
    refresh_primary_summary,
    set_primary_required_agent_ids,
)


VALID_DECISIONS = ("RESOLVED_KEEP", "RESOLVED_DROP")
DECISION_PATTERN = r"NOT\s+AN\s+ERROR|RESOLVED_KEEP|RESOLVED_DROP|ERROR"
MAX_INFERENCE_ATTEMPTS = 3

STRICT_DECISION_RE = re.compile(
    rf"^\s*<decision>\s*({DECISION_PATTERN})\s*</decision>\s*$",
    re.IGNORECASE | re.DOTALL,
)
TAG_DECISION_RE = re.compile(
    rf"<decision>\s*({DECISION_PATTERN})\s*(?:</decision>)?",
    re.IGNORECASE | re.DOTALL,
)
FREE_DECISION_RE = re.compile(DECISION_PATTERN, re.IGNORECASE)

DEFAULT_PROMPT_PATH = str(Path(__file__).resolve().parent.parent / "prompts" / "direct_judge.txt")


@dataclass
class DirectJudgeParseResult:
    raw_response: str
    final_response: str
    has_think_tag: bool
    is_valid: bool
    parse_tier: str
    parse_errors: List[str]
    decision: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a direct judger on all factual/term/loanword unsure items and rebuild final QE metrics."
    )
    parser.add_argument("--source_output_path", type=str, required=True)
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--prompt_path", type=str, default=DEFAULT_PROMPT_PATH)
    parser.add_argument("--output_path", type=str, required=True)
    parser.add_argument("--checkpoint_path", type=str, default="")
    parser.add_argument("--trace_path", type=str, default="")
    parser.add_argument("--state_path", type=str, default="")
    parser.add_argument("--metrics_path", type=str, default="")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--max_length", type=int, default=16384)
    parser.add_argument(
        "--max_model_len",
        type=int,
        default=0,
        help="vLLM context length for prompt + generation. 0 keeps the legacy max_length + 1024 behavior.",
    )
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.9)
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--top_p", type=float, default=0.8)
    parser.add_argument("--thinking", type=str, choices=["yes", "no"], default="yes")
    parser.add_argument(
        "--max_attempts",
        type=int,
        default=0,
        help="Override per-item direct-judger retry budget. 0 keeps the pipeline default.",
    )
    parser.add_argument(
        "--primary_agent_ids",
        type=str,
        default="",
        help="Comma-separated primary agent ids to require before direct judging. Empty means use row metadata or all agents.",
    )
    parser.add_argument("--max_samples", type=int, default=0)
    parser.add_argument(
        "--max_items",
        type=int,
        default=0,
        help="Optional per-run cap on pending unsure items sent to 14B. 0 means no cap.",
    )
    parser.add_argument("--resume", type=str, default="true")
    parser.add_argument("--ray_address", type=str, default="")
    parser.add_argument(
        "--include_unsure_reason",
        type=str,
        default="true",
        help="Whether to include <reason> inside direct-judger unsure_item prompts.",
    )
    parser.add_argument(
        "--ignore_attempt_count",
        action="store_true",
        help="After one full direct-judger pass has completed, unlock invalid direct-judger items for up to 3 more retries.",
    )
    return parser.parse_args()


def parse_primary_agent_ids(raw: str) -> List[str]:
    if not raw:
        return []
    valid = {"omission", "grammatical", "factual", "term", "loanword"}
    agent_ids = [part.strip() for part in raw.split(",") if part.strip()]
    unknown = [agent_id for agent_id in agent_ids if agent_id not in valid]
    if unknown:
        raise ValueError(f"Unknown primary agent ids: {unknown}. Valid ids: {sorted(valid)}")
    ordered = [agent_id for agent_id in ("omission", "grammatical", "factual", "term", "loanword") if agent_id in set(agent_ids)]
    if not ordered:
        raise ValueError("--primary_agent_ids did not contain any valid agent id.")
    return ordered


def remove_if_exists(path: str) -> None:
    if path and os.path.exists(path):
        os.remove(path)


def load_rows_with_checkpoint(path: str) -> List[Dict[str, Any]]:
    candidate_paths = [path]
    checkpoint_path = derive_checkpoint_path(path)
    if checkpoint_path != path:
        candidate_paths.append(checkpoint_path)
    latest = load_latest_jsonl_map(candidate_paths)
    rows = list(latest.values())
    rows.sort(key=lambda row: (int(row.get("sample_index", 10**12)), str(row.get("sample_id", ""))))
    return rows


def get_attempt_count(state: Dict[str, Any]) -> int:
    if not isinstance(state, dict):
        return 0
    try:
        return max(0, int(state.get("attempt_count", 0)))
    except Exception:
        return 0


def get_max_attempt_count(state: Dict[str, Any]) -> int:
    if not isinstance(state, dict):
        return MAX_INFERENCE_ATTEMPTS
    try:
        return max(1, int(state.get("max_attempt_count", MAX_INFERENCE_ATTEMPTS)))
    except Exception:
        return MAX_INFERENCE_ATTEMPTS


def stage_is_final(state: Dict[str, Any]) -> bool:
    if not isinstance(state, dict):
        return False
    if bool(state.get("is_valid")):
        return True
    return get_attempt_count(state) >= get_max_attempt_count(state)


def make_empty_target_state(existing: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    existing = existing or {}
    return {
        "attempt_count": get_attempt_count(existing),
        "max_attempt_count": get_max_attempt_count(existing),
        "raw_response": str(existing.get("raw_response", "") or ""),
        "final_response": str(existing.get("final_response", "") or ""),
        "has_think_tag": bool(existing.get("has_think_tag")),
        "is_valid": bool(existing.get("is_valid")),
        "parse_tier": str(existing.get("parse_tier", "unparsed") or "unparsed"),
        "parse_errors": list(existing.get("parse_errors") or []),
        "decision": str(existing.get("decision", "") or ""),
    }


def normalize_direct_judge_decision(raw_decision: str) -> str:
    normalized = re.sub(r"\s+", " ", str(raw_decision or "").strip().upper())
    if normalized == "ERROR":
        return "RESOLVED_KEEP"
    if normalized == "NOT AN ERROR":
        return "RESOLVED_DROP"
    return normalized


def parse_direct_judge_response(raw_response: str, thinking: str) -> DirectJudgeParseResult:
    final_text, has_think_tag, errors = extract_final_answer(raw_response, thinking)
    final_response = str(final_text or "").strip()
    if not final_response and "EMPTY_RESPONSE" not in errors:
        errors.append("EMPTY_RESPONSE")

    strict_match = STRICT_DECISION_RE.match(final_response)
    if strict_match:
        decision = normalize_direct_judge_decision(strict_match.group(1))
        return DirectJudgeParseResult(
            raw_response=raw_response,
            final_response=f"<decision>{decision}</decision>",
            has_think_tag=has_think_tag,
            is_valid=True,
            parse_tier="strict_xml",
            parse_errors=[],
            decision=decision,
        )

    tag_matches = TAG_DECISION_RE.findall(final_response)
    if tag_matches:
        decision = normalize_direct_judge_decision(tag_matches[-1])
        return DirectJudgeParseResult(
            raw_response=raw_response,
            final_response=final_response,
            has_think_tag=has_think_tag,
            is_valid=True,
            parse_tier="tolerant",
            parse_errors=[],
            decision=decision,
        )

    parse_errors = list(errors)
    if "DIRECT_JUDGE_DECISION_PARSE_ERROR" not in parse_errors:
        parse_errors.append("DIRECT_JUDGE_DECISION_PARSE_ERROR")
    return DirectJudgeParseResult(
        raw_response=raw_response,
        final_response=final_response,
        has_think_tag=has_think_tag,
        is_valid=False,
        parse_tier="unparsed",
        parse_errors=sorted(set(str(err) for err in parse_errors if str(err).strip())),
        decision="",
    )


def build_existing_item_map(existing_row: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    item_map: Dict[str, Dict[str, Any]] = {}
    for item in ((existing_row.get("direct_judger") or {}).get("items") or []):
        if not isinstance(item, dict):
            continue
        item_id = str(item.get("item_id", "") or "")
        if item_id:
            item_map[item_id] = item
    return item_map


def build_direct_item(
    row: Dict[str, Any],
    base_item: Dict[str, Any],
    existing_item: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    existing_item = existing_item or {}
    metrics = dict(existing_item.get("metrics") or {})
    if "original_unsure_span_word_level" not in metrics:
        metrics["original_unsure_span_word_level"] = compute_unsure_subset_metrics_per_sample(
            sample=row,
            spans=[str(base_item.get("error_mt", "") or "")],
        )

    target_14b = make_empty_target_state(existing_item.get("target_14b") or {})
    resolution = dict(existing_item.get("resolution") or {})

    return {
        "item_id": str(base_item["item_id"]),
        "sample_id": str(row["sample_id"]),
        "sample_index": int(row["sample_index"]),
        "agent_id": str(base_item["agent_id"]),
        "agent_name": str(base_item["agent_name"]),
        "agent_tag": str(base_item["agent_tag"]),
        "local_item_index": int(base_item["local_item_index"]),
        "error_src": str(base_item.get("error_src", "") or ""),
        "error_mt": str(base_item.get("error_mt", "") or ""),
        "reason": str(base_item.get("reason", "") or ""),
        "target_14b": target_14b,
        "resolution": {
            "status": str(resolution.get("status", "") or ""),
            "decision": str(resolution.get("decision", "") or ""),
            "reason": str(resolution.get("reason", "") or ""),
        },
        "metrics": metrics,
    }


def resolve_item(item: Dict[str, Any]) -> None:
    state = item.get("target_14b") or {}
    resolution = item.get("resolution") or {"status": "", "decision": "", "reason": ""}
    decision = str(state.get("decision", "") or "").strip().upper()

    if bool(state.get("is_valid")) and decision in VALID_DECISIONS:
        resolution["status"] = "resolved"
        resolution["decision"] = decision
        resolution["reason"] = "target_14b_resolved"
    elif stage_is_final(state):
        resolution["status"] = "invalid"
        resolution["decision"] = ""
        resolution["reason"] = "target_14b_invalid_after_max_attempts"
    else:
        resolution["status"] = "pending"
        resolution["decision"] = ""
        resolution["reason"] = ""
    item["resolution"] = resolution


def refresh_direct_judger_summary(row: Dict[str, Any]) -> None:
    items = (row.get("direct_judger") or {}).get("items") or []
    summary = Counter()
    for item in items:
        state = item.get("target_14b") or {}
        resolution = item.get("resolution") or {}
        summary[f"resolution_{str(resolution.get('status', '') or 'unknown')}"] += 1
        summary[f"parse_tier_{str(state.get('parse_tier', '') or 'unparsed')}"] += 1
        decision = str(state.get("decision", "") or "").strip().upper()
        if decision:
            summary[f"decision_{decision}"] += 1
    row["direct_judger"]["summary"] = dict(summary)
    row["direct_judger"]["complete"] = all(stage_is_final(item.get("target_14b") or {}) for item in items)
    if row["direct_judger"].get("initialized") and not items:
        row["direct_judger"]["complete"] = True


def refresh_final_summary(row: Dict[str, Any]) -> None:
    refresh_primary_summary(row)
    for item in (row.get("direct_judger") or {}).get("items") or []:
        resolve_item(item)
    refresh_direct_judger_summary(row)

    final = row["final"]
    primary = row["primary"]
    items = (row.get("direct_judger") or {}).get("items") or []
    final["last_built_at"] = utcnow_iso()
    final["sure_spans"] = list(primary.get("sure_spans") or [])

    if not primary.get("complete"):
        final["status"] = "pending_primary"
        final["resolved_unsure_spans"] = []
        final["final_spans"] = []
        final["pending_item_ids"] = []
        final["resolved_keep_item_ids"] = []
        final["resolved_drop_item_ids"] = []
        final["invalid_primary_agents"] = []
        final["invalid_direct_judger_item_ids"] = []
        row["record_completed"] = False
        row["last_updated_at"] = final["last_built_at"]
        final["word_metrics"] = compute_word_metrics_per_sample(row, False, [])
        return

    invalid_primary_agents = [
        agent_id
        for agent_id in get_primary_required_agent_ids(row)
        if not bool(((primary.get("agent_outputs") or {}).get(agent_id) or {}).get("is_valid"))
    ]
    final["invalid_primary_agents"] = invalid_primary_agents
    if invalid_primary_agents:
        final["status"] = "invalid_primary"
        final["resolved_unsure_spans"] = []
        final["final_spans"] = []
        final["pending_item_ids"] = []
        final["resolved_keep_item_ids"] = []
        final["resolved_drop_item_ids"] = []
        final["invalid_direct_judger_item_ids"] = []
        row["record_completed"] = True
        row["last_updated_at"] = final["last_built_at"]
        final["word_metrics"] = compute_word_metrics_per_sample(row, False, [])
        return

    pending_items = [item for item in items if str((item.get("resolution") or {}).get("status", "")) == "pending"]
    invalid_items = [item for item in items if str((item.get("resolution") or {}).get("status", "")) == "invalid"]
    resolved_keep_items = [
        item
        for item in items
        if str((item.get("resolution") or {}).get("status", "")) == "resolved"
        and str((item.get("resolution") or {}).get("decision", "")) == "RESOLVED_KEEP"
    ]
    resolved_drop_items = [
        item
        for item in items
        if str((item.get("resolution") or {}).get("status", "")) == "resolved"
        and str((item.get("resolution") or {}).get("decision", "")) == "RESOLVED_DROP"
    ]

    final["resolved_keep_item_ids"] = [str(item.get("item_id", "") or "") for item in resolved_keep_items]
    final["resolved_drop_item_ids"] = [str(item.get("item_id", "") or "") for item in resolved_drop_items]
    final["invalid_direct_judger_item_ids"] = [str(item.get("item_id", "") or "") for item in invalid_items]
    final["resolved_unsure_spans"] = _sort_and_dedup_spans(
        str(row.get("mt", "") or ""),
        [str(item.get("error_mt", "") or "") for item in resolved_keep_items],
    )

    if pending_items:
        final["status"] = "pending_direct_judger"
        final["final_spans"] = []
        final["pending_item_ids"] = [str(item.get("item_id", "") or "") for item in pending_items]
        row["record_completed"] = False
    elif invalid_items:
        final["status"] = "invalid_direct_judger"
        final["final_spans"] = []
        final["pending_item_ids"] = []
        row["record_completed"] = True
    else:
        final_spans = _sort_and_dedup_spans(
            str(row.get("mt", "") or ""),
            list(primary.get("sure_spans") or []) + [str(item.get("error_mt", "") or "") for item in resolved_keep_items],
        )
        final["status"] = "final"
        final["final_spans"] = final_spans
        final["pending_item_ids"] = []
        row["record_completed"] = True

    row["last_updated_at"] = final["last_built_at"]
    final["word_metrics"] = compute_word_metrics_per_sample(
        row,
        final["status"] == "final",
        list(final.get("final_spans") or []),
    )


def build_row_from_source(
    source_row: Dict[str, Any],
    existing_row: Optional[Dict[str, Any]],
    primary_agent_ids: Sequence[str],
) -> Dict[str, Any]:
    row = copy.deepcopy(source_row)
    if primary_agent_ids:
        set_primary_required_agent_ids(row, primary_agent_ids)
    refresh_primary_summary(row)

    row.pop("search", None)
    row["source_output_final_status"] = str((source_row.get("final") or {}).get("status", "") or "")
    row["source_output_record_completed"] = bool(source_row.get("record_completed"))
    row["record_completed"] = False
    row["last_updated_at"] = str((existing_row or {}).get("last_updated_at", "") or "")
    row["direct_judger"] = {
        "initialized": bool((row.get("primary") or {}).get("all_agents_valid")),
        "complete": False,
        "items": [],
        "summary": {},
    }
    row["final"] = {
        "status": "pending_primary",
        "aggregator_mode": "primary_plus_14b_direct_judger",
        "sure_spans": [],
        "resolved_unsure_spans": [],
        "final_spans": [],
        "pending_item_ids": [],
        "resolved_keep_item_ids": [],
        "resolved_drop_item_ids": [],
        "invalid_primary_agents": [],
        "invalid_direct_judger_item_ids": [],
        "word_metrics": None,
        "last_built_at": "",
    }

    existing_items_by_id = build_existing_item_map(existing_row or {})
    for base_item in extract_primary_unsure_items(row):
        item_id = str(base_item.get("item_id", "") or "")
        row["direct_judger"]["items"].append(
            build_direct_item(row=row, base_item=base_item, existing_item=existing_items_by_id.get(item_id))
        )

    refresh_final_summary(row)
    return row


def initialize_rows(
    source_rows: Sequence[Dict[str, Any]],
    output_path: str,
    checkpoint_path: str,
    resume: bool,
    max_samples: int,
    primary_agent_ids: Sequence[str],
) -> List[Dict[str, Any]]:
    existing_map = load_latest_jsonl_map([output_path, checkpoint_path]) if resume else {}
    rows: List[Dict[str, Any]] = []
    for idx, source_row in enumerate(source_rows):
        if max_samples > 0 and idx >= max_samples:
            break
        sample_id = str(source_row.get("sample_id", "") or f"idx_{source_row.get('sample_index', idx)}")
        existing_row = existing_map.get(sample_id) or existing_map.get(f"idx_{idx}")
        rows.append(
            build_row_from_source(
                source_row=source_row,
                existing_row=existing_row,
                primary_agent_ids=primary_agent_ids,
            )
        )
    return rows


def direct_judger_flow_is_complete(rows: Sequence[Dict[str, Any]]) -> bool:
    if not rows:
        return False
    pending_statuses = {"pending_primary", "pending_direct_judger"}
    return all(str((row.get("final") or {}).get("status", "") or "") not in pending_statuses for row in rows)


def extend_invalid_direct_judger_attempt_budget(
    rows: Sequence[Dict[str, Any]],
    extra_attempts: int = MAX_INFERENCE_ATTEMPTS,
) -> List[int]:
    updated_indices: List[int] = []
    extra_attempts = max(1, int(extra_attempts))
    for sample_index, row in enumerate(rows):
        if str((row.get("final") or {}).get("status", "") or "") != "invalid_direct_judger":
            continue
        row_changed = False
        for item in ((row.get("direct_judger") or {}).get("items") or []):
            state = item.get("target_14b") or {}
            if bool(state.get("is_valid")):
                continue
            attempt_count = get_attempt_count(state)
            max_attempt_count = get_max_attempt_count(state)
            if attempt_count >= max_attempt_count:
                state["max_attempt_count"] = attempt_count + extra_attempts
                item["target_14b"] = state
                row_changed = True
        if row_changed:
            row["record_completed"] = False
            refresh_final_summary(row)
            updated_indices.append(sample_index)
    return updated_indices


def summarize_rows(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    status_counter = Counter(str((row.get("final") or {}).get("status", "unknown")) for row in rows)
    sample_count = len(rows)
    record_completed_count = sum(1 for row in rows if bool(row.get("record_completed")))
    total_items = sum(len(((row.get("direct_judger") or {}).get("items") or [])) for row in rows)
    resolved_keep_items = sum(len((row.get("final") or {}).get("resolved_keep_item_ids") or []) for row in rows)
    resolved_drop_items = sum(len((row.get("final") or {}).get("resolved_drop_item_ids") or []) for row in rows)
    invalid_items = sum(len((row.get("final") or {}).get("invalid_direct_judger_item_ids") or []) for row in rows)
    pending_items = sum(len((row.get("final") or {}).get("pending_item_ids") or []) for row in rows)

    if status_counter.get("pending_primary", 0) > 0:
        next_pending_stage = "primary"
    elif status_counter.get("pending_direct_judger", 0) > 0:
        next_pending_stage = "direct_judger"
    elif status_counter.get("invalid_primary", 0) > 0:
        next_pending_stage = "invalid_primary_review"
    elif status_counter.get("invalid_direct_judger", 0) > 0:
        next_pending_stage = "invalid_direct_judger_review"
    else:
        next_pending_stage = "done"

    return {
        "sample_count": sample_count,
        "record_completed_count": record_completed_count,
        "pending_sample_count": sample_count - record_completed_count,
        "next_pending_stage": next_pending_stage,
        "final_status_counts": dict(status_counter),
        "primary_complete_count": sum(1 for row in rows if bool((row.get("primary") or {}).get("complete"))),
        "primary_valid_count": sum(1 for row in rows if bool((row.get("primary") or {}).get("all_agents_valid"))),
        "direct_judger_initialized_count": sum(1 for row in rows if bool((row.get("direct_judger") or {}).get("initialized"))),
        "direct_judger_complete_count": sum(1 for row in rows if bool((row.get("direct_judger") or {}).get("complete"))),
        "total_unsure_item_count": total_items,
        "resolved_keep_item_count": resolved_keep_items,
        "resolved_drop_item_count": resolved_drop_items,
        "invalid_direct_judger_item_count": invalid_items,
        "pending_direct_judger_item_count": pending_items,
    }


def build_direct_judger_stats(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    parse_tier_counter = Counter()
    decision_counter = Counter()
    valid_count = 0
    invalid_count = 0
    completed_count = 0
    for row in rows:
        for item in ((row.get("direct_judger") or {}).get("items") or []):
            state = item.get("target_14b") or {}
            if stage_is_final(state):
                completed_count += 1
            if bool(state.get("is_valid")):
                valid_count += 1
                parse_tier_counter[str(state.get("parse_tier", "unparsed") or "unparsed")] += 1
                decision = str(state.get("decision", "") or "").strip().upper()
                if decision:
                    decision_counter[decision] += 1
            elif get_attempt_count(state) > 0:
                invalid_count += 1
                parse_tier_counter["unparsed"] += 1
            else:
                parse_tier_counter["pending"] += 1

    return {
        "completed_count": completed_count,
        "valid_count": valid_count,
        "invalid_count": invalid_count,
        "parse_tier_counts": dict(sorted(parse_tier_counter.items())),
        "decision_counts": dict(sorted(decision_counter.items())),
    }


def persist_updated_rows(
    checkpoint_path: str,
    trace_path: str,
    rows: Sequence[Dict[str, Any]],
    updated_indices: Sequence[int],
    stage: str,
    message: str,
) -> None:
    unique_indices = sorted({int(idx) for idx in updated_indices})
    if not unique_indices:
        return
    selected_rows = [rows[idx] for idx in unique_indices]
    append_jsonl(checkpoint_path, selected_rows)
    trace_rows = [
        {
            "timestamp": utcnow_iso(),
            "stage": stage,
            "sample_id": row["sample_id"],
            "sample_index": row["sample_index"],
            "final_status": (row.get("final") or {}).get("status"),
            "record_completed": row.get("record_completed", False),
            "message": message,
        }
        for row in selected_rows
    ]
    append_jsonl(trace_path, trace_rows)


def rewrite_latest_output(output_path: str, rows: Sequence[Dict[str, Any]]) -> None:
    save_jsonl(output_path, rows)


def print_summary(label: str, rows: Sequence[Dict[str, Any]]) -> None:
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
        f"direct_judger_initialized={summary['direct_judger_initialized_count']} "
        f"direct_judger_complete={summary['direct_judger_complete_count']}"
    )
    print(
        f"[{label}] unsure_items={summary['total_unsure_item_count']} "
        f"resolved_keep={summary['resolved_keep_item_count']} "
        f"resolved_drop={summary['resolved_drop_item_count']} "
        f"invalid_direct_judger={summary['invalid_direct_judger_item_count']} "
        f"pending_direct_judger={summary['pending_direct_judger_item_count']}"
    )


def run_direct_judger_stage(
    args: argparse.Namespace,
    prompt_template: str,
    rows: List[Dict[str, Any]],
    checkpoint_path: str,
    trace_path: str,
    stage_timings: Dict[str, float],
) -> int:
    from qe_pipeline.inference import RayVLLMContext

    llm_prompt_count = 0
    round_idx = 0
    with RayVLLMContext(args) as backend:
        while True:
            prompt_map: Dict[int, Tuple[int, Dict[str, Any]]] = {}
            indexed_prompts: List[Tuple[int, str]] = []
            prompt_idx = 0

            for sample_index, row in enumerate(rows):
                if not bool((row.get("primary") or {}).get("all_agents_valid")):
                    continue
                for item in ((row.get("direct_judger") or {}).get("items") or []):
                    if stage_is_final(item.get("target_14b") or {}):
                        continue
                    if args.max_items > 0 and len(indexed_prompts) >= args.max_items:
                        break
                    indexed_prompts.append(
                        (
                            prompt_idx,
                            render_prompt(
                                prompt_template,
                                {
                                    "src_sentence": str(row.get("src", "") or ""),
                                    "mt_sentence": str(row.get("mt", "") or ""),
                                    "unsure_item": build_unsure_item_xml(
                                        str(item.get("agent_tag", "") or ""),
                                    str(item.get("error_src", "") or ""),
                                    str(item.get("error_mt", "") or ""),
                                    str(item.get("reason", "") or ""),
                                    include_reason=str2bool(getattr(args, "include_unsure_reason", True)),
                                ),
                                },
                            ),
                        )
                    )
                    prompt_map[prompt_idx] = (sample_index, item)
                    prompt_idx += 1
                if args.max_items > 0 and len(indexed_prompts) >= args.max_items:
                    break

            if not indexed_prompts:
                break

            round_idx += 1
            llm_prompt_count += len(indexed_prompts)

            def handle_batch_outputs(batch_outputs: Dict[int, str], batch_meta: Dict[str, int]) -> None:
                changed_sample_indices: Set[int] = set()
                for prompt_id, raw_response in batch_outputs.items():
                    sample_index, item = prompt_map[prompt_id]
                    parsed = parse_direct_judge_response(raw_response, args.thinking)
                    previous_attempt = get_attempt_count(item.get("target_14b") or {})
                    item["target_14b"] = {
                        "attempt_count": previous_attempt + 1,
                        "max_attempt_count": get_max_attempt_count(item.get("target_14b") or {}),
                        "raw_response": parsed.raw_response,
                        "final_response": parsed.final_response,
                        "has_think_tag": parsed.has_think_tag,
                        "is_valid": parsed.is_valid,
                        "parse_tier": parsed.parse_tier,
                        "parse_errors": parsed.parse_errors,
                        "decision": parsed.decision,
                    }
                    refresh_final_summary(rows[sample_index])
                    changed_sample_indices.add(sample_index)

                persist_updated_rows(
                    checkpoint_path=checkpoint_path,
                    trace_path=trace_path,
                    rows=rows,
                    updated_indices=sorted(changed_sample_indices),
                    stage="direct_judger",
                    message=(
                        f"round={round_idx} worker={batch_meta['worker_id']} "
                        f"worker_batch={batch_meta['worker_batch_index']} prompts={batch_meta['prompt_count']}"
                    ),
                )

            elapsed = backend.run_generation_stage_incremental(
                stage_name=f"direct_judger.round_{round_idx}",
                indexed_user_prompts=indexed_prompts,
                system_prompt=SYSTEM_PROMPT,
                batch_size=args.batch_size,
                thinking=args.thinking,
                on_batch_done=handle_batch_outputs,
            )
            stage_timings["direct_judger"] = stage_timings.get("direct_judger", 0.0) + elapsed

    return llm_prompt_count


def build_metrics_payload(
    *,
    args: argparse.Namespace,
    rows: Sequence[Dict[str, Any]],
    stage_timings: Dict[str, float],
    llm_prompt_count: int,
    run_started_at: str,
) -> Dict[str, Any]:
    metric_items = [
        {
            "sample": row,
            "is_valid": str((row.get("final") or {}).get("status", "")) == "final",
            "spans": list((row.get("final") or {}).get("final_spans") or []),
        }
        for row in rows
    ]
    word_level, _ = compute_word_metrics_dataset(metric_items)
    return {
        "metric_name": "only_14b_judger_pipeline",
        "generated_at": utcnow_iso(),
        "run_started_at": run_started_at,
        "run_finished_at": datetime.now(timezone.utc).isoformat(),
        "source_output_path": os.path.abspath(args.source_output_path),
        "target_model_path": os.path.abspath(args.model_path),
        "target_model_name": Path(args.model_path.rstrip("/")).name,
        "prompt_path": os.path.abspath(args.prompt_path),
        "output_path": os.path.abspath(args.output_path),
        "checkpoint_path": os.path.abspath(args.checkpoint_path),
        "trace_path": os.path.abspath(args.trace_path),
        "metrics_path": os.path.abspath(args.metrics_path),
        "state_path": os.path.abspath(args.state_path),
        "resume": bool(args.resume),
        "ignore_attempt_count": bool(args.ignore_attempt_count),
        "max_samples": int(args.max_samples),
        "max_items": int(args.max_items),
        "summary": summarize_rows(rows),
        "direct_judger": build_direct_judger_stats(rows),
        "word_level": word_level,
        "timing_sec": stage_timings,
        "llm_prompt_count": llm_prompt_count,
    }


def write_state(
    state_path: str,
    *,
    args: argparse.Namespace,
    output_path: str,
    checkpoint_path: str,
    trace_path: str,
    metrics_path: str,
    run_started_at: str,
    rows: Sequence[Dict[str, Any]],
) -> None:
    payload = {
        "generated_at": utcnow_iso(),
        "run_started_at": run_started_at,
        "run_finished_at": utcnow_iso(),
        "source_output_path": os.path.abspath(args.source_output_path),
        "target_model_path": os.path.abspath(args.model_path),
        "prompt_path": os.path.abspath(args.prompt_path),
        "output_path": os.path.abspath(output_path),
        "checkpoint_path": os.path.abspath(checkpoint_path),
        "trace_path": os.path.abspath(trace_path),
        "metrics_path": os.path.abspath(metrics_path),
        "resume": bool(args.resume),
        "ignore_attempt_count": bool(args.ignore_attempt_count),
        "summary": summarize_rows(rows),
    }
    save_json(state_path, payload)


def main() -> None:
    args = parse_args()
    args.resume = str2bool(args.resume)
    primary_agent_ids = parse_primary_agent_ids(args.primary_agent_ids)

    checkpoint_path = args.checkpoint_path or derive_checkpoint_path(args.output_path)
    trace_path = args.trace_path or derive_trace_path(args.output_path)
    state_path = args.state_path or derive_state_path(args.output_path)
    metrics_path = args.metrics_path or derive_metrics_path(args.output_path)

    args.checkpoint_path = checkpoint_path
    args.trace_path = trace_path
    args.state_path = state_path
    args.metrics_path = metrics_path

    if not args.resume:
        for path in (args.output_path, checkpoint_path, trace_path, state_path, metrics_path):
            remove_if_exists(path)

    source_rows = load_rows_with_checkpoint(args.source_output_path)
    if not source_rows:
        raise ValueError(f"Source output is empty: {args.source_output_path}")

    rows = initialize_rows(
        source_rows=source_rows,
        output_path=args.output_path,
        checkpoint_path=checkpoint_path,
        resume=args.resume,
        max_samples=args.max_samples,
        primary_agent_ids=primary_agent_ids,
    )
    if args.max_attempts > 0:
        for row in rows:
            for item in ((row.get("direct_judger") or {}).get("items") or []):
                target_state = item.get("target_14b") or {}
                target_state["max_attempt_count"] = max(1, int(args.max_attempts))
                item["target_14b"] = target_state
            refresh_final_summary(row)
    if not rows:
        raise ValueError("No rows selected after applying max_samples.")

    prompt_template = load_prompt_template(args.prompt_path)
    run_started_at = utcnow_iso()

    print("============================================================")
    print("[run-config]")
    print(
        f"source_output_path={args.source_output_path}\n"
        f"model_path={args.model_path}\n"
        f"prompt_path={args.prompt_path}\n"
        f"output_path={args.output_path}\n"
        f"checkpoint_path={checkpoint_path}\n"
        f"trace_path={trace_path}\n"
        f"state_path={state_path}\n"
        f"metrics_path={metrics_path}"
    )
    print(
        f"resume={args.resume} ignore_attempt_count={bool(args.ignore_attempt_count)} "
        f"primary_agent_ids={','.join(primary_agent_ids) if primary_agent_ids else 'row-default'} "
        f"max_attempts={args.max_attempts if args.max_attempts > 0 else 'default'} "
        f"max_samples={args.max_samples} max_items={args.max_items} "
        f"num_workers={args.num_workers} batch_size={args.batch_size}"
    )
    print(
        f"max_length={args.max_length} max_model_len={args.max_model_len or 'legacy'} thinking={args.thinking} "
        f"temperature={args.temperature} top_p={args.top_p}"
    )
    print("============================================================")
    print_summary("before", rows)

    if args.ignore_attempt_count:
        if direct_judger_flow_is_complete(rows):
            unlocked_indices = extend_invalid_direct_judger_attempt_budget(rows)
            if unlocked_indices:
                persist_updated_rows(
                    checkpoint_path=checkpoint_path,
                    trace_path=trace_path,
                    rows=rows,
                    updated_indices=unlocked_indices,
                    stage="direct_judger.ignore_attempt_count",
                    message=f"extended_retry_budget_by=3 rows={len(unlocked_indices)}",
                )
            print(
                "[direct_judger] --ignore_attempt_count enabled after a completed direct-judger pass; "
                f"unlocked_invalid_rows={len(unlocked_indices)}"
            )
        else:
            print(
                "[direct_judger] --ignore_attempt_count was passed, but the direct-judger pass is not complete yet; "
                "ignoring this flag for the current run."
            )

    stage_timings: Dict[str, float] = {}
    llm_prompt_count = run_direct_judger_stage(
        args=args,
        prompt_template=prompt_template,
        rows=rows,
        checkpoint_path=checkpoint_path,
        trace_path=trace_path,
        stage_timings=stage_timings,
    )

    for row in rows:
        refresh_final_summary(row)

    rewrite_latest_output(args.output_path, rows)
    metrics_payload = build_metrics_payload(
        args=args,
        rows=rows,
        stage_timings=stage_timings,
        llm_prompt_count=llm_prompt_count,
        run_started_at=run_started_at,
    )
    save_json(metrics_path, metrics_payload)
    write_state(
        state_path=state_path,
        args=args,
        output_path=args.output_path,
        checkpoint_path=checkpoint_path,
        trace_path=trace_path,
        metrics_path=metrics_path,
        run_started_at=run_started_at,
        rows=rows,
    )

    print_summary("after", rows)
    print(f"output_path={args.output_path}")
    print(f"checkpoint_path={checkpoint_path}")
    print(f"trace_path={trace_path}")
    print(f"state_path={state_path}")
    print(f"metrics_path={metrics_path}")


if __name__ == "__main__":
    main()
