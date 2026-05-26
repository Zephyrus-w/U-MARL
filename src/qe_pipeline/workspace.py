from __future__ import annotations

from collections import Counter
from typing import Any, Dict, List, Optional, Sequence, Set

from build_direct_aggregator_metrics import _sort_and_dedup_spans, compute_word_metrics_dataset, compute_word_metrics_per_sample
from build_direct_aggregator_metrics import compute_unsure_subset_metrics_per_sample

from .common import (
    append_jsonl,
    derive_advanced_batch_state_path,
    get_sample_id,
    load_latest_jsonl_map,
    merge_sample_with_existing,
    save_json,
    save_jsonl,
    utcnow_iso,
)
from .constants import AGENT_SPECS, AGENT_SPEC_BY_ID, LOCAL_PENDING_STATUSES, MAX_PARSE_ATTEMPTS
from .parsers import build_validated_findings
from .span_validation import enforce_primary_span_grounding


def make_empty_agent_output(agent_id: str) -> Dict[str, Any]:
    return {
        "agent_id": agent_id,
        "role_name": AGENT_SPEC_BY_ID[agent_id]["role_name"],
        "attempt_count": 0,
        "max_attempt_count": MAX_PARSE_ATTEMPTS,
        "raw_response": "",
        "final_response": "",
        "has_think_tag": False,
        "is_valid": False,
        "parse_errors": [],
        "span_grounding_errors": [],
        "sure_items": [],
        "unsure_items": [],
        "sure_mt_spans": [],
        "validated_lines": [],
        "has_unsure": False,
    }


def make_empty_filter_state(asked: bool = False) -> Dict[str, Any]:
    return {
        "asked": asked,
        "attempt_count": 0,
        "raw_response": "",
        "final_response": "",
        "has_think_tag": False,
        "is_valid": False,
        "parse_errors": [],
        "decision": "",
    }


def make_empty_judger_state() -> Dict[str, Any]:
    return {
        "attempt_count": 0,
        "raw_response": "",
        "final_response": "",
        "has_think_tag": False,
        "is_valid": False,
        "parse_tier": "unparsed",
        "parse_errors": [],
        "strict_xml_valid": False,
        "strict_xml_errors": [],
        "tolerant_valid": False,
        "tolerant_errors": [],
        "evidence_useful": "",
        "decision": "",
    }


def make_empty_advanced_state() -> Dict[str, Any]:
    return {
        "attempt_count": 0,
        "raw_response": "",
        "final_response": "",
        "error_message": "",
        "is_valid": False,
        "strict_valid": False,
        "parse_mode": "invalid",
        "parse_errors": [],
        "decision": "",
        "latency_sec": 0.0,
    }


def make_empty_resolution() -> Dict[str, Any]:
    return {
        "status": "pending_search",
        "source": "",
        "decision": "",
        "reason": "",
    }


def build_base_row(sample: Dict[str, Any], sample_id: str, sample_index: int) -> Dict[str, Any]:
    row = dict(sample)
    row["sample_id"] = sample_id
    row["sample_index"] = sample_index
    row["record_completed"] = False
    row["last_updated_at"] = ""
    row["primary"] = {
        "complete": False,
        "all_agents_valid": False,
        "sure_spans": [],
        "validated_findings": "",
        "agent_outputs": {spec["agent_id"]: make_empty_agent_output(spec["agent_id"]) for spec in AGENT_SPECS},
    }
    row["search"] = {
        "initialized": False,
        "complete": False,
        "items": [],
        "summary": {},
    }
    row["final"] = {
        "status": "pending_primary",
        "aggregator_mode": "direct",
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
    return row


def agent_output_is_final(info: Dict[str, Any]) -> bool:
    if not isinstance(info, dict):
        return False
    if bool(info.get("is_valid")):
        return True
    try:
        attempt_count = int(info.get("attempt_count", 0))
    except Exception:
        attempt_count = 0
    try:
        max_attempt_count = int(info.get("max_attempt_count", MAX_PARSE_ATTEMPTS))
    except Exception:
        max_attempt_count = MAX_PARSE_ATTEMPTS
    return attempt_count >= max(1, max_attempt_count)


def filter_state_is_final(item: Dict[str, Any]) -> bool:
    lookup = item.get("lookup") or {}
    filter_agent = item.get("filter_agent") or {}
    if not bool(lookup.get("any_hit")):
        return True
    if bool(filter_agent.get("is_valid")):
        return True
    try:
        attempt_count = int(filter_agent.get("attempt_count", 0))
    except Exception:
        attempt_count = 0
    return attempt_count >= MAX_PARSE_ATTEMPTS


def judger_state_is_final(item: Dict[str, Any]) -> bool:
    judger = item.get("judger") or {}
    if bool(judger.get("is_valid")):
        return True
    try:
        attempt_count = int(judger.get("attempt_count", 0))
    except Exception:
        attempt_count = 0
    return attempt_count >= MAX_PARSE_ATTEMPTS


def ensure_item_schema(item: Dict[str, Any]) -> Dict[str, Any]:
    item.setdefault("lookup", {})
    item.setdefault("lookup_evidence", "")
    item.setdefault("filter_agent", make_empty_filter_state(asked=False))
    item.setdefault("routing", {"branch": "", "reason": ""})
    item.setdefault("judger", make_empty_judger_state())
    item.setdefault("advanced", make_empty_advanced_state())
    item.setdefault("resolution", make_empty_resolution())
    item.setdefault("metrics", {})
    return item


def ensure_row_schema(row: Dict[str, Any]) -> Dict[str, Any]:
    row.setdefault("sample_id", get_sample_id(row, int(row.get("sample_index", 0))))
    row.setdefault("sample_index", 0)
    row.setdefault("record_completed", False)
    row.setdefault("last_updated_at", "")

    primary = row.setdefault("primary", {})
    agent_outputs = primary.setdefault("agent_outputs", {})
    for spec in AGENT_SPECS:
        current = agent_outputs.get(spec["agent_id"])
        if not isinstance(current, dict):
            agent_outputs[spec["agent_id"]] = make_empty_agent_output(spec["agent_id"])
            continue
        default = make_empty_agent_output(spec["agent_id"])
        for key, value in default.items():
            current.setdefault(key, value)
        try:
            current["max_attempt_count"] = max(1, int(current.get("max_attempt_count", MAX_PARSE_ATTEMPTS)))
        except Exception:
            current["max_attempt_count"] = MAX_PARSE_ATTEMPTS
    primary.setdefault("complete", False)
    primary.setdefault("all_agents_valid", False)
    primary.setdefault("sure_spans", [])
    primary.setdefault("validated_findings", "")

    search = row.setdefault("search", {})
    search.setdefault("initialized", False)
    search.setdefault("complete", False)
    items = search.setdefault("items", [])
    if not isinstance(items, list):
        items = []
        search["items"] = items
    search["items"] = [ensure_item_schema(item) for item in items if isinstance(item, dict)]
    search.setdefault("summary", {})

    final = row.setdefault("final", {})
    final.setdefault("status", "pending_primary")
    final.setdefault("aggregator_mode", "direct")
    final.setdefault("sure_spans", [])
    final.setdefault("resolved_unsure_spans", [])
    final.setdefault("final_spans", [])
    final.setdefault("pending_item_ids", [])
    final.setdefault("resolved_keep_item_ids", [])
    final.setdefault("resolved_drop_item_ids", [])
    final.setdefault("invalid_primary_agents", [])
    final.setdefault("word_metrics", None)
    final.setdefault("last_built_at", "")
    return row


def initialize_rows(
    input_data: Sequence[Dict[str, Any]],
    output_path: str,
    checkpoint_path: str,
    resume: bool,
) -> List[Dict[str, Any]]:
    existing_output_map = load_latest_jsonl_map([output_path, checkpoint_path]) if resume else {}
    all_rows: List[Dict[str, Any]] = []
    for idx, sample in enumerate(input_data):
        sample_id = get_sample_id(sample, idx)
        existing = existing_output_map.get(sample_id) or existing_output_map.get(f"idx_{idx}")
        if existing is not None:
            row = merge_sample_with_existing(sample, existing, sample_id, idx)
        else:
            row = build_base_row(sample, sample_id, idx)
        ensure_row_schema(row)
        refresh_primary_summary(row)
        refresh_search_summary(row)
        refresh_final_summary(row)
        all_rows.append(row)
    return all_rows


def extract_primary_unsure_items(row: Dict[str, Any]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    agent_outputs = ((row.get("primary") or {}).get("agent_outputs") or {})
    for agent_id in ("factual", "term", "loanword"):
        info = agent_outputs.get(agent_id) or {}
        unsure_items = info.get("unsure_items") or []
        if not isinstance(unsure_items, list):
            continue
        for local_idx, item in enumerate(unsure_items):
            if not isinstance(item, dict):
                continue
            error_src = str(item.get("error_src", "") or "").strip()
            error_mt = str(item.get("error_mt", "") or "").strip()
            reason = str(item.get("reason", "") or "").strip()
            if not error_src or not error_mt:
                continue
            out.append(
                {
                    "item_id": f"{row['sample_id']}::{agent_id}::{local_idx}",
                    "agent_id": agent_id,
                    "agent_name": AGENT_SPEC_BY_ID[agent_id]["role_name"],
                    "agent_tag": AGENT_SPEC_BY_ID[agent_id]["agent_tag"],
                    "local_item_index": local_idx,
                    "error_src": error_src,
                    "error_mt": error_mt,
                    "reason": reason,
                }
            )
    return out


def normalize_primary_agent_ids(agent_ids: Optional[Sequence[str]] = None) -> List[str]:
    if not agent_ids:
        return [spec["agent_id"] for spec in AGENT_SPECS]
    requested = {str(agent_id).strip() for agent_id in agent_ids if str(agent_id).strip()}
    return [spec["agent_id"] for spec in AGENT_SPECS if spec["agent_id"] in requested]


def get_primary_required_agent_ids(row: Dict[str, Any]) -> List[str]:
    primary = row.get("primary") or {}
    configured = primary.get("required_agent_ids")
    if isinstance(configured, str):
        configured = [part.strip() for part in configured.split(",")]
    if isinstance(configured, list):
        normalized = normalize_primary_agent_ids([str(agent_id) for agent_id in configured])
        if normalized:
            return normalized
    return normalize_primary_agent_ids()


def set_primary_required_agent_ids(row: Dict[str, Any], agent_ids: Optional[Sequence[str]]) -> None:
    normalized = normalize_primary_agent_ids(agent_ids)
    if not normalized:
        normalized = normalize_primary_agent_ids()
    row["primary"]["required_agent_ids"] = normalized


def refresh_primary_summary(row: Dict[str, Any]) -> None:
    primary = row["primary"]
    agent_outputs = primary["agent_outputs"]
    required_agent_ids = get_primary_required_agent_ids(row)
    enforce_primary_span_grounding(row)
    complete = all(agent_output_is_final(agent_outputs.get(agent_id) or {}) for agent_id in required_agent_ids)
    primary["complete"] = complete
    primary["all_agents_valid"] = complete and all(
        bool((agent_outputs.get(agent_id) or {}).get("is_valid")) for agent_id in required_agent_ids
    )
    sure_spans: List[str] = []
    for agent_id in required_agent_ids:
        sure_spans.extend((agent_outputs.get(agent_id) or {}).get("sure_mt_spans") or [])
    primary["sure_spans"] = _sort_and_dedup_spans(str(row.get("mt", "") or ""), sure_spans)
    primary["validated_findings"] = build_validated_findings(agent_outputs)


def refresh_search_summary(row: Dict[str, Any]) -> None:
    search = row["search"]
    items = search.get("items") or []
    summary = Counter()
    for item in items:
        routing = item.get("routing") or {}
        resolution = item.get("resolution") or {}
        bucket = str(((item.get("lookup") or {}).get("item_hit_bucket") or "none")).strip() or "none"
        summary[f"lookup_{bucket}"] += 1
        branch = str(routing.get("branch", "") or "").strip()
        if branch:
            summary[f"route_{branch}"] += 1
        summary[f"resolution_{resolution.get('status', 'unknown')}"] += 1
    search["summary"] = dict(summary)
    search["complete"] = bool(search.get("initialized")) and all(bool((item.get("routing") or {}).get("branch")) for item in items)
    if search.get("initialized") and not items:
        search["complete"] = True


def resolve_item_resolution(item: Dict[str, Any]) -> None:
    routing = item.get("routing") or {}
    branch = str(routing.get("branch", "") or "").strip()
    reason = str(routing.get("reason", "") or "").strip()
    resolution = item.get("resolution") or make_empty_resolution()

    if not branch:
        resolution.update({"status": "pending_search", "source": "", "decision": "", "reason": ""})
        item["resolution"] = resolution
        return

    if branch == "judger":
        judger = item.get("judger") or {}
        if bool(judger.get("is_valid")) and str(judger.get("decision", "") or "") in {"RESOLVED_KEEP", "RESOLVED_DROP"}:
            resolution.update(
                {
                    "status": "resolved",
                    "source": "queryless",
                    "decision": str(judger.get("decision", "") or ""),
                    "reason": "judger_resolved",
                }
            )
        elif bool(judger.get("is_valid")) and str(judger.get("decision", "") or "") == "NEED_LLM_QUERY":
            advanced = item.get("advanced") or {}
            if bool(advanced.get("is_valid")) and str(advanced.get("decision", "") or "") in {"RESOLVED_KEEP", "RESOLVED_DROP"}:
                resolution.update(
                    {
                        "status": "resolved",
                        "source": "advanced",
                        "decision": str(advanced.get("decision", "") or ""),
                        "reason": "advanced_after_judger_need_query",
                    }
                )
            else:
                resolution.update({"status": "pending_api", "source": "", "decision": "", "reason": "judger_need_query"})
        elif judger_state_is_final(item):
            advanced = item.get("advanced") or {}
            if bool(advanced.get("is_valid")) and str(advanced.get("decision", "") or "") in {"RESOLVED_KEEP", "RESOLVED_DROP"}:
                resolution.update(
                    {
                        "status": "resolved",
                        "source": "advanced",
                        "decision": str(advanced.get("decision", "") or ""),
                        "reason": "advanced_after_judger_invalid",
                    }
                )
            else:
                resolution.update({"status": "pending_api", "source": "", "decision": "", "reason": "judger_invalid"})
        else:
            resolution.update({"status": "pending_judger", "source": "", "decision": "", "reason": ""})
    elif branch == "advanced":
        advanced = item.get("advanced") or {}
        if bool(advanced.get("is_valid")) and str(advanced.get("decision", "") or "") in {"RESOLVED_KEEP", "RESOLVED_DROP"}:
            resolution.update(
                {
                    "status": "resolved",
                    "source": "advanced",
                    "decision": str(advanced.get("decision", "") or ""),
                    "reason": reason or "advanced_resolved",
                }
            )
        else:
            resolution.update({"status": "pending_api", "source": "", "decision": "", "reason": reason or "needs_api"})
    else:
        resolution.update({"status": "pending_search", "source": "", "decision": "", "reason": reason})

    item["resolution"] = resolution


def refresh_final_summary(row: Dict[str, Any]) -> None:
    refresh_primary_summary(row)
    for item in row["search"]["items"]:
        resolve_item_resolution(item)
    refresh_search_summary(row)

    final = row["final"]
    primary = row["primary"]
    items = row["search"]["items"]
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
        row["record_completed"] = False
        row["last_updated_at"] = final["last_built_at"]
        final["word_metrics"] = compute_word_metrics_per_sample(row, False, [])
        return

    invalid_primary_agents = [
        agent_id
        for agent_id in get_primary_required_agent_ids(row)
        if not bool((primary.get("agent_outputs") or {}).get(agent_id, {}).get("is_valid"))
    ]
    final["invalid_primary_agents"] = invalid_primary_agents
    if invalid_primary_agents:
        final["status"] = "invalid_primary"
        final["resolved_unsure_spans"] = []
        final["final_spans"] = []
        final["pending_item_ids"] = []
        final["resolved_keep_item_ids"] = []
        final["resolved_drop_item_ids"] = []
        row["record_completed"] = True
        row["last_updated_at"] = final["last_built_at"]
        final["word_metrics"] = compute_word_metrics_per_sample(row, False, [])
        return

    pending_search_items = [item["item_id"] for item in items if item["resolution"]["status"] == "pending_search"]
    pending_judger_items = [item["item_id"] for item in items if item["resolution"]["status"] == "pending_judger"]
    pending_api_items = [item["item_id"] for item in items if item["resolution"]["status"] == "pending_api"]
    resolved_keep_items = [item for item in items if item["resolution"]["status"] == "resolved" and item["resolution"]["decision"] == "RESOLVED_KEEP"]
    resolved_drop_items = [item for item in items if item["resolution"]["status"] == "resolved" and item["resolution"]["decision"] == "RESOLVED_DROP"]

    final["resolved_keep_item_ids"] = [item["item_id"] for item in resolved_keep_items]
    final["resolved_drop_item_ids"] = [item["item_id"] for item in resolved_drop_items]
    final["resolved_unsure_spans"] = _sort_and_dedup_spans(
        str(row.get("mt", "") or ""),
        [str(item.get("error_mt", "") or "") for item in resolved_keep_items],
    )

    if pending_search_items:
        final["status"] = "pending_search"
        final["final_spans"] = []
        final["pending_item_ids"] = pending_search_items
        row["record_completed"] = False
    elif pending_judger_items:
        final["status"] = "pending_judger"
        final["final_spans"] = []
        final["pending_item_ids"] = pending_judger_items
        row["record_completed"] = False
    elif pending_api_items:
        final["status"] = "pending_api"
        final["final_spans"] = []
        final["pending_item_ids"] = pending_api_items
        row["record_completed"] = False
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


def persist_updated_rows(
    checkpoint_path: str,
    trace_path: str,
    all_rows: Sequence[Dict[str, Any]],
    updated_indices: Sequence[int],
    stage: str,
    message: str,
) -> None:
    unique_indices = sorted({int(idx) for idx in updated_indices})
    if not unique_indices:
        return
    rows = [all_rows[idx] for idx in unique_indices]
    append_jsonl(checkpoint_path, rows)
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
        for row in rows
    ]
    append_jsonl(trace_path, trace_rows)


def rewrite_latest_output(output_path: str, rows: Sequence[Dict[str, Any]]) -> None:
    save_jsonl(output_path, rows)


def summarize_rows(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    status_counter = Counter(str((row.get("final") or {}).get("status", "unknown")) for row in rows)
    sample_count = len(rows)
    record_completed_count = sum(1 for row in rows if bool(row.get("record_completed")))
    unresolved_items = sum(len((row.get("final") or {}).get("pending_item_ids") or []) for row in rows)
    total_items = sum(len(((row.get("search") or {}).get("items") or [])) for row in rows)
    resolved_keep_items = sum(len((row.get("final") or {}).get("resolved_keep_item_ids") or []) for row in rows)
    resolved_drop_items = sum(len((row.get("final") or {}).get("resolved_drop_item_ids") or []) for row in rows)
    if status_counter.get("pending_primary", 0) > 0:
        next_pending_stage = "primary"
    elif status_counter.get("pending_search", 0) > 0:
        next_pending_stage = "search"
    elif status_counter.get("pending_judger", 0) > 0:
        next_pending_stage = "judger"
    elif status_counter.get("pending_api", 0) > 0:
        next_pending_stage = "advanced_api"
    elif status_counter.get("invalid_primary", 0) > 0:
        next_pending_stage = "invalid_primary_review"
    else:
        next_pending_stage = "done"
    return {
        "sample_count": sample_count,
        "record_completed_count": record_completed_count,
        "pending_sample_count": sample_count - record_completed_count,
        "next_pending_stage": next_pending_stage,
        "final_status_counts": dict(status_counter),
        "local_non_api_flow_complete": local_non_api_flow_is_complete(rows),
        "primary_complete_count": sum(1 for row in rows if bool((row.get("primary") or {}).get("complete"))),
        "primary_valid_count": sum(1 for row in rows if bool((row.get("primary") or {}).get("all_agents_valid"))),
        "search_initialized_count": sum(1 for row in rows if bool((row.get("search") or {}).get("initialized"))),
        "search_complete_count": sum(1 for row in rows if bool((row.get("search") or {}).get("complete"))),
        "total_unsure_item_count": total_items,
        "resolved_keep_item_count": resolved_keep_items,
        "resolved_drop_item_count": resolved_drop_items,
        "unresolved_item_count": unresolved_items,
    }


def build_metrics_payload(output_path: str, rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    metric_items = [
        {
            "sample": row,
            "is_valid": str((row.get("final") or {}).get("status", "")) == "final",
            "spans": list((row.get("final") or {}).get("final_spans") or []),
        }
        for row in rows
    ]
    dataset_metrics, _ = compute_word_metrics_dataset(metric_items)
    status_summary = summarize_rows(rows)
    return {
        "metric_name": "multi_agent_qe_direct_pipeline",
        "generated_at": utcnow_iso(),
        "output_path": output_path,
        "summary": status_summary,
        "word_level": dataset_metrics,
    }


def write_state(
    state_path: str,
    *,
    output_path: str,
    checkpoint_path: str,
    trace_path: str,
    metrics_path: str,
    input_path: str,
    mode: str,
    resume: bool,
    run_started_at: str,
    run_finished_at: str,
    advanced_api_info: Optional[Dict[str, Any]],
    rows: Sequence[Dict[str, Any]],
) -> None:
    payload = {
        "generated_at": utcnow_iso(),
        "run_started_at": run_started_at,
        "run_finished_at": run_finished_at,
        "input_path": input_path,
        "output_path": output_path,
        "checkpoint_path": checkpoint_path,
        "trace_path": trace_path,
        "advanced_batch_state_path": derive_advanced_batch_state_path(output_path),
        "metrics_path": metrics_path,
        "mode": mode,
        "resume": resume,
        "advanced_api": advanced_api_info or {},
        "summary": summarize_rows(rows),
    }
    save_json(state_path, payload)


def ensure_search_items_initialized(
    row: Dict[str, Any],
    *,
    item_builder,
) -> bool:
    if not bool((row.get("primary") or {}).get("all_agents_valid")):
        return False
    if bool((row.get("search") or {}).get("initialized")):
        return False
    existing_items_by_id = {
        str(item.get("item_id", "") or ""): ensure_item_schema(item)
        for item in ((row.get("search") or {}).get("items") or [])
        if isinstance(item, dict)
    }
    items = []
    for base_item in extract_primary_unsure_items(row):
        item_id = str(base_item["item_id"])
        existing = existing_items_by_id.get(item_id, {})
        items.append(item_builder(row=row, base_item=base_item, existing_item=existing))
    row["search"]["items"] = [ensure_item_schema(item) for item in items]
    row["search"]["initialized"] = True
    refresh_search_summary(row)
    refresh_final_summary(row)
    return True


def collect_pending_filter_items(rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out = []
    for row in rows:
        if not bool((row.get("primary") or {}).get("all_agents_valid")):
            continue
        for item in ((row.get("search") or {}).get("items") or []):
            if bool((item.get("lookup") or {}).get("any_hit")) and not filter_state_is_final(item):
                out.append(item)
    return out


def collect_pending_judger_items(rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out = []
    for row in rows:
        for item in ((row.get("search") or {}).get("items") or []):
            if str(((item.get("routing") or {}).get("branch") or "")) != "judger":
                continue
            if not judger_state_is_final(item):
                out.append(item)
    return out


def collect_pending_api_items(rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out = []
    for row in rows:
        for item in ((row.get("search") or {}).get("items") or []):
            resolution = item.get("resolution") or {}
            if str(resolution.get("status", "") or "") == "pending_api":
                out.append(item)
    return out


def update_rows_after_item_changes(all_rows: Sequence[Dict[str, Any]], changed_sample_indices: Set[int]) -> None:
    for sample_index in changed_sample_indices:
        refresh_search_summary(all_rows[sample_index])
        refresh_final_summary(all_rows[sample_index])


def local_non_api_flow_is_complete(rows: Sequence[Dict[str, Any]]) -> bool:
    if not rows:
        return False
    return all(
        str((row.get("final") or {}).get("status", "unknown")) not in LOCAL_PENDING_STATUSES
        for row in rows
    )


def extend_invalid_primary_attempt_budget(
    rows: Sequence[Dict[str, Any]],
    extra_attempts: int = MAX_PARSE_ATTEMPTS,
) -> List[int]:
    updated_indices: List[int] = []
    extra_attempts = max(1, int(extra_attempts))
    for sample_index, row in enumerate(rows):
        if str((row.get("final") or {}).get("status", "")) != "invalid_primary":
            continue
        agent_outputs = ((row.get("primary") or {}).get("agent_outputs") or {})
        row_changed = False
        for spec in AGENT_SPECS:
            agent_output = agent_outputs.get(spec["agent_id"]) or {}
            if bool(agent_output.get("is_valid")):
                continue
            try:
                attempt_count = int(agent_output.get("attempt_count", 0))
            except Exception:
                attempt_count = 0
            try:
                max_attempt_count = int(agent_output.get("max_attempt_count", MAX_PARSE_ATTEMPTS))
            except Exception:
                max_attempt_count = MAX_PARSE_ATTEMPTS
            max_attempt_count = max(1, max_attempt_count)
            if attempt_count >= max_attempt_count:
                agent_output["max_attempt_count"] = attempt_count + extra_attempts
                row_changed = True
        if row_changed:
            row["record_completed"] = False
            refresh_final_summary(row)
            updated_indices.append(sample_index)
    return updated_indices
