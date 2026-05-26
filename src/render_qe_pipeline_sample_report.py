#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import html
import json
import os
import re
import textwrap
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


AGENT_ORDER = ["omission", "grammatical", "factual", "term", "loanword"]
AGENT_LABELS = {
    "omission": "Omission",
    "grammatical": "Grammatical",
    "factual": "Fact",
    "term": "Term",
    "loanword": "Loanword",
}
SAMPLE_ID_KEYS = ("sample_id", "id", "uid", "index", "idx")
MULTISPACE_RE = re.compile(r"\s+")
FLOW_NODE_SPECS = {
    "omission": {"x": 80, "y": 60, "w": 220, "h": 96},
    "grammatical": {"x": 420, "y": 60, "w": 220, "h": 96},
    "factual": {"x": 20, "y": 240, "w": 220, "h": 96},
    "term": {"x": 300, "y": 240, "w": 220, "h": 96},
    "loanword": {"x": 580, "y": 240, "w": 220, "h": 96},
    "search": {"x": 300, "y": 420, "w": 220, "h": 96},
    "filter": {"x": 510, "y": 560, "w": 160, "h": 104},
    "judger": {"x": 740, "y": 540, "w": 180, "h": 104},
    "advanced": {"x": 20, "y": 630, "w": 260, "h": 112},
    "aggregator": {"x": 1000, "y": 120, "w": 300, "h": 520},
}
FLOW_EDGE_SPECS = [
    {"id": "omission_to_aggregator", "points": "190,60 190,25 1160,25 1160,120"},
    {"id": "grammatical_to_aggregator", "points": "530,60 530,40 1210,40 1210,120"},
    {"id": "factual_to_aggregator", "points": "130,336 130,370 980,370 980,390 1000,390"},
    {"id": "term_to_aggregator", "points": "410,336 410,370 980,370 980,390 1000,390"},
    {"id": "loanword_to_aggregator", "points": "690,336 690,370 980,370 980,390 1000,390"},
    {"id": "factual_to_search", "points": "130,336 130,390 410,390 410,420"},
    {"id": "term_to_search", "points": "410,336 410,420"},
    {"id": "loanword_to_search", "points": "690,336 690,390 410,390 410,420"},
    {
        "id": "search_to_filter",
        "points": "520,468 600,468 600,560",
        "label": "hit",
        "label_x": 548,
        "label_y": 448,
    },
    {
        "id": "search_to_advanced",
        "points": "300,468 170,468 170,630",
        "label": "non-hit",
        "label_x": 186,
        "label_y": 448,
    },
    {
        "id": "filter_to_judger",
        "points": "670,588 740,588",
        "label": "useful",
        "label_x": 685,
        "label_y": 568,
    },
    {
        "id": "filter_to_advanced",
        "points": "510,588 370,588 370,686 280,686",
        "label": "useless",
        "label_x": 380,
        "label_y": 568,
    },
    {
        "id": "judger_to_aggregator",
        "points": "920,576 980,576 980,430 1000,430",
        "label": "resolved",
        "label_x": 930,
        "label_y": 556,
    },
    {
        "id": "judger_to_advanced",
        "points": "830,612 830,686 280,686",
        "label": "unresolved",
        "label_x": 736,
        "label_y": 666,
    },
    {"id": "advanced_to_aggregator", "points": "280,686 980,686 980,520 1000,520"},
]
FINAL_SPAN_COLOR = "#c7f9cc"
SURE_SPAN_COLOR = "#dbeafe"
PENDING_SPAN_COLOR = "#fef3c7"
DROP_SPAN_COLOR = "#fee2e2"
NEUTRAL_SPAN_COLOR = "#e5e7eb"
ITEM_COLORS = [
    "#fee2e2",
    "#dbeafe",
    "#dcfce7",
    "#fef3c7",
    "#f3e8ff",
    "#fce7f3",
    "#cffafe",
    "#e5e7eb",
]
DIAGNOSTIC_PATTERNS = [
    "The user says:",
    "Source:",
    "The source sentence",
    "Step 1:",
    "factual consistency checker",
    "output must be a single error",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render one QE pipeline sample as an HTML report with a flowchart SVG."
    )
    parser.add_argument("--output_path", type=str, required=True, help="pipeline output jsonl path")
    parser.add_argument("--sample_id", type=str, required=True, help="sample_id or numeric sample_index")
    parser.add_argument("--html_path", type=str, default="", help="html output path")
    parser.add_argument("--svg_path", type=str, default="", help="standalone svg output path")
    return parser.parse_args()


def esc(text: Any) -> str:
    return html.escape(str(text if text is not None else ""))


def to_pretty_json(obj: Any) -> str:
    try:
        return json.dumps(obj, ensure_ascii=False, indent=2)
    except Exception:
        return str(obj)


def collapse_whitespace(text: str) -> str:
    return MULTISPACE_RE.sub(" ", (text or "").strip())


def _nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text or "")


def _find_with_nfc(text: str, sub: str, start: int = 0) -> int:
    text_raw = text or ""
    sub_raw = sub or ""
    if not sub_raw:
        return -1
    raw_pos = text_raw.find(sub_raw, start)
    if raw_pos >= 0:
        return raw_pos
    return _nfc(text_raw).find(_nfc(sub_raw), start)


def clip_text(text: Any, max_len: int = 44) -> str:
    raw = collapse_whitespace(str(text if text is not None else ""))
    if not raw:
        return ""
    return textwrap.shorten(raw, width=max_len, placeholder="...")


def split_field_to_list(value: Any) -> List[str]:
    if isinstance(value, list):
        return [str(x) for x in value]
    if isinstance(value, str):
        return value.split()
    return []


def safe_file_stem(text: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_.-]+", "_", str(text).strip()) or "sample"


def get_result_id(obj: Dict[str, Any], line_index: int) -> str:
    for key in SAMPLE_ID_KEYS:
        value = obj.get(key)
        if value is not None and str(value).strip():
            return str(value)
    sample_index = obj.get("sample_index")
    if sample_index is not None and str(sample_index).strip():
        return f"idx_{sample_index}"
    return f"line_{line_index}"


def load_latest_jsonl_map(path: str) -> Dict[str, Dict[str, Any]]:
    latest: Dict[str, Dict[str, Any]] = {}
    if not os.path.exists(path):
        return latest

    with open(path, "r", encoding="utf-8") as f:
        for line_index, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(obj, dict):
                continue
            latest[get_result_id(obj, line_index)] = obj
    return latest


def resolve_sample_id(latest_map: Dict[str, Dict[str, Any]], sample_id: str) -> Optional[str]:
    if sample_id in latest_map:
        return sample_id

    stripped = sample_id.strip()
    if stripped.isdigit():
        idx_key = f"idx_{stripped}"
        if idx_key in latest_map:
            return idx_key

    for sid, row in latest_map.items():
        if str(row.get("sample_id", "")).strip() == stripped:
            return sid
    return None


def make_badge(text: str, cls: str = "") -> str:
    class_attr = f"badge {cls}".strip()
    return f'<span class="{esc(class_attr)}">{esc(text)}</span>'


def render_badge_list(values: Sequence[str], cls: str = "") -> str:
    if not values:
        return '<div class="meta">None</div>'
    return f'<div class="badge-row">{"".join(make_badge(value, cls) for value in values)}</div>'


def render_json_details(title: str, obj: Any, open_default: bool = False) -> str:
    open_attr = " open" if open_default else ""
    return (
        f"<details{open_attr}>"
        f"<summary>{esc(title)}</summary>"
        f"<pre>{esc(to_pretty_json(obj))}</pre>"
        f"</details>"
    )


def render_key_value_table(rows: Sequence[Tuple[str, Any]]) -> str:
    rendered_rows = []
    for key, value in rows:
        if value in ("", None, [], {}):
            continue
        rendered_rows.append(f"<tr><th>{esc(key)}</th><td>{esc(value)}</td></tr>")
    if not rendered_rows:
        return '<div class="meta">No structured fields.</div>'
    return f'<table class="kv-table">{"".join(rendered_rows)}</table>'


def render_lookup_result(result: Dict[str, Any]) -> str:
    rows = [
        ("FOUND", result.get("FOUND")),
        ("dict", result.get("dict", "")),
        ("word", result.get("word", "")),
        ("definition", result.get("definition", "")),
        ("pos", result.get("pos", "")),
        ("tags", result.get("tags", "")),
        ("example", result.get("example", "")),
    ]
    return render_key_value_table(rows)


def render_lookup_side(title: str, info: Dict[str, Any]) -> str:
    hit_type = str(info.get("hit_type", "none") or "none")
    badge_cls = {
        "exact": "good",
        "non_exact": "warn",
        "none": "bad",
    }.get(hit_type, "")
    return f"""
    <section class="inner-card">
      <div class="row between wrap">
        <h4>{esc(title)}</h4>
        {make_badge(hit_type, badge_cls)}
      </div>
      <div class="meta">query={esc(info.get('query', ''))} | normalized={esc(info.get('normalized_query', ''))}</div>
      <div class="meta">language={esc(info.get('language', ''))} | exact_hit={esc(info.get('exact_hit'))} | hit={esc(info.get('hit'))}</div>
      {render_lookup_result(info.get("result") or {})}
    </section>
    """


def iter_agent_outputs(row: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    return (row.get("primary") or {}).get("agent_outputs") or {}


def iter_search_items(row: Dict[str, Any]) -> List[Dict[str, Any]]:
    items = (row.get("search") or {}).get("items") or []
    return [item for item in items if isinstance(item, dict)]


def listify(value: Any) -> List[Any]:
    if isinstance(value, list):
        return value
    if value in ("", None):
        return []
    return [value]


def summarize_primary(row: Dict[str, Any]) -> Dict[str, Any]:
    agent_outputs = iter_agent_outputs(row)
    summary: Dict[str, Any] = {
        "total_agents": 0,
        "valid_agents": 0,
        "invalid_agents": 0,
        "sure_item_count": 0,
        "unsure_item_count": 0,
        "sure_span_count": 0,
        "invalid_agent_ids": [],
    }
    for agent_id in AGENT_ORDER:
        info = agent_outputs.get(agent_id) or {}
        if not info:
            continue
        summary["total_agents"] += 1
        if bool(info.get("is_valid")):
            summary["valid_agents"] += 1
        else:
            summary["invalid_agents"] += 1
            summary["invalid_agent_ids"].append(agent_id)
        summary["sure_item_count"] += len(listify(info.get("sure_items")))
        summary["unsure_item_count"] += len(listify(info.get("unsure_items")))
        summary["sure_span_count"] += len(listify(info.get("sure_mt_spans")))
    return summary


def summarize_search(row: Dict[str, Any]) -> Dict[str, Any]:
    items = iter_search_items(row)
    summary: Counter[str] = Counter()
    for item in items:
        summary["total"] += 1
        lookup = item.get("lookup") or {}
        bucket = str(lookup.get("item_hit_bucket", "none") or "none")
        summary[f"lookup_{bucket}"] += 1
        if bool(lookup.get("any_hit")):
            summary["lookup_hit"] += 1
        else:
            summary["lookup_miss"] += 1

        filter_agent = item.get("filter_agent") or {}
        if bool(filter_agent.get("asked")):
            summary["filter_asked"] += 1
        filter_decision = str(filter_agent.get("decision", "") or "")
        if filter_decision:
            summary[f"filter_{filter_decision.lower()}"] += 1
        if bool(filter_agent.get("is_valid")):
            summary["filter_valid"] += 1
        elif bool(filter_agent):
            summary["filter_invalid"] += 1

        routing = item.get("routing") or {}
        branch = str(routing.get("branch", "") or "")
        reason = str(routing.get("reason", "") or "")
        if branch:
            summary[f"route_{branch}"] += 1
        if reason:
            summary[f"route_reason_{reason}"] += 1

        judger = item.get("judger") or {}
        if bool(judger.get("is_valid")):
            summary["judger_valid"] += 1
        elif bool(judger):
            summary["judger_invalid"] += 1
        judger_decision = str(judger.get("decision", "") or "")
        if judger_decision:
            summary[f"judger_{judger_decision.lower()}"] += 1
        evidence_useful = str(judger.get("evidence_useful", "") or "")
        if evidence_useful:
            summary[f"judger_evidence_{evidence_useful.lower()}"] += 1

        advanced = item.get("advanced") or {}
        if bool(advanced.get("attempt_count")):
            summary["advanced_attempted"] += 1
        if bool(advanced.get("is_valid")):
            summary["advanced_valid"] += 1
        elif bool(advanced):
            summary["advanced_invalid"] += 1
        parse_mode = str(advanced.get("parse_mode", "") or "")
        if parse_mode:
            summary[f"advanced_mode_{parse_mode}"] += 1
        advanced_status = str(advanced.get("status", "") or "")
        if advanced_status:
            summary[f"advanced_status_{advanced_status}"] += 1
        advanced_decision = str(advanced.get("decision", "") or "")
        if advanced_decision:
            summary[f"advanced_{advanced_decision.lower()}"] += 1

        resolution = item.get("resolution") or {}
        status = str(resolution.get("status", "") or "")
        source = str(resolution.get("source", "") or "")
        decision = str(resolution.get("decision", "") or "")
        if status:
            summary[f"resolution_{status}"] += 1
        if source:
            summary[f"resolution_source_{source}"] += 1
        if decision:
            summary[f"resolution_decision_{decision.lower()}"] += 1
    return dict(summary)


def summarize_row(row: Dict[str, Any]) -> Dict[str, Any]:
    primary_summary = summarize_primary(row)
    search_summary = summarize_search(row)
    final = row.get("final") or {}
    return {
        "sample_index": row.get("sample_index"),
        "record_completed": row.get("record_completed"),
        "final_status": final.get("status", ""),
        "primary_valid_agents": primary_summary["valid_agents"],
        "primary_invalid_agents": primary_summary["invalid_agents"],
        "primary_unsure_items": primary_summary["unsure_item_count"],
        "primary_sure_spans": primary_summary["sure_span_count"],
        "search_items": search_summary.get("total", 0),
        "lookup_hit": search_summary.get("lookup_hit", 0),
        "lookup_miss": search_summary.get("lookup_miss", 0),
        "route_judger": search_summary.get("route_judger", 0),
        "route_advanced": search_summary.get("route_advanced", 0),
        "resolved_queryless": search_summary.get("resolution_source_queryless", 0),
        "resolved_advanced": search_summary.get("resolution_source_advanced", 0),
        "pending_api": len(listify(final.get("pending_item_ids"))),
        "resolved_keep": len(listify(final.get("resolved_keep_item_ids"))),
        "resolved_drop": len(listify(final.get("resolved_drop_item_ids"))),
        "final_span_count": len(listify(final.get("final_spans"))),
    }


def infer_item_agent_id(item: Dict[str, Any]) -> str:
    agent_id = str(item.get("agent_id", "") or "").strip()
    if agent_id:
        return agent_id
    item_id = str(item.get("item_id", "") or "")
    parts = item_id.split("::")
    if len(parts) >= 2 and parts[1].strip():
        return parts[1].strip()
    return "unknown"


def summarize_repetition_markers(text: str) -> List[Tuple[str, int]]:
    raw = str(text or "")
    markers: List[Tuple[str, int]] = []
    for pattern in DIAGNOSTIC_PATTERNS:
        count = raw.count(pattern)
        if count > 0:
            markers.append((pattern, count))
    markers.sort(key=lambda item: (-item[1], item[0]))
    return markers


def fmt_ratio(num: int, den: int) -> str:
    if den <= 0:
        return "0"
    return f"{num / den:.2f}"


def build_anomaly_summary(row: Dict[str, Any]) -> Dict[str, Any]:
    items = iter_search_items(row)
    primary_outputs = iter_agent_outputs(row)
    mt_tokens = split_field_to_list(row.get("mt_tok"))
    if not mt_tokens:
        mt_tokens = str(row.get("mt", "") or "").split()

    agent_counts: Counter[str] = Counter()
    lookup_counts: Counter[str] = Counter()
    route_counts: Counter[str] = Counter()
    resolution_counts: Counter[str] = Counter()
    for item in items:
        agent_counts[infer_item_agent_id(item)] += 1
        lookup_counts[str(((item.get("lookup") or {}).get("item_hit_bucket") or "none")).strip() or "none"] += 1
        route = str(((item.get("routing") or {}).get("branch") or "")).strip()
        if route:
            route_counts[route] += 1
        resolution = str(((item.get("resolution") or {}).get("status") or "")).strip()
        if resolution:
            resolution_counts[resolution] += 1

    dominant_agent = agent_counts.most_common(1)[0][0] if agent_counts else ""
    dominant_info = primary_outputs.get(dominant_agent) or {}
    raw_response = str(dominant_info.get("raw_response", "") or "")
    final_response = str(dominant_info.get("final_response", "") or "")
    return {
        "mt_token_count": len(mt_tokens),
        "search_item_count": len(items),
        "search_item_density": fmt_ratio(len(items), len(mt_tokens)),
        "agent_counts": list(agent_counts.most_common()),
        "lookup_counts": list(lookup_counts.most_common()),
        "route_counts": list(route_counts.most_common()),
        "resolution_counts": list(resolution_counts.most_common()),
        "dominant_agent": dominant_agent,
        "dominant_agent_label": AGENT_LABELS.get(dominant_agent, dominant_agent.title() if dominant_agent else ""),
        "dominant_agent_count": agent_counts.get(dominant_agent, 0),
        "dominant_sure_count": len(listify(dominant_info.get("sure_items"))),
        "dominant_unsure_count": len(listify(dominant_info.get("unsure_items"))),
        "dominant_attempt_count": dominant_info.get("attempt_count"),
        "dominant_is_valid": dominant_info.get("is_valid"),
        "raw_response_len": len(raw_response),
        "final_response_len": len(final_response),
        "raw_markers": summarize_repetition_markers(raw_response),
        "final_markers": summarize_repetition_markers(final_response),
    }


def render_counter_badges(counter_items: Sequence[Tuple[str, int]], cls: str = "") -> str:
    if not counter_items:
        return '<div class="meta">None</div>'
    badges = []
    for name, count in counter_items:
        label = f"{name}={count}"
        badges.append(make_badge(label, cls))
    return f'<div class="badge-row">{"".join(badges)}</div>'


def render_anomaly_diagnostics(row: Dict[str, Any]) -> str:
    diag = build_anomaly_summary(row)
    if diag["search_item_count"] <= 0:
        return ""

    interesting_bits: List[str] = []
    if diag["dominant_agent"]:
        interesting_bits.append(
            f"{diag['dominant_agent_label']} contributed {diag['dominant_agent_count']} / {diag['search_item_count']} search items"
        )
    if diag["mt_token_count"] > 0:
        interesting_bits.append(
            f"{diag['search_item_count']} items on {diag['mt_token_count']} MT tokens ({diag['search_item_density']} items/token)"
        )
    lookup_counts = dict(diag["lookup_counts"])
    if lookup_counts.get("none", 0) == diag["search_item_count"]:
        interesting_bits.append("all unsure items were lookup misses")
    route_counts = dict(diag["route_counts"])
    if route_counts.get("advanced", 0) == diag["search_item_count"]:
        interesting_bits.append("all unsure items were routed straight to Advanced LLM")
    resolution_counts = dict(diag["resolution_counts"])
    if resolution_counts.get("pending_api", 0) == diag["search_item_count"]:
        interesting_bits.append("none of them were resolved locally yet")

    overview = " | ".join(interesting_bits)
    agent_share = f"{diag['dominant_agent_count']} / {diag['search_item_count']}"
    dominant_sure_unsure = f"{diag['dominant_sure_count']} / {diag['dominant_unsure_count']}"
    dominant_attempt_valid = f"{diag['dominant_attempt_count']} / {diag['dominant_is_valid']}"

    return f"""
    <section class="card">
      <h2>Anomaly Diagnostics</h2>
      <div class="meta">{esc(overview)}</div>
      <div class="summary-grid">
        <div class="summary-box"><span class="k">Dominant Agent</span><span class="v">{esc(diag['dominant_agent_label'] or '-')}</span></div>
        <div class="summary-box"><span class="k">Agent Share</span><span class="v">{esc(agent_share)}</span></div>
        <div class="summary-box"><span class="k">MT Tokens</span><span class="v">{esc(diag['mt_token_count'])}</span></div>
        <div class="summary-box"><span class="k">Items / MT Token</span><span class="v">{esc(diag['search_item_density'])}</span></div>
        <div class="summary-box"><span class="k">Dominant Sure / Unsure</span><span class="v">{esc(dominant_sure_unsure)}</span></div>
        <div class="summary-box"><span class="k">Dominant Attempt / Valid</span><span class="v">{esc(dominant_attempt_valid)}</span></div>
        <div class="summary-box"><span class="k">Raw Response Chars</span><span class="v">{esc(diag['raw_response_len'])}</span></div>
        <div class="summary-box"><span class="k">Final Response Chars</span><span class="v">{esc(diag['final_response_len'])}</span></div>
      </div>
      <div class="three-col">
        <section class="inner-card">
          <h4>Search Item Sources</h4>
          {render_counter_badges(diag["agent_counts"], "warn")}
        </section>
        <section class="inner-card">
          <h4>Lookup / Route / Resolution</h4>
          <div class="meta">lookup</div>
          {render_counter_badges(diag["lookup_counts"])}
          <div class="meta" style="margin-top:8px;">route</div>
          {render_counter_badges(diag["route_counts"])}
          <div class="meta" style="margin-top:8px;">resolution</div>
          {render_counter_badges(diag["resolution_counts"])}
        </section>
        <section class="inner-card">
          <h4>Prompt Echo Markers</h4>
          <div class="meta">raw_response</div>
          {render_counter_badges(diag["raw_markers"][:6], "bad")}
          <div class="meta" style="margin-top:8px;">final_response</div>
          {render_counter_badges(diag["final_markers"][:6], "bad")}
        </section>
      </div>
      <div class="meta" style="margin-top:10px;">These markers are only heuristics, but very high counts usually mean the model is echoing instructions or looping through prompt text instead of producing a compact factual-error list.</div>
    </section>
    """


def item_resolution_label(item: Dict[str, Any]) -> str:
    resolution = item.get("resolution") or {}
    decision = str(resolution.get("decision", "") or "")
    status = str(resolution.get("status", "") or "")
    source = str(resolution.get("source", "") or "")
    if decision:
        if source:
            return f"{decision} via {source}"
        return decision
    if status:
        if source:
            return f"{status} via {source}"
        return status
    return "unresolved"


def item_display_color(item: Dict[str, Any], index: int) -> str:
    resolution = item.get("resolution") or {}
    decision = str(resolution.get("decision", "") or "")
    status = str(resolution.get("status", "") or "")
    if decision == "RESOLVED_KEEP":
        return FINAL_SPAN_COLOR
    if decision == "RESOLVED_DROP":
        return DROP_SPAN_COLOR
    if status == "pending_api":
        return PENDING_SPAN_COLOR
    return ITEM_COLORS[index % len(ITEM_COLORS)]


def collect_mt_highlight_entries(row: Dict[str, Any]) -> List[Dict[str, Any]]:
    entries: List[Dict[str, Any]] = []
    final = row.get("final") or {}
    seen = set()

    for span in listify(final.get("sure_spans")):
        span_text = collapse_whitespace(str(span))
        if not span_text:
            continue
        key = ("sure", span_text)
        if key in seen:
            continue
        seen.add(key)
        entries.append(
            {
                "span": span_text,
                "label": f"Sure span: {span_text}",
                "color": SURE_SPAN_COLOR,
            }
        )

    for index, item in enumerate(iter_search_items(row)):
        span_text = collapse_whitespace(str(item.get("error_mt", "") or ""))
        if not span_text:
            continue
        label = (
            f"Unsure #{index + 1} {item.get('agent_id', '')}: "
            f"{span_text} | {item_resolution_label(item)}"
        )
        entries.append(
            {
                "span": span_text,
                "label": label,
                "color": item_display_color(item, index),
            }
        )

    for span in listify(final.get("resolved_unsure_spans")):
        span_text = collapse_whitespace(str(span))
        if not span_text:
            continue
        key = ("resolved_unsure", span_text)
        if key in seen:
            continue
        seen.add(key)
        entries.append(
            {
                "span": span_text,
                "label": f"Resolved unsure span: {span_text}",
                "color": FINAL_SPAN_COLOR,
            }
        )
    return entries


def collect_highlight_intervals(text: str, entries: Sequence[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    text_n = _nfc(text)
    intervals: List[Dict[str, Any]] = []
    unmatched: List[Dict[str, Any]] = []
    for index, entry in enumerate(entries):
        span = collapse_whitespace(str(entry.get("span", "") or ""))
        if not span:
            unmatched.append({"index": index, "label": entry.get("label", ""), "span": span})
            continue
        start = _find_with_nfc(text_n, _nfc(span))
        if start < 0:
            unmatched.append({"index": index, "label": entry.get("label", ""), "span": span})
            continue
        intervals.append(
            {
                "index": index,
                "start": start,
                "end": start + len(_nfc(span)),
                "label": entry.get("label", span),
                "color": entry.get("color", NEUTRAL_SPAN_COLOR),
            }
        )
    return intervals, unmatched


def render_mt_highlight(row: Dict[str, Any]) -> Tuple[str, str]:
    mt = str(row.get("mt", "") or "")
    entries = collect_mt_highlight_entries(row)
    if not entries:
        return f'<div class="mt-highlight">{esc(mt)}</div>', ""

    intervals, unmatched = collect_highlight_intervals(mt, entries)
    if not intervals:
        unmatched_html = ""
        if unmatched:
            unmatched_html = '<div class="meta">Unmatched spans: ' + esc(", ".join(x["label"] for x in unmatched)) + "</div>"
        return f'<div class="mt-highlight">{esc(mt)}</div>{unmatched_html}', ""

    mt_n = _nfc(mt)
    boundaries = {0, len(mt_n)}
    for interval in intervals:
        boundaries.add(interval["start"])
        boundaries.add(interval["end"])
    points = sorted(boundaries)

    segments: List[str] = []
    for left, right in zip(points[:-1], points[1:]):
        if left >= right:
            continue
        segment = mt_n[left:right]
        active = [it for it in intervals if it["start"] <= left and right <= it["end"]]
        if not active:
            segments.append(esc(segment))
            continue
        labels = " | ".join(item["label"] for item in active)
        style = f"background:{active[0]['color']};"
        cls = "hl overlap" if len(active) > 1 else "hl"
        segments.append(
            f'<span class="{cls}" style="{style}" title="{esc(labels)}">{esc(segment)}</span>'
        )

    legend_items = []
    for interval in intervals:
        legend_items.append(
            f'<span class="legend-item"><span class="legend-swatch" style="background:{interval["color"]};"></span>{esc(interval["label"])}</span>'
        )
    for item in unmatched:
        legend_items.append(
            f'<span class="legend-item"><span class="legend-swatch unmatched"></span>{esc("Unmatched: " + item["label"])}</span>'
        )
    return (
        f'<div class="mt-highlight">{"".join(segments)}</div>',
        f'<div class="legend">{"".join(legend_items)}</div>',
    )


def build_token_char_spans(mt: str, tokens: Sequence[str]) -> List[Tuple[int, int]]:
    spans: List[Tuple[int, int]] = []
    cursor = 0
    mt_n = _nfc(mt)
    for tok in tokens:
        token = tok or ""
        if not token:
            spans.append((-1, -1))
            continue
        pos = _find_with_nfc(mt_n, token, cursor)
        if pos == -1:
            pos = _find_with_nfc(mt_n, token, 0)
        if pos == -1:
            spans.append((-1, -1))
            continue
        start, end = pos, pos + len(_nfc(token))
        spans.append((start, end))
        cursor = end
    return spans


def render_gold_bad_overlay(row: Dict[str, Any]) -> Tuple[str, str]:
    mt = str(row.get("mt", "") or "")
    tokens = split_field_to_list(row.get("mt_tok"))
    if not tokens:
        tokens = mt.split()
    tags = split_field_to_list(row.get("tags"))
    token_spans = build_token_char_spans(mt, tokens)

    rendered: List[str] = []
    legend_bits = [
        '<span class="legend-item"><span class="legend-swatch gold-bad"></span>Gold BAD token from original test labels</span>'
    ]
    for idx, token in enumerate(tokens):
        is_bad = idx < len(tags) and str(tags[idx]).strip().upper() == "BAD"
        cls = ' class="gold-bad-token"' if is_bad else ""
        rendered.append(f"<span{cls}>{esc(token)}</span>")

    unmatched = [
        token
        for token, (start, end) in zip(tokens, token_spans)
        if start < 0 or end <= start
    ]
    if unmatched:
        legend_bits.append(
            f'<span class="legend-item"><span class="legend-swatch unmatched"></span>{esc("Unaligned token(s): " + ", ".join(unmatched[:8]))}</span>'
        )
    return (
        f'<div class="token-line">{" ".join(rendered)}</div>',
        f'<div class="legend">{"".join(legend_bits)}</div>',
    )


def build_flow_states(row: Dict[str, Any]) -> Dict[str, Any]:
    agent_outputs = iter_agent_outputs(row)
    items = iter_search_items(row)
    final = row.get("final") or {}
    edge_active = {spec["id"]: False for spec in FLOW_EDGE_SPECS}
    node_states: Dict[str, Dict[str, Any]] = {}

    for agent_id in AGENT_ORDER:
        info = agent_outputs.get(agent_id) or {}
        sure_items = listify(info.get("sure_items"))
        sure_spans = listify(info.get("sure_mt_spans"))
        sure_count = len(sure_items) if sure_items else len(sure_spans)
        unsure_count = len(listify(info.get("unsure_items")))
        is_active = bool(info) or sure_count > 0 or unsure_count > 0
        is_valid = bool(info.get("is_valid")) if info else False
        status = "idle"
        if is_active and is_valid:
            status = "success"
        elif is_active and not is_valid:
            status = "error"

        node_states[agent_id] = {
            "label": AGENT_LABELS[agent_id],
            "status": status,
            "active": is_active,
            "lines": [
                clip_text(f"attempt {info.get('attempt_count', 0)}/{info.get('max_attempt_count', '-')}", 24),
                clip_text(f"sure {sure_count} | unsure {unsure_count}", 24),
            ],
        }

        if sure_count > 0:
            edge_active[f"{agent_id}_to_aggregator"] = True
        if unsure_count > 0 and agent_id in {"factual", "term", "loanword"}:
            edge_active[f"{agent_id}_to_search"] = True

    lookup_hit_items = 0
    filter_asked = 0
    filter_useful = 0
    filter_useless = 0
    filter_invalid = 0
    judger_items = 0
    judger_resolved = 0
    judger_pending = 0
    advanced_items = 0
    advanced_resolved = 0
    advanced_pending = 0
    search_status = "idle"
    if items:
        search_status = "active"
    for item in items:
        lookup = item.get("lookup") or {}
        bucket = str(lookup.get("item_hit_bucket", "none") or "none")
        filter_agent = item.get("filter_agent") or {}
        routing = item.get("routing") or {}
        branch = str(routing.get("branch", "") or "")
        reason = str(routing.get("reason", "") or "")
        judger = item.get("judger") or {}
        advanced = item.get("advanced") or {}
        resolution = item.get("resolution") or {}

        if bucket != "none":
            lookup_hit_items += 1
            edge_active["search_to_filter"] = True
        else:
            edge_active["search_to_advanced"] = True

        if bool(filter_agent.get("asked")):
            filter_asked += 1
        filter_decision = str(filter_agent.get("decision", "") or "")
        if filter_decision == "USEFUL":
            filter_useful += 1
        elif filter_decision == "USELESS":
            filter_useless += 1
        if filter_agent and not bool(filter_agent.get("is_valid")):
            filter_invalid += 1

        used_advanced = False

        if branch == "judger":
            judger_items += 1
            edge_active["filter_to_judger"] = True
        elif branch == "advanced":
            used_advanced = True
            if reason == "filter_useful":
                edge_active["filter_to_judger"] = True
            if reason == "filter_useless":
                edge_active["filter_to_advanced"] = True
            if reason == "no_lookup_hit":
                edge_active["search_to_advanced"] = True

        resolution_status = str(resolution.get("status", "") or "")
        resolution_source = str(resolution.get("source", "") or "")
        if resolution_status == "resolved" and resolution_source == "queryless":
            judger_resolved += 1
            edge_active["judger_to_aggregator"] = True
        elif resolution_status == "pending_api" and branch == "judger":
            judger_pending += 1
            edge_active["judger_to_advanced"] = True
            used_advanced = True
        elif resolution_status == "resolved" and resolution_source == "advanced":
            advanced_resolved += 1
            edge_active["advanced_to_aggregator"] = True
            used_advanced = True
        elif resolution_status == "pending_api":
            advanced_pending += 1
            used_advanced = True

        if bool(advanced.get("attempt_count")) or str(advanced.get("raw_response", "") or "").strip():
            used_advanced = True

        if used_advanced:
            advanced_items += 1

    if items and filter_invalid == 0 and not final.get("pending_item_ids"):
        search_status = "success"
    elif final.get("pending_item_ids"):
        search_status = "pending"

    node_states["search"] = {
        "label": "Search",
        "status": search_status,
        "active": bool(items),
        "lines": [
            clip_text(f"items {len(items)}", 24),
            clip_text(f"hit {lookup_hit_items} | miss {max(len(items) - lookup_hit_items, 0)}", 24),
        ],
    }

    filter_status = "idle"
    if lookup_hit_items > 0:
        if filter_invalid > 0:
            filter_status = "error"
        else:
            filter_status = "success"
    node_states["filter"] = {
        "label": "Filter",
        "status": filter_status,
        "active": lookup_hit_items > 0 or filter_asked > 0,
        "lines": [
            clip_text(f"asked {filter_asked}", 20),
            clip_text(f"useful {filter_useful} | useless {filter_useless}", 28),
        ],
    }

    judger_status = "idle"
    if judger_items > 0:
        judger_status = "success"
        if judger_pending > 0:
            judger_status = "pending"
        elif any(not bool((item.get("judger") or {}).get("is_valid")) for item in items if str((item.get("routing") or {}).get("branch", "")) == "judger"):
            judger_status = "error"
    node_states["judger"] = {
        "label": "Judger",
        "status": judger_status,
        "active": judger_items > 0,
        "lines": [
            clip_text(f"items {judger_items}", 20),
            clip_text(f"resolved {judger_resolved} | pending {judger_pending}", 30),
        ],
    }

    final_status = str(final.get("status", "") or "")
    if final_status == "final" and advanced_resolved > 0:
        advanced_status = "success"
    elif final_status == "pending_api" or advanced_pending > 0:
        advanced_status = "pending"
    elif advanced_items > 0:
        advanced_status = "active"
    else:
        advanced_status = "idle"
    node_states["advanced"] = {
        "label": "Advanced LLM",
        "status": advanced_status,
        "active": advanced_items > 0 or final_status == "pending_api",
        "lines": [
            clip_text(f"items {advanced_items}", 22),
            clip_text(f"resolved {advanced_resolved} | pending {len(listify(final.get('pending_item_ids')))}", 34),
        ],
    }

    aggregator_status = "active"
    if final_status == "final":
        aggregator_status = "success"
    elif final_status == "pending_api":
        aggregator_status = "pending"
    elif final_status == "invalid_primary":
        aggregator_status = "error"
    node_states["aggregator"] = {
        "label": "Aggregator",
        "status": aggregator_status,
        "active": bool(final),
        "lines": [
            clip_text(f"status {final_status or 'unknown'}", 30),
            clip_text(f"final {len(listify(final.get('final_spans')))} | pending {len(listify(final.get('pending_item_ids')))}", 34),
            clip_text(f"keep {len(listify(final.get('resolved_keep_item_ids')))} | drop {len(listify(final.get('resolved_drop_item_ids')))}", 34),
        ],
    }

    return {"nodes": node_states, "edge_active": edge_active}


def render_flow_svg(row: Dict[str, Any]) -> str:
    flow = build_flow_states(row)
    parts = [
        '<svg viewBox="0 0 1360 780" role="img" aria-label="QE pipeline flowchart">',
        """
        <defs>
          <marker id="arrow-idle" markerWidth="10" markerHeight="10" refX="8" refY="5" orient="auto">
            <path d="M0,0 L10,5 L0,10 z" fill="#cbd5e1"></path>
          </marker>
          <marker id="arrow-active" markerWidth="10" markerHeight="10" refX="8" refY="5" orient="auto">
            <path d="M0,0 L10,5 L0,10 z" fill="#0f766e"></path>
          </marker>
          <style>
            .edge {
              fill: none;
              stroke: #cbd5e1;
              stroke-width: 4;
              stroke-linecap: round;
              stroke-linejoin: round;
              marker-end: url(#arrow-idle);
            }
            .edge.active {
              stroke: #0f766e;
              marker-end: url(#arrow-active);
            }
            .edge-label {
              fill: #475569;
              font-size: 18px;
              font-family: "Source Sans 3", "Noto Sans", sans-serif;
            }
            .edge-label.active {
              fill: #0f766e;
              font-weight: 700;
            }
            .node-label {
              fill: #0f172a;
              font-size: 22px;
              font-weight: 700;
              font-family: "Source Sans 3", "Noto Sans", sans-serif;
            }
            .node-meta {
              fill: #334155;
              font-size: 16px;
              font-family: "JetBrains Mono", "Fira Code", monospace;
            }
            .node.idle rect { fill: #f8fafc; stroke: #cbd5e1; }
            .node.active rect { fill: #dbeafe; stroke: #3b82f6; }
            .node.success rect { fill: #dcfce7; stroke: #16a34a; }
            .node.pending rect { fill: #fef3c7; stroke: #d97706; }
            .node.error rect { fill: #fee2e2; stroke: #dc2626; }
          </style>
        </defs>
        """,
        '<rect x="0" y="0" width="1360" height="780" rx="24" fill="#f8fafc"></rect>',
    ]

    for edge_spec in FLOW_EDGE_SPECS:
        active = bool(flow["edge_active"].get(edge_spec["id"]))
        cls = "edge active" if active else "edge"
        parts.append(f'<polyline class="{cls}" points="{edge_spec["points"]}"></polyline>')
        if edge_spec.get("label"):
            label_cls = "edge-label active" if active else "edge-label"
            parts.append(
                f'<text class="{label_cls}" x="{edge_spec["label_x"]}" y="{edge_spec["label_y"]}">{esc(edge_spec["label"])}</text>'
            )

    for node_id, spec in FLOW_NODE_SPECS.items():
        state = flow["nodes"][node_id]
        cls = f'node {state["status"]}'
        parts.append(f'<g class="{cls}">')
        parts.append(
            f'<rect x="{spec["x"]}" y="{spec["y"]}" width="{spec["w"]}" height="{spec["h"]}" rx="26" stroke-width="4"></rect>'
        )
        label_x = spec["x"] + spec["w"] / 2
        label_y = spec["y"] + 38
        parts.append(f'<text class="node-label" text-anchor="middle" x="{label_x}" y="{label_y}">{esc(state["label"])}</text>')
        for line_index, line in enumerate(state["lines"]):
            if not line:
                continue
            meta_y = label_y + 28 + line_index * 20
            parts.append(
                f'<text class="node-meta" text-anchor="middle" x="{label_x}" y="{meta_y}">{esc(line)}</text>'
            )
        parts.append("</g>")

    parts.append("</svg>")
    return "".join(parts)


def stage_badge_class(text: str) -> str:
    normalized = str(text or "").upper()
    if normalized in {"RESOLVED_KEEP", "USEFUL", "YES", "FINAL", "SUCCESS"}:
        return "good"
    if normalized in {"RESOLVED_DROP", "USELESS", "NO", "INVALID", "ERROR"}:
        return "bad"
    if normalized in {"PENDING_API", "PENDING", "ADVANCED", "JUDGER", "NON_EXACT"}:
        return "warn"
    return ""


def build_path_chips(item: Dict[str, Any]) -> List[Tuple[str, str]]:
    lookup = item.get("lookup") or {}
    filter_agent = item.get("filter_agent") or {}
    routing = item.get("routing") or {}
    judger = item.get("judger") or {}
    advanced = item.get("advanced") or {}
    resolution = item.get("resolution") or {}

    chips: List[Tuple[str, str]] = []
    chips.append((str(item.get("agent_id", "") or "agent"), ""))
    chips.append((f"search:{lookup.get('item_hit_bucket', 'none')}", stage_badge_class(str(lookup.get("item_hit_bucket", "none")))))
    if bool(filter_agent.get("asked")):
        filter_text = str(filter_agent.get("decision", "") or "FILTER")
        chips.append((f"filter:{filter_text}", stage_badge_class(filter_text)))
    route_text = str(routing.get("branch", "") or "-")
    if route_text:
        chips.append((f"route:{route_text}", stage_badge_class(route_text)))
    judger_decision = str(judger.get("decision", "") or "")
    if judger_decision:
        chips.append((f"judger:{judger_decision}", stage_badge_class(judger_decision)))
    advanced_decision = str(advanced.get("decision", "") or "")
    if advanced_decision:
        chips.append((f"advanced:{advanced_decision}", stage_badge_class(advanced_decision)))
    elif bool(advanced.get("attempt_count")) or str(advanced.get("raw_response", "") or "").strip():
        chips.append((f"advanced:{advanced.get('parse_mode', 'attempted')}", "warn"))
    resolution_text = str(resolution.get("decision", "") or resolution.get("status", "") or "unresolved")
    chips.append((f"final:{resolution_text}", stage_badge_class(resolution_text)))
    return chips


def render_path_chips(item: Dict[str, Any]) -> str:
    chips = build_path_chips(item)
    rendered = []
    for index, (text, cls) in enumerate(chips):
        rendered.append(make_badge(text, cls))
        if index != len(chips) - 1:
            rendered.append('<span class="path-arrow">→</span>')
    return f'<div class="path-strip">{"".join(rendered)}</div>'


def render_stage_block(title: str, block: Dict[str, Any], rows: Sequence[Tuple[str, Any]]) -> str:
    if not block:
        return f"""
        <section class="inner-card">
          <h4>{esc(title)}</h4>
          <div class="meta">No data.</div>
        </section>
        """

    return f"""
    <section class="inner-card">
      <h4>{esc(title)}</h4>
      {render_key_value_table(rows)}
      {render_json_details("Structured JSON", block)}
      {render_json_details("Final Response", block.get("final_response", ""))}
      {render_json_details("Raw Response", block.get("raw_response", ""))}
    </section>
    """


def render_primary_card(agent_id: str, info: Dict[str, Any]) -> str:
    role_name = str(info.get("role_name", AGENT_LABELS.get(agent_id, agent_id)) or agent_id)
    sure_items = listify(info.get("sure_items"))
    unsure_items = listify(info.get("unsure_items"))
    sure_spans = listify(info.get("sure_mt_spans"))
    badges = [
        make_badge(f"is_valid={info.get('is_valid')}", "good" if info.get("is_valid") else "bad"),
        make_badge(f"attempt={info.get('attempt_count', 0)}/{info.get('max_attempt_count', '-')}", "warn"),
        make_badge(f"sure={len(sure_items)}"),
        make_badge(f"unsure={len(unsure_items)}", "warn" if unsure_items else ""),
    ]
    if info.get("has_think_tag") is not None:
        badges.append(make_badge(f"think_tag={info.get('has_think_tag')}"))
    if info.get("parse_errors"):
        badges.append(make_badge(f"parse_errors={len(info.get('parse_errors') or [])}", "bad"))

    return f"""
    <section class="card">
      <div class="row between wrap">
        <h3>{esc(role_name)} <span class="sub">({esc(agent_id)})</span></h3>
        <div class="badge-row">{''.join(badges)}</div>
      </div>
      <div class="meta">validated_lines={esc(len(listify(info.get('validated_lines'))))} | sure_spans={esc(len(sure_spans))}</div>
      {render_key_value_table([
        ("attempt_count", info.get("attempt_count")),
        ("max_attempt_count", info.get("max_attempt_count")),
        ("is_valid", info.get("is_valid")),
        ("has_unsure", info.get("has_unsure")),
        ("has_think_tag", info.get("has_think_tag")),
        ("parse_errors", info.get("parse_errors")),
      ])}
      {render_json_details("Sure Items", sure_items)}
      {render_json_details("Unsure Items", unsure_items)}
      {render_json_details("Sure MT Spans", sure_spans)}
      {render_json_details("Validated Lines", info.get("validated_lines", []))}
      {render_json_details("Final Response", info.get("final_response", ""))}
      {render_json_details("Raw Response", info.get("raw_response", ""))}
    </section>
    """


def render_item_card(item: Dict[str, Any], item_index: int) -> str:
    lookup = item.get("lookup") or {}
    filter_agent = item.get("filter_agent") or {}
    judger = item.get("judger") or {}
    advanced = item.get("advanced") or {}
    resolution = item.get("resolution") or {}
    routing = item.get("routing") or {}
    metrics = item.get("metrics") or {}
    lookup_src = lookup.get("error_src") or {}
    lookup_mt = lookup.get("error_mt") or {}

    resolution_badges = [
        make_badge(f"item={item.get('item_id', '')}"),
        make_badge(f"lookup={lookup.get('item_hit_bucket', 'none')}", stage_badge_class(lookup.get("item_hit_bucket", "none"))),
        make_badge(f"route={routing.get('branch', '-')}", stage_badge_class(routing.get("branch", ""))),
        make_badge(f"resolution={resolution.get('status', '-')}", stage_badge_class(resolution.get("status", ""))),
    ]
    if resolution.get("decision"):
        resolution_badges.append(make_badge(f"decision={resolution.get('decision')}", stage_badge_class(resolution.get("decision", ""))))
    if resolution.get("source"):
        resolution_badges.append(make_badge(f"source={resolution.get('source')}"))

    overview_rows = [
        ("agent_id", item.get("agent_id", "")),
        ("agent_name", item.get("agent_name", "")),
        ("agent_tag", item.get("agent_tag", "")),
        ("error_src", item.get("error_src", "")),
        ("error_mt", item.get("error_mt", "")),
        ("reason", item.get("reason", "")),
    ]
    route_rows = [
        ("lookup_bucket", lookup.get("item_hit_bucket", "none")),
        ("lookup_any_hit", lookup.get("any_hit")),
        ("filter_asked", filter_agent.get("asked")),
        ("filter_decision", filter_agent.get("decision", "")),
        ("routing_branch", routing.get("branch", "")),
        ("routing_reason", routing.get("reason", "")),
        ("self_resolved", resolution.get("source") == "queryless"),
        ("resolution_status", resolution.get("status", "")),
        ("resolution_source", resolution.get("source", "")),
        ("resolution_decision", resolution.get("decision", "")),
        ("resolution_reason", resolution.get("reason", "")),
    ]

    return f"""
    <section class="card item-card">
      <div class="row between wrap">
        <h3>Unsure Item #{item_index + 1}</h3>
        <div class="badge-row">{''.join(resolution_badges)}</div>
      </div>
      {render_path_chips(item)}
      <div class="two-col">
        <section class="inner-card">
          <h4>Core Claim</h4>
          {render_key_value_table(overview_rows)}
        </section>
        <section class="inner-card">
          <h4>Routing / Resolution</h4>
          {render_key_value_table(route_rows)}
        </section>
      </div>
      <div class="two-col">
        {render_lookup_side("Lookup: error_src", lookup_src)}
        {render_lookup_side("Lookup: error_mt", lookup_mt)}
      </div>
      <div class="two-col">
        {render_stage_block("Filter", filter_agent, [
          ("asked", filter_agent.get("asked")),
          ("attempt_count", filter_agent.get("attempt_count")),
          ("is_valid", filter_agent.get("is_valid")),
          ("decision", filter_agent.get("decision", "")),
          ("parse_errors", filter_agent.get("parse_errors", [])),
        ])}
        {render_stage_block("Queryless Judger", judger, [
          ("attempt_count", judger.get("attempt_count")),
          ("is_valid", judger.get("is_valid")),
          ("parse_tier", judger.get("parse_tier", "")),
          ("evidence_useful", judger.get("evidence_useful", "")),
          ("decision", judger.get("decision", "")),
          ("parse_errors", judger.get("parse_errors", [])),
        ])}
        {render_stage_block("Advanced LLM", advanced, [
          ("attempt_count", advanced.get("attempt_count")),
          ("status", advanced.get("status", "")),
          ("is_valid", advanced.get("is_valid")),
          ("strict_valid", advanced.get("strict_valid")),
          ("parse_mode", advanced.get("parse_mode", "")),
          ("decision", advanced.get("decision", "")),
          ("latency_sec", advanced.get("latency_sec")),
          ("error_message", advanced.get("error_message", "")),
          ("parse_errors", advanced.get("parse_errors", [])),
        ])}
      </div>
      {render_json_details("Lookup Evidence", item.get("lookup_evidence", ""))}
      {render_json_details("Metrics", metrics)}
      {render_json_details("Raw Item JSON", item)}
    </section>
    """


def render_item_tabs(items: Sequence[Dict[str, Any]], sample_id: str) -> str:
    valid_items = [item for item in items if isinstance(item, dict)]
    if not valid_items:
        return '<section class="card"><div class="meta">No unsure/search items were triggered for this sample.</div></section>'

    if len(valid_items) == 1:
        return render_item_card(valid_items[0], 0)

    safe_sample_id = safe_file_stem(sample_id)
    parts: List[str] = ['<section class="card"><div class="tab-shell">']
    panel_rules: List[str] = []
    panel_blocks: List[str] = []
    for index, item in enumerate(valid_items):
        tab_key = f"{safe_sample_id}-{index + 1}"
        checked_attr = " checked" if index == 0 else ""
        lookup_bucket = str(((item.get("lookup") or {}).get("item_hit_bucket") or "none")).strip() or "none"
        route = str(((item.get("routing") or {}).get("branch") or "-")).strip() or "-"
        resolution_label = item_resolution_label(item)
        panel_id = f"qe-pipeline-panel-{tab_key}"
        parts.append(
            f"""
            <input class="tab-radio" type="radio" name="qe-pipeline-{esc(safe_sample_id)}" id="qe-pipeline-tab-{esc(tab_key)}"{checked_attr} />
            <label class="tab-button" for="qe-pipeline-tab-{esc(tab_key)}">
              <span class="tab-button-kicker">Unsure #{index + 1}</span>
              <span class="tab-button-title">{esc(item.get('error_mt', '') or item.get('agent_id', '') or f'#{index + 1}')}</span>
              <span class="tab-button-meta">{esc(f"agent={item.get('agent_id', '')} | lookup={lookup_bucket} | route={route} | {resolution_label}")}</span>
            </label>
            """
        )
        panel_rules.append(
            f"#qe-pipeline-tab-{tab_key}:checked ~ .tab-panels #{panel_id} {{ display: block; }}"
        )
        panel_blocks.append(
            f"""
            <div id="{panel_id}" class="tab-panel">
              {render_item_card(item, index)}
            </div>
            """
        )
    parts.append(f'<style>{" ".join(panel_rules)}</style>')
    parts.append(f'<div class="tab-panels">{"".join(panel_blocks)}</div>')
    parts.append("</div></section>")
    return "".join(parts)


def render_report(row: Dict[str, Any], sample_id: str, svg_path: str) -> Tuple[str, str]:
    summary = summarize_row(row)
    anomaly_diagnostics = render_anomaly_diagnostics(row)
    flow_svg = render_flow_svg(row)
    mt_highlight, legend_html = render_mt_highlight(row)
    gold_bad_overlay, gold_bad_legend = render_gold_bad_overlay(row)
    primary_cards = "\n".join(
        render_primary_card(agent_id, iter_agent_outputs(row).get(agent_id) or {})
        for agent_id in AGENT_ORDER
    )
    item_tabs = render_item_tabs(iter_search_items(row), sample_id)
    final = row.get("final") or {}
    search = row.get("search") or {}
    primary = row.get("primary") or {}

    report_html = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>QE Pipeline Sample Report</title>
  <style>
    :root {{
      --bg: #f3f4f6;
      --panel: #ffffff;
      --ink: #111827;
      --muted: #6b7280;
      --line: #d1d5db;
      --accent: #0f766e;
    }}
    body {{
      margin: 0;
      color: var(--ink);
      background:
        radial-gradient(circle at top left, #eff6ff 0, transparent 28%),
        radial-gradient(circle at bottom right, #fef3c7 0, transparent 24%),
        var(--bg);
      font-family: "Source Sans 3", "Noto Sans", sans-serif;
    }}
    .container {{
      max-width: 1380px;
      margin: 24px auto;
      padding: 0 16px 48px;
      display: grid;
      gap: 16px;
    }}
    .card, .inner-card {{
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 14px;
    }}
    .card {{ padding: 16px 18px; }}
    .inner-card {{ padding: 12px 14px; }}
    .item-card {{ border-width: 2px; }}
    h1, h2, h3, h4 {{ margin: 0 0 8px; }}
    h1 {{ font-size: 1.36rem; }}
    h2 {{ font-size: 1.08rem; }}
    h3 {{ font-size: 1rem; }}
    h4 {{ font-size: 0.96rem; color: #1f2937; }}
    .sub {{ color: var(--muted); font-weight: 500; }}
    .meta {{
      color: var(--muted);
      font-size: 0.92rem;
      margin-bottom: 6px;
      word-break: break-word;
    }}
    .row {{
      display: flex;
      align-items: center;
      gap: 10px;
    }}
    .between {{ justify-content: space-between; }}
    .wrap {{ flex-wrap: wrap; }}
    .badge-row {{
      display: flex;
      gap: 8px;
      flex-wrap: wrap;
    }}
    .badge {{
      display: inline-flex;
      align-items: center;
      border-radius: 999px;
      border: 1px solid #d1d5db;
      padding: 2px 10px;
      background: #f9fafb;
      font-size: 0.82rem;
      line-height: 1.6;
    }}
    .badge.good {{ background: #dcfce7; border-color: #86efac; }}
    .badge.warn {{ background: #fef3c7; border-color: #fcd34d; }}
    .badge.bad {{ background: #fee2e2; border-color: #fca5a5; }}
    .summary-grid {{
      display: grid;
      gap: 10px;
      grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
      margin-top: 10px;
    }}
    .summary-box {{
      border: 1px solid var(--line);
      border-radius: 12px;
      padding: 10px 12px;
      background: #fafcff;
    }}
    .summary-box .k {{
      display: block;
      color: var(--muted);
      font-size: 0.82rem;
    }}
    .summary-box .v {{
      display: block;
      font-size: 1.1rem;
      font-weight: 700;
      margin-top: 4px;
    }}
    .flow-card {{
      overflow-x: auto;
    }}
    .flow-wrap {{
      min-width: 1120px;
      margin-top: 8px;
    }}
    .legend {{
      display: flex;
      flex-wrap: wrap;
      gap: 10px;
      margin-top: 10px;
    }}
    .legend-item {{
      display: inline-flex;
      align-items: center;
      gap: 6px;
      font-size: 0.86rem;
      color: var(--muted);
    }}
    .legend-swatch {{
      width: 14px;
      height: 14px;
      border-radius: 4px;
      border: 1px solid rgba(17,24,39,0.18);
      display: inline-block;
    }}
    .legend-swatch.unmatched {{
      background: #111827;
    }}
    .legend-swatch.gold-bad {{
      background: #fee2e2;
      border-color: #dc2626;
    }}
    pre {{
      white-space: pre-wrap;
      word-break: break-word;
      margin: 8px 0 0;
      padding: 12px;
      border-radius: 10px;
      border: 1px solid var(--line);
      background: #fafcff;
      font-family: "JetBrains Mono", "Fira Code", monospace;
      font-size: 0.85rem;
      line-height: 1.45;
    }}
    summary {{
      cursor: pointer;
      color: var(--accent);
      font-weight: 600;
    }}
    .grid {{
      display: grid;
      gap: 14px;
      grid-template-columns: repeat(auto-fit, minmax(320px, 1fr));
    }}
    .two-col {{
      display: grid;
      gap: 12px;
      grid-template-columns: repeat(auto-fit, minmax(320px, 1fr));
      margin-top: 12px;
    }}
    .three-col {{
      display: grid;
      gap: 12px;
      grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
      margin-top: 12px;
    }}
    .kv-table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 0.9rem;
    }}
    .kv-table th, .kv-table td {{
      text-align: left;
      vertical-align: top;
      padding: 6px 8px;
      border-top: 1px solid #e5e7eb;
      word-break: break-word;
    }}
    .kv-table th {{
      width: 160px;
      color: var(--muted);
      font-weight: 600;
      background: #fafcff;
    }}
    .mt-highlight {{
      margin-top: 8px;
      padding: 12px;
      border-radius: 12px;
      border: 1px solid var(--line);
      background: #fafcff;
      line-height: 1.9;
      font-size: 1rem;
      white-space: pre-wrap;
      word-break: break-word;
    }}
    .token-line {{
      margin-top: 8px;
      padding: 12px;
      border-radius: 12px;
      border: 1px solid var(--line);
      background: #fafcff;
      line-height: 1.9;
      white-space: pre-wrap;
      word-break: break-word;
      font-family: "JetBrains Mono", "Fira Code", monospace;
      font-size: 0.94rem;
    }}
    .hl {{
      border-radius: 6px;
      padding: 0 2px;
      box-shadow: inset 0 -2px 0 rgba(17,24,39,0.2);
    }}
    .hl.overlap {{
      outline: 2px solid #111827;
      outline-offset: 1px;
    }}
    .gold-bad-token {{
      background: #fee2e2;
      color: #991b1b;
      border-radius: 4px;
      padding: 0 2px;
      font-weight: 700;
      box-shadow: inset 0 -2px 0 rgba(153, 27, 27, 0.25);
    }}
    .path-strip {{
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 6px;
      margin: 10px 0 2px;
    }}
    .path-arrow {{
      color: var(--muted);
      font-weight: 700;
    }}
    .tab-shell {{
      display: grid;
      gap: 14px;
    }}
    .tab-radio {{
      position: absolute;
      opacity: 0;
      pointer-events: none;
    }}
    .tab-button {{
      display: block;
      min-width: 220px;
      text-align: left;
      border-radius: 14px;
      border: 1px solid #d1d5db;
      background: linear-gradient(180deg, #f8fafc 0%, #eef2ff 100%);
      color: var(--ink);
      padding: 12px 14px;
      cursor: pointer;
      transition: border-color 120ms ease, transform 120ms ease, box-shadow 120ms ease;
    }}
    .tab-button:hover {{
      border-color: #94a3b8;
      transform: translateY(-1px);
    }}
    .tab-radio:checked + .tab-button {{
      border-color: #0f766e;
      box-shadow: 0 8px 18px rgba(15, 118, 110, 0.12);
      background: linear-gradient(180deg, #ecfeff 0%, #f8fafc 100%);
    }}
    .tab-button-kicker {{
      display: block;
      font-size: 0.78rem;
      color: var(--muted);
      margin-bottom: 4px;
    }}
    .tab-button-title {{
      display: block;
      font-size: 0.98rem;
      font-weight: 700;
      margin-bottom: 4px;
      word-break: break-word;
    }}
    .tab-button-meta {{
      display: block;
      font-size: 0.8rem;
      color: var(--muted);
      word-break: break-word;
    }}
    .tab-panels {{
      display: block;
    }}
    .tab-panel {{
      display: none;
      min-width: 0;
    }}
  </style>
</head>
<body>
  <main class="container">
    <section class="card">
      <h1>QE Pipeline Sample Report: {esc(sample_id)}</h1>
      <div class="meta">sample_index={esc(summary['sample_index'])} | record_completed={esc(summary['record_completed'])} | last_updated_at={esc(row.get('last_updated_at', ''))}</div>
      <div class="summary-grid">
        <div class="summary-box"><span class="k">Final Status</span><span class="v">{esc(summary['final_status'])}</span></div>
        <div class="summary-box"><span class="k">Primary Valid</span><span class="v">{esc(summary['primary_valid_agents'])}</span></div>
        <div class="summary-box"><span class="k">Primary Invalid</span><span class="v">{esc(summary['primary_invalid_agents'])}</span></div>
        <div class="summary-box"><span class="k">Unsure Items</span><span class="v">{esc(summary['primary_unsure_items'])}</span></div>
        <div class="summary-box"><span class="k">Search Items</span><span class="v">{esc(summary['search_items'])}</span></div>
        <div class="summary-box"><span class="k">Lookup Hit / Miss</span><span class="v">{esc(f"{summary['lookup_hit']} / {summary['lookup_miss']}")}</span></div>
        <div class="summary-box"><span class="k">Queryless Resolved</span><span class="v">{esc(summary['resolved_queryless'])}</span></div>
        <div class="summary-box"><span class="k">Advanced Resolved</span><span class="v">{esc(summary['resolved_advanced'])}</span></div>
        <div class="summary-box"><span class="k">Pending API</span><span class="v">{esc(summary['pending_api'])}</span></div>
        <div class="summary-box"><span class="k">Resolved Keep</span><span class="v">{esc(summary['resolved_keep'])}</span></div>
        <div class="summary-box"><span class="k">Resolved Drop</span><span class="v">{esc(summary['resolved_drop'])}</span></div>
        <div class="summary-box"><span class="k">Final Spans</span><span class="v">{esc(summary['final_span_count'])}</span></div>
      </div>
      <div class="meta" style="margin-top:10px;">Standalone SVG: {esc(svg_path)}</div>
    </section>

    {anomaly_diagnostics}

    <section class="card flow-card">
      <h2>Activated Flow</h2>
      <div class="meta">Green means the stage finished cleanly, yellow means pending API / waiting, red means invalid or parse failure, blue means executed but not yet terminal.</div>
      <div class="flow-wrap">{flow_svg}</div>
      <div class="legend">
        <span class="legend-item"><span class="legend-swatch" style="background:#dcfce7;"></span>Success</span>
        <span class="legend-item"><span class="legend-swatch" style="background:#dbeafe;"></span>Executed</span>
        <span class="legend-item"><span class="legend-swatch" style="background:#fef3c7;"></span>Pending</span>
        <span class="legend-item"><span class="legend-swatch" style="background:#fee2e2;"></span>Error / Invalid</span>
        <span class="legend-item"><span class="legend-swatch" style="background:#f8fafc;"></span>Inactive</span>
      </div>
    </section>

    <section class="card">
      <h2>Source / MT</h2>
      <div class="meta">Source</div>
      <pre>{esc(row.get('src', ''))}</pre>
      <div class="meta" style="margin-top:10px;">Machine Translation</div>
      <pre>{esc(row.get('mt', ''))}</pre>
      <div class="meta" style="margin-top:10px;">Original test-set BAD tokens</div>
      {gold_bad_overlay}
      {gold_bad_legend}
      <div class="meta" style="margin-top:10px;">MT Highlighted by sure spans and unsure items</div>
      {mt_highlight}
      {legend_html}
    </section>

    <section class="card">
      <h2>Primary Agents</h2>
      <div class="meta">Each first-level agent card shows validation state, attempt count, sure/unsure parse results, and raw outputs.</div>
      <div class="grid">
        {primary_cards}
      </div>
    </section>

    <section class="card">
      <h2>Unsure Routing Details</h2>
      <div class="meta">This section shows which unsure items triggered Search, whether lookup hit, whether Filter/Judger resolved them, and whether Advanced LLM was needed.</div>
      {item_tabs}
    </section>

    <section class="card">
      <h2>Final Aggregation</h2>
      <div class="two-col">
        <section class="inner-card">
          <h4>Final Summary</h4>
          {render_key_value_table([
            ("status", final.get("status", "")),
            ("aggregator_mode", final.get("aggregator_mode", "")),
            ("sure_spans", final.get("sure_spans", [])),
            ("resolved_unsure_spans", final.get("resolved_unsure_spans", [])),
            ("final_spans", final.get("final_spans", [])),
            ("pending_item_ids", final.get("pending_item_ids", [])),
            ("resolved_keep_item_ids", final.get("resolved_keep_item_ids", [])),
            ("resolved_drop_item_ids", final.get("resolved_drop_item_ids", [])),
            ("invalid_primary_agents", final.get("invalid_primary_agents", [])),
          ])}
        </section>
        <section class="inner-card">
          <h4>Primary/Search Metadata</h4>
          {render_key_value_table([
            ("primary.complete", primary.get("complete")),
            ("primary.all_agents_valid", primary.get("all_agents_valid")),
            ("primary.sure_spans", primary.get("sure_spans", [])),
            ("search.complete", search.get("complete")),
            ("search.initialized", search.get("initialized")),
            ("search.summary", search.get("summary", {})),
          ])}
        </section>
      </div>
      <div class="two-col">
        {render_json_details("Word Metrics", final.get("word_metrics", {}))}
        {render_json_details("Search Summary JSON", search.get("summary", {}))}
      </div>
    </section>

    <section class="card">
      <h2>Raw JSON Row</h2>
      <pre>{esc(to_pretty_json(row))}</pre>
    </section>
  </main>
</body>
</html>
"""
    return report_html, flow_svg


def main() -> None:
    args = parse_args()
    latest_map = load_latest_jsonl_map(args.output_path)
    if not latest_map:
        raise FileNotFoundError(f"No valid rows found in jsonl: {args.output_path}")

    resolved_key = resolve_sample_id(latest_map, args.sample_id)
    if resolved_key is None:
        raise KeyError(f"sample_id not found: {args.sample_id}")
    row = latest_map[resolved_key]

    safe_id = safe_file_stem(args.sample_id)
    base_path = Path(args.output_path)
    default_html = str(base_path.with_suffix("")) + f".sample_{safe_id}.pipeline_report.html"
    html_path = args.html_path.strip() or default_html
    svg_default = str(Path(html_path).with_suffix("")) + ".flow.svg"
    svg_path = args.svg_path.strip() or svg_default

    report_html, flow_svg = render_report(row=row, sample_id=str(args.sample_id), svg_path=svg_path)

    for output_path in [html_path, svg_path]:
        out_dir = os.path.dirname(os.path.abspath(output_path))
        if out_dir and not os.path.exists(out_dir):
            os.makedirs(out_dir, exist_ok=True)

    with open(html_path, "w", encoding="utf-8") as f:
        f.write(report_html)
    with open(svg_path, "w", encoding="utf-8") as f:
        f.write(flow_svg)

    print(f"sample_id={args.sample_id}")
    print(f"resolved_key={resolved_key}")
    print(f"html={html_path}")
    print(f"svg={svg_path}")


if __name__ == "__main__":
    main()
