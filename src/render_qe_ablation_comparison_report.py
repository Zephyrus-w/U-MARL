#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import html
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from statistics import mean
from typing import Any, Dict, List, Optional, Sequence, Tuple

SYSTEM_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ABLATION_OUTPUT_PATH = str(
    SYSTEM_ROOT / "results" / "ablation" / "output_en-mr-2022-test-span.jsonl"
)
DEFAULT_JUDGER_OUTPUT_PATH = str(
    SYSTEM_ROOT
    / "results"
    / "only-4B-2507-judger"
    / "output_en-mr-2022-test-span.only_14b_judger.jsonl"
)
DEFAULT_RENDER_SCRIPT = str(Path(__file__).resolve().parent / "render_qe_pipeline_sample_report.py")
DEFAULT_OUTPUT_DIR = str(
    SYSTEM_ROOT / "results" / "ablation" / "compare_vs_only-4B-2507-judger"
)

SAMPLE_ID_KEYS = ("sample_id", "id", "uid", "index", "idx")
SUSPICIOUS_PATTERNS: Sequence[Tuple[str, re.Pattern[str]]] = (
    ("prefix_MT", re.compile(r"^\s*MT\s*:", re.IGNORECASE)),
    ("prefix_source", re.compile(r"^\s*Source\s*:", re.IGNORECASE)),
    ("problematic_item", re.compile(r"Problematic item", re.IGNORECASE)),
    ("contains_error", re.compile(r"\(ERROR\)|\bERROR\b", re.IGNORECASE)),
    ("contains_quote", re.compile(r"['\"]")),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render side-by-side HTML reports for QE ablation vs unsure+judger outputs."
    )
    parser.add_argument("--ablation_output_path", type=str, default=DEFAULT_ABLATION_OUTPUT_PATH)
    parser.add_argument("--judger_output_path", type=str, default=DEFAULT_JUDGER_OUTPUT_PATH)
    parser.add_argument("--output_dir", type=str, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--metric_bucket", type=str, default="calculate_invalid")
    parser.add_argument("--metric_name", type=str, default="MCC")
    parser.add_argument("--top_positive_k", type=int, default=8)
    parser.add_argument("--top_negative_k", type=int, default=4)
    parser.add_argument(
        "--sample_ids",
        type=str,
        default="",
        help="Optional comma/space/newline separated sample ids to render directly.",
    )
    parser.add_argument("--render_script", type=str, default=DEFAULT_RENDER_SCRIPT)
    parser.add_argument("--force_rerender", action="store_true")
    return parser.parse_args()


def esc(value: Any) -> str:
    return html.escape(str(value if value is not None else ""))


def safe_slug(text: str) -> str:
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
    with open(path, "r", encoding="utf-8") as f:
        for line_index, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if isinstance(row, dict):
                latest[get_result_id(row, line_index)] = row
    return latest


def derive_metrics_path(output_path: str) -> str:
    if output_path.endswith(".jsonl"):
        return output_path[:-6] + ".metrics.json"
    if output_path.endswith(".json"):
        return output_path[:-5] + ".metrics.json"
    return output_path + ".metrics.json"


def load_json_if_exists(path: str) -> Dict[str, Any]:
    if not path or not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf-8") as f:
        obj = json.load(f)
    return obj if isinstance(obj, dict) else {}


def listify(value: Any) -> List[Any]:
    if isinstance(value, list):
        return value
    if value in ("", None):
        return []
    return [value]


def collapse_spaces(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip()


def split_field_to_list(value: Any) -> List[str]:
    if isinstance(value, list):
        return [str(item) for item in value]
    if isinstance(value, str):
        return [part for part in value.split() if part]
    return []


def ordered_unique_spans(spans: Sequence[Any]) -> List[str]:
    out: List[str] = []
    seen = set()
    for span in spans:
        text = collapse_spaces(str(span))
        if not text or text in seen:
            continue
        seen.add(text)
        out.append(text)
    return out


def sample_metric(row: Dict[str, Any], metric_bucket: str, metric_name: str) -> Optional[float]:
    value = (
        (row.get("final") or {})
        .get("word_metrics", {})
        .get(metric_bucket, {})
        .get(metric_name)
    )
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def count_primary_unsure(row: Dict[str, Any]) -> int:
    outputs = ((row.get("primary") or {}).get("agent_outputs") or {})
    total = 0
    for info in outputs.values():
        if isinstance(info, dict):
            total += len(listify(info.get("unsure_items")))
    return total


def extract_direct_judger_items(row: Dict[str, Any]) -> List[Dict[str, Any]]:
    items = (row.get("direct_judger") or {}).get("items") or []
    return [item for item in items if isinstance(item, dict)]


def suspicious_tags(text: str) -> List[str]:
    tags: List[str] = []
    raw = str(text or "")
    for name, pattern in SUSPICIOUS_PATTERNS:
        if pattern.search(raw):
            tags.append(name)
    return tags


def suspicious_spans(spans: Sequence[str]) -> List[Dict[str, Any]]:
    findings: List[Dict[str, Any]] = []
    for span in ordered_unique_spans(spans):
        tags = suspicious_tags(span)
        if tags:
            findings.append({"span": span, "tags": tags})
    return findings


def clean_span(text: str) -> str:
    value = collapse_spaces(text)
    value = re.sub(r"^\s*[-*]\s*", "", value)
    value = re.sub(r"^\s*(MT|Source)\s*:\s*", "", value, flags=re.IGNORECASE)
    value = re.sub(r"\s*\((?:ERROR|BAD|OK)\)\s*$", "", value, flags=re.IGNORECASE)
    value = value.strip().strip("\"'`")
    value = re.sub(r"^\[[^\]]+\]\s*", "", value)
    return collapse_spaces(value)


def maybe_cleaned_match_summary(ablation_spans: Sequence[str], judger_spans: Sequence[str]) -> List[str]:
    judger_set = set(ordered_unique_spans(judger_spans))
    matched: List[str] = []
    for span in ordered_unique_spans(ablation_spans):
        cleaned = clean_span(span)
        if cleaned and cleaned != span and cleaned in judger_set:
            matched.append(f"{span} -> {cleaned}")
    return matched


def heuristic_notes(summary: Dict[str, Any]) -> List[str]:
    notes: List[str] = []
    if summary["judger_only_spans"] and not summary["ablation_only_spans"]:
        notes.append("judger kept extra BAD spans that ablation missed")
    elif summary["ablation_only_spans"] and not summary["judger_only_spans"]:
        notes.append("ablation kept extra BAD spans not in judger")
    elif summary["judger_only_spans"] and summary["ablation_only_spans"]:
        notes.append("two systems disagree on the exact BAD span set")
    if summary["ablation_suspicious_spans"]:
        notes.append("ablation final spans contain format noise")
    if summary["cleaned_match_examples"]:
        notes.append("some ablation spans match judger after light cleaning")
    if summary["judger_direct_item_count"] > 0 and summary["judger_resolved_keep_count"] > 0:
        notes.append("judger recovered unsure items as keep")
    if summary["judger_primary_unsure_count"] > 0 and summary["ablation_primary_unsure_count"] == 0:
        notes.append("judger path kept uncertainty instead of forcing a direct verdict")
    if summary["ablation_invalid_primary_agents"]:
        notes.append("ablation has invalid primary agents")
    if summary["judger_invalid_primary_agents"]:
        notes.append("judger has invalid primary agents")
    if not notes:
        notes.append("difference mainly comes from final span content")
    return notes


def build_pair_summary(
    sample_id: str,
    judger_row: Dict[str, Any],
    ablation_row: Dict[str, Any],
    metric_bucket: str,
    metric_name: str,
) -> Dict[str, Any]:
    judger_final = judger_row.get("final") or {}
    ablation_final = ablation_row.get("final") or {}
    judger_spans = ordered_unique_spans(listify(judger_final.get("final_spans")))
    ablation_spans = ordered_unique_spans(listify(ablation_final.get("final_spans")))
    judger_only_spans = [span for span in judger_spans if span not in set(ablation_spans)]
    ablation_only_spans = [span for span in ablation_spans if span not in set(judger_spans)]
    judger_metric = sample_metric(judger_row, metric_bucket, metric_name)
    ablation_metric = sample_metric(ablation_row, metric_bucket, metric_name)
    direct_items = extract_direct_judger_items(judger_row)
    summary = {
        "sample_id": sample_id,
        "sample_index": judger_row.get("sample_index", ablation_row.get("sample_index")),
        "src": str(judger_row.get("src", ablation_row.get("src", "")) or ""),
        "mt": str(judger_row.get("mt", ablation_row.get("mt", "")) or ""),
        "tags": split_field_to_list(judger_row.get("tags", ablation_row.get("tags", []))),
        "judger_metric": judger_metric,
        "ablation_metric": ablation_metric,
        "delta": (judger_metric - ablation_metric) if judger_metric is not None and ablation_metric is not None else None,
        "judger_status": str(judger_final.get("status", "") or ""),
        "ablation_status": str(ablation_final.get("status", "") or ""),
        "judger_final_spans": judger_spans,
        "ablation_final_spans": ablation_spans,
        "judger_only_spans": judger_only_spans,
        "ablation_only_spans": ablation_only_spans,
        "judger_sure_spans": ordered_unique_spans(listify(judger_final.get("sure_spans"))),
        "ablation_sure_spans": ordered_unique_spans(listify(ablation_final.get("sure_spans"))),
        "judger_pending_item_ids": ordered_unique_spans(listify(judger_final.get("pending_item_ids"))),
        "ablation_pending_item_ids": ordered_unique_spans(listify(ablation_final.get("pending_item_ids"))),
        "judger_resolved_keep_ids": ordered_unique_spans(listify(judger_final.get("resolved_keep_item_ids"))),
        "judger_resolved_drop_ids": ordered_unique_spans(listify(judger_final.get("resolved_drop_item_ids"))),
        "judger_invalid_primary_agents": ordered_unique_spans(listify(judger_final.get("invalid_primary_agents"))),
        "ablation_invalid_primary_agents": ordered_unique_spans(listify(ablation_final.get("invalid_primary_agents"))),
        "judger_primary_unsure_count": count_primary_unsure(judger_row),
        "ablation_primary_unsure_count": count_primary_unsure(ablation_row),
        "judger_direct_item_count": len(direct_items),
        "judger_resolved_keep_count": len(listify(judger_final.get("resolved_keep_item_ids"))),
        "judger_resolved_drop_count": len(listify(judger_final.get("resolved_drop_item_ids"))),
        "ablation_suspicious_spans": suspicious_spans(ablation_spans),
        "judger_suspicious_spans": suspicious_spans(judger_spans),
        "cleaned_match_examples": maybe_cleaned_match_summary(ablation_spans, judger_spans),
        "direct_item_brief": [
            {
                "item_id": str(item.get("item_id", "") or ""),
                "agent_id": str(item.get("agent_id", "") or ""),
                "error_mt": str(item.get("error_mt", "") or ""),
                "decision": str(((item.get("target_14b") or {}).get("decision") or "")),
            }
            for item in direct_items[:8]
        ],
    }
    summary["notes"] = heuristic_notes(summary)
    return summary


def make_chip(text: str, cls: str = "") -> str:
    class_name = f"chip {cls}".strip()
    return f'<span class="{esc(class_name)}">{esc(text)}</span>'


def render_chip_row(values: Sequence[str], cls: str = "") -> str:
    if not values:
        return '<div class="muted">None</div>'
    return '<div class="chip-row">' + "".join(make_chip(value, cls) for value in values) + "</div>"


def render_suspicious_rows(rows: Sequence[Dict[str, Any]]) -> str:
    if not rows:
        return '<div class="muted">None</div>'
    parts = []
    for row in rows:
        parts.append(
            "<div class=\"suspicious-item\">"
            f"<code>{esc(row['span'])}</code>"
            f"<div class=\"chip-row\">{''.join(make_chip(tag, 'warn') for tag in row['tags'])}</div>"
            "</div>"
        )
    return "".join(parts)


def render_direct_item_rows(rows: Sequence[Dict[str, Any]]) -> str:
    if not rows:
        return '<div class="muted">No direct-judger items.</div>'
    html_rows = []
    for row in rows:
        html_rows.append(
            "<tr>"
            f"<td>{esc(row['item_id'])}</td>"
            f"<td>{esc(row['agent_id'])}</td>"
            f"<td>{esc(row['error_mt'])}</td>"
            f"<td>{esc(row['decision'])}</td>"
            "</tr>"
        )
    return (
        "<table class=\"mini-table\"><thead><tr><th>item_id</th><th>agent</th><th>error_mt</th><th>decision</th>"
        "</tr></thead><tbody>"
        + "".join(html_rows)
        + "</tbody></table>"
    )


def render_summary_table(summary: Dict[str, Any]) -> str:
    rows = [
        ("sample_id", summary["sample_id"]),
        ("sample_index", summary["sample_index"]),
        ("delta", f"{summary['delta']:.6f}" if summary["delta"] is not None else ""),
        ("judger_metric", f"{summary['judger_metric']:.6f}" if summary["judger_metric"] is not None else ""),
        ("ablation_metric", f"{summary['ablation_metric']:.6f}" if summary["ablation_metric"] is not None else ""),
        ("judger_status", summary["judger_status"]),
        ("ablation_status", summary["ablation_status"]),
        ("judger_primary_unsure_count", summary["judger_primary_unsure_count"]),
        ("ablation_primary_unsure_count", summary["ablation_primary_unsure_count"]),
        ("judger_direct_item_count", summary["judger_direct_item_count"]),
        ("judger_resolved_keep_count", summary["judger_resolved_keep_count"]),
        ("judger_resolved_drop_count", summary["judger_resolved_drop_count"]),
    ]
    html_rows = [
        f"<tr><th>{esc(key)}</th><td>{esc(value)}</td></tr>"
        for key, value in rows
        if value not in ("", None, [])
    ]
    return "<table class=\"mini-table\"><tbody>" + "".join(html_rows) + "</tbody></table>"


def relpath(target: str, start: str) -> str:
    return os.path.relpath(os.path.abspath(target), os.path.abspath(start))


def render_compare_page(
    *,
    summary: Dict[str, Any],
    page_title: str,
    judger_report_path: str,
    ablation_report_path: str,
    output_path: str,
) -> None:
    output_dir = os.path.dirname(os.path.abspath(output_path))
    judger_rel = relpath(judger_report_path, output_dir)
    ablation_rel = relpath(ablation_report_path, output_dir)
    index_rel = relpath(os.path.join(os.path.dirname(output_dir), "index.html"), output_dir)
    html_text = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>{esc(page_title)}</title>
  <style>
    :root {{
      --bg: #f6f8fb;
      --card: #ffffff;
      --border: #d9e2ec;
      --text: #152238;
      --muted: #5b7088;
      --good: #d9f6dd;
      --bad: #fde2e2;
      --warn: #fff2cc;
      --accent: #dbeafe;
    }}
    * {{ box-sizing: border-box; }}
    body {{ margin: 0; font-family: "Segoe UI", Arial, sans-serif; background: linear-gradient(180deg, #eef4fb 0%, var(--bg) 100%); color: var(--text); }}
    main {{ max-width: 1800px; margin: 0 auto; padding: 24px; }}
    h1, h2, h3 {{ margin: 0; }}
    .muted {{ color: var(--muted); font-size: 14px; }}
    .topbar {{ display: flex; align-items: center; justify-content: space-between; gap: 12px; margin-bottom: 18px; }}
    .topbar a {{ color: #0f4c81; text-decoration: none; }}
    .grid {{ display: grid; grid-template-columns: 420px 1fr; gap: 18px; align-items: start; }}
    .stack {{ display: grid; gap: 18px; }}
    .card {{ background: var(--card); border: 1px solid var(--border); border-radius: 18px; padding: 18px; box-shadow: 0 12px 28px rgba(15, 44, 77, 0.06); }}
    .chip-row {{ display: flex; flex-wrap: wrap; gap: 8px; margin-top: 8px; }}
    .chip {{ display: inline-flex; align-items: center; border-radius: 999px; padding: 5px 10px; font-size: 12px; background: #eef2f7; border: 1px solid #d7e0eb; }}
    .chip.good {{ background: var(--good); }}
    .chip.bad {{ background: var(--bad); }}
    .chip.warn {{ background: var(--warn); }}
    .chip.accent {{ background: var(--accent); }}
    .mini-table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
    .mini-table th, .mini-table td {{ border-bottom: 1px solid #e5ebf1; text-align: left; padding: 8px 10px; vertical-align: top; }}
    .mini-table th {{ width: 34%; color: var(--muted); font-weight: 600; }}
    .suspicious-item {{ padding: 8px 0; border-bottom: 1px dashed #d9e2ec; }}
    .text-block {{ white-space: pre-wrap; line-height: 1.45; font-size: 14px; background: #f8fbff; border: 1px solid #e3ecf5; border-radius: 12px; padding: 12px; }}
    .frame-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 18px; }}
    .frame-card {{ background: var(--card); border: 1px solid var(--border); border-radius: 18px; padding: 12px; box-shadow: 0 12px 28px rgba(15, 44, 77, 0.06); }}
    iframe {{ width: 100%; height: 920px; border: 1px solid #d9e2ec; border-radius: 12px; background: white; }}
    .section-title {{ margin-bottom: 10px; }}
    code {{ font-family: "SFMono-Regular", Consolas, monospace; font-size: 12px; }}
  </style>
</head>
<body>
  <main>
    <div class="topbar">
      <div>
        <h1>{esc(page_title)}</h1>
        <div class="muted">Sample-level comparison between no-unsure ablation and unsure+judger pipeline.</div>
      </div>
      <div>
        <a href="{esc(index_rel)}">Back to index</a>
      </div>
    </div>

    <div class="grid">
      <div class="stack">
        <section class="card">
          <h2 class="section-title">Summary</h2>
          {render_summary_table(summary)}
          <div class="chip-row" style="margin-top:12px;">
            {''.join(make_chip(note, 'accent') for note in summary['notes'])}
          </div>
        </section>

        <section class="card">
          <h2 class="section-title">Source / MT</h2>
          <div class="muted">Source</div>
          <div class="text-block">{esc(summary['src'])}</div>
          <div class="muted" style="margin-top:10px;">MT</div>
          <div class="text-block">{esc(summary['mt'])}</div>
          <div class="muted" style="margin-top:10px;">Gold Tags</div>
          {render_chip_row(summary['tags'])}
        </section>

        <section class="card">
          <h2 class="section-title">Final Spans</h2>
          <div class="muted">Judger path</div>
          {render_chip_row(summary['judger_final_spans'], 'good')}
          <div class="muted" style="margin-top:10px;">Ablation path</div>
          {render_chip_row(summary['ablation_final_spans'], 'bad')}
          <div class="muted" style="margin-top:10px;">Judger-only spans</div>
          {render_chip_row(summary['judger_only_spans'], 'good')}
          <div class="muted" style="margin-top:10px;">Ablation-only spans</div>
          {render_chip_row(summary['ablation_only_spans'], 'bad')}
          <div class="muted" style="margin-top:10px;">Cleaned ablation span matches</div>
          {render_chip_row(summary['cleaned_match_examples'], 'warn')}
        </section>

        <section class="card">
          <h2 class="section-title">Suspicious Span Patterns</h2>
          <div class="muted">Judger path</div>
          {render_suspicious_rows(summary['judger_suspicious_spans'])}
          <div class="muted" style="margin-top:12px;">Ablation path</div>
          {render_suspicious_rows(summary['ablation_suspicious_spans'])}
        </section>

        <section class="card">
          <h2 class="section-title">Primary / Direct Details</h2>
          <div class="muted">Judger invalid primary agents</div>
          {render_chip_row(summary['judger_invalid_primary_agents'], 'warn')}
          <div class="muted" style="margin-top:10px;">Ablation invalid primary agents</div>
          {render_chip_row(summary['ablation_invalid_primary_agents'], 'warn')}
          <div class="muted" style="margin-top:10px;">Judger pending item ids</div>
          {render_chip_row(summary['judger_pending_item_ids'])}
          <div class="muted" style="margin-top:10px;">Ablation pending item ids</div>
          {render_chip_row(summary['ablation_pending_item_ids'])}
          <div class="muted" style="margin-top:10px;">Judger direct items</div>
          {render_direct_item_rows(summary['direct_item_brief'])}
        </section>
      </div>

      <div class="stack">
        <div class="frame-grid">
          <section class="frame-card">
            <div class="topbar" style="margin-bottom:10px;">
              <div>
                <h3>Unsure + Judger</h3>
                <div class="muted">metric={esc(summary['judger_metric'])} | status={esc(summary['judger_status'])}</div>
              </div>
              <a href="{esc(judger_rel)}" target="_blank" rel="noopener">Open only this page</a>
            </div>
            <iframe src="{esc(judger_rel)}"></iframe>
          </section>
          <section class="frame-card">
            <div class="topbar" style="margin-bottom:10px;">
              <div>
                <h3>No-unsure Ablation</h3>
                <div class="muted">metric={esc(summary['ablation_metric'])} | status={esc(summary['ablation_status'])}</div>
              </div>
              <a href="{esc(ablation_rel)}" target="_blank" rel="noopener">Open only this page</a>
            </div>
            <iframe src="{esc(ablation_rel)}"></iframe>
          </section>
        </div>
      </div>
    </div>
  </main>
</body>
</html>
"""
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html_text)


def render_index_page(
    *,
    output_path: str,
    judger_metrics: Dict[str, Any],
    ablation_metrics: Dict[str, Any],
    positive_rows: Sequence[Dict[str, Any]],
    negative_rows: Sequence[Dict[str, Any]],
    metric_bucket: str,
    metric_name: str,
) -> None:
    all_rows = list(positive_rows) + list(negative_rows)
    avg_delta = mean(row["delta"] for row in all_rows if row.get("delta") is not None) if all_rows else 0.0
    total_ablation_suspicious = sum(len(row["ablation_suspicious_spans"]) for row in all_rows)
    positive_table = render_index_table(positive_rows, "judger")
    negative_table = render_index_table(negative_rows, "ablation")
    html_text = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>QE Ablation Comparison Index</title>
  <style>
    :root {{
      --bg: #f4f7fb;
      --card: #ffffff;
      --border: #d7e0ea;
      --text: #16304b;
      --muted: #587086;
      --good: #d9f6dd;
      --bad: #fde2e2;
      --accent: #dbeafe;
      --warn: #fff2cc;
    }}
    * {{ box-sizing: border-box; }}
    body {{ margin: 0; font-family: "Segoe UI", Arial, sans-serif; background: linear-gradient(180deg, #edf4fb 0%, var(--bg) 100%); color: var(--text); }}
    main {{ max-width: 1560px; margin: 0 auto; padding: 28px; }}
    h1, h2 {{ margin: 0; }}
    .lead {{ color: var(--muted); margin-top: 6px; }}
    .grid {{ display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 16px; margin: 22px 0; }}
    .card {{ background: var(--card); border: 1px solid var(--border); border-radius: 18px; padding: 18px; box-shadow: 0 12px 28px rgba(15, 44, 77, 0.06); }}
    .metric {{ font-size: 28px; font-weight: 700; margin-top: 6px; }}
    .label {{ color: var(--muted); font-size: 13px; text-transform: uppercase; letter-spacing: 0.04em; }}
    .section {{ margin-top: 28px; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 14px; }}
    th, td {{ text-align: left; padding: 10px 12px; border-bottom: 1px solid #e6edf3; vertical-align: top; }}
    th {{ color: var(--muted); font-weight: 600; }}
    .chip {{ display: inline-flex; align-items: center; border-radius: 999px; padding: 4px 9px; font-size: 12px; border: 1px solid #d6e0ea; background: #eef2f7; margin-right: 6px; margin-bottom: 6px; }}
    .chip.good {{ background: var(--good); }}
    .chip.bad {{ background: var(--bad); }}
    .chip.warn {{ background: var(--warn); }}
    .chip.accent {{ background: var(--accent); }}
    a {{ color: #0d5ea6; text-decoration: none; }}
    code {{ font-family: "SFMono-Regular", Consolas, monospace; font-size: 12px; }}
  </style>
</head>
<body>
  <main>
    <header>
      <h1>QE Ablation Comparison</h1>
      <div class="lead">
        Compare no-unsure direct agents against unsure+judger on sample-level {esc(metric_bucket)}.{esc(metric_name)}.
      </div>
    </header>

    <section class="grid">
      <div class="card">
        <div class="label">Unsure + Judger Overall</div>
        <div class="metric">{esc(((judger_metrics.get('word_level') or {}).get(metric_bucket) or {}).get(metric_name, ''))}</div>
      </div>
      <div class="card">
        <div class="label">No-unsure Ablation Overall</div>
        <div class="metric">{esc(((ablation_metrics.get('word_level') or {}).get(metric_bucket) or {}).get(metric_name, ''))}</div>
      </div>
      <div class="card">
        <div class="label">Average Delta on Selected Samples</div>
        <div class="metric">{avg_delta:.6f}</div>
      </div>
      <div class="card">
        <div class="label">Suspicious Ablation Spans in Selected Samples</div>
        <div class="metric">{total_ablation_suspicious}</div>
      </div>
    </section>

    <section class="card">
      <div class="label">Run Summary</div>
      <div style="margin-top:8px;">
        <span class="chip accent">judger summary: {esc((judger_metrics.get('summary') or {}).get('final_status_counts', {}))}</span>
        <span class="chip accent">ablation summary: {esc((ablation_metrics.get('summary') or {}).get('final_status_counts', {}))}</span>
        <span class="chip warn">selected positive={esc(len(positive_rows))}</span>
        <span class="chip warn">selected negative={esc(len(negative_rows))}</span>
      </div>
    </section>

    <section class="section">
      <div class="card">
        <h2>Largest Wins for Unsure + Judger</h2>
        <div class="lead">These are the samples where the judger configuration improves sample-level MCC the most.</div>
        {positive_table}
      </div>
    </section>

    <section class="section">
      <div class="card">
        <h2>Counterexamples Where Ablation Wins</h2>
        <div class="lead">A few reverse cases to help check whether the pattern is stable or only one-sided.</div>
        {negative_table}
      </div>
    </section>
  </main>
</body>
</html>
"""
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html_text)


def render_index_table(rows: Sequence[Dict[str, Any]], favored_side: str) -> str:
    if not rows:
        return "<div>No rows selected.</div>"
    rendered_rows = []
    for row in rows:
        sample_page = row["compare_page_name"]
        delta_text = f"{row['delta']:.6f}" if row.get("delta") is not None else ""
        notes = "".join(
            make_chip(note, "accent" if "clean" in note or "uncertainty" in note else "warn")
            for note in row["notes"]
        )
        suspicious_count = len(row["ablation_suspicious_spans"])
        direct_count = row["judger_direct_item_count"]
        verdict_cls = "good" if favored_side == "judger" else "bad"
        rendered_rows.append(
            "<tr>"
            f"<td><a href=\"{esc(sample_page)}\">{esc(row['sample_id'])}</a></td>"
            f"<td>{esc(row['sample_index'])}</td>"
            f"<td><span class=\"chip {verdict_cls}\">{esc(delta_text)}</span></td>"
            f"<td>{esc(row['judger_metric'])}</td>"
            f"<td>{esc(row['ablation_metric'])}</td>"
            f"<td>{esc(row['judger_status'])}</td>"
            f"<td>{esc(row['ablation_status'])}</td>"
            f"<td>{esc(direct_count)}</td>"
            f"<td>{esc(suspicious_count)}</td>"
            f"<td>{notes}</td>"
            "</tr>"
        )
    return (
        "<table><thead><tr>"
        "<th>sample</th><th>idx</th><th>delta</th><th>judger</th><th>ablation</th>"
        "<th>judger status</th><th>ablation status</th><th>direct items</th><th>ablation suspicious spans</th><th>notes</th>"
        "</tr></thead><tbody>"
        + "".join(rendered_rows)
        + "</tbody></table>"
    )


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def render_single_report(
    *,
    render_script: str,
    output_path: str,
    sample_id: str,
    html_path: str,
    svg_path: str,
    force_rerender: bool,
) -> None:
    if not force_rerender and os.path.exists(html_path) and os.path.exists(svg_path):
        return
    cmd = [
        sys.executable,
        render_script,
        "--output_path",
        output_path,
        "--sample_id",
        sample_id,
        "--html_path",
        html_path,
        "--svg_path",
        svg_path,
    ]
    subprocess.run(cmd, check=True)


def parse_sample_ids_arg(raw_value: str) -> List[str]:
    if not raw_value:
        return []
    parts = re.split(r"[\s,]+", raw_value.strip())
    out: List[str] = []
    seen = set()
    for part in parts:
        value = part.strip()
        if not value or value in seen:
            continue
        seen.add(value)
        out.append(value)
    return out


def select_rows(
    judger_rows: Dict[str, Dict[str, Any]],
    ablation_rows: Dict[str, Dict[str, Any]],
    metric_bucket: str,
    metric_name: str,
    top_positive_k: int,
    top_negative_k: int,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    positive: List[Dict[str, Any]] = []
    negative: List[Dict[str, Any]] = []
    common_ids = sorted(set(judger_rows) & set(ablation_rows))
    for sample_id in common_ids:
        summary = build_pair_summary(
            sample_id=sample_id,
            judger_row=judger_rows[sample_id],
            ablation_row=ablation_rows[sample_id],
            metric_bucket=metric_bucket,
            metric_name=metric_name,
        )
        if summary["delta"] is None:
            continue
        if summary["delta"] >= 0:
            positive.append(summary)
        else:
            negative.append(summary)
    positive.sort(key=lambda row: (row["delta"], row["sample_index"]), reverse=True)
    negative.sort(key=lambda row: (row["delta"], row["sample_index"]))
    return positive[:top_positive_k], negative[:top_negative_k]


def select_named_rows(
    sample_ids: Sequence[str],
    judger_rows: Dict[str, Dict[str, Any]],
    ablation_rows: Dict[str, Dict[str, Any]],
    metric_bucket: str,
    metric_name: str,
) -> Tuple[List[Dict[str, Any]], List[str]]:
    selected: List[Dict[str, Any]] = []
    missing: List[str] = []
    for sample_id in sample_ids:
        if sample_id not in judger_rows or sample_id not in ablation_rows:
            missing.append(sample_id)
            continue
        selected.append(
            build_pair_summary(
                sample_id=sample_id,
                judger_row=judger_rows[sample_id],
                ablation_row=ablation_rows[sample_id],
                metric_bucket=metric_bucket,
                metric_name=metric_name,
            )
        )
    selected.sort(key=lambda row: (row["delta"] if row["delta"] is not None else float("-inf"), row["sample_index"]), reverse=True)
    return selected, missing


def main() -> None:
    args = parse_args()
    ensure_dir(args.output_dir)

    judger_rows = load_latest_jsonl_map(args.judger_output_path)
    ablation_rows = load_latest_jsonl_map(args.ablation_output_path)
    requested_sample_ids = parse_sample_ids_arg(args.sample_ids)
    missing_sample_ids: List[str] = []
    if requested_sample_ids:
        positive_rows, missing_sample_ids = select_named_rows(
            sample_ids=requested_sample_ids,
            judger_rows=judger_rows,
            ablation_rows=ablation_rows,
            metric_bucket=args.metric_bucket,
            metric_name=args.metric_name,
        )
        negative_rows = []
    else:
        positive_rows, negative_rows = select_rows(
            judger_rows=judger_rows,
            ablation_rows=ablation_rows,
            metric_bucket=args.metric_bucket,
            metric_name=args.metric_name,
            top_positive_k=args.top_positive_k,
            top_negative_k=args.top_negative_k,
        )

    reports_dir = os.path.join(args.output_dir, "reports")
    compare_dir = os.path.join(args.output_dir, "compare_pages")
    ensure_dir(reports_dir)
    ensure_dir(compare_dir)

    for side in ["judger", "ablation"]:
        ensure_dir(os.path.join(reports_dir, side))

    selected_rows = list(positive_rows) + list(negative_rows)
    for row in selected_rows:
        sample_slug = safe_slug(row["sample_id"])
        judger_html = os.path.join(reports_dir, "judger", f"{sample_slug}.html")
        judger_svg = os.path.join(reports_dir, "judger", f"{sample_slug}.flow.svg")
        ablation_html = os.path.join(reports_dir, "ablation", f"{sample_slug}.html")
        ablation_svg = os.path.join(reports_dir, "ablation", f"{sample_slug}.flow.svg")
        render_single_report(
            render_script=args.render_script,
            output_path=args.judger_output_path,
            sample_id=row["sample_id"],
            html_path=judger_html,
            svg_path=judger_svg,
            force_rerender=args.force_rerender,
        )
        render_single_report(
            render_script=args.render_script,
            output_path=args.ablation_output_path,
            sample_id=row["sample_id"],
            html_path=ablation_html,
            svg_path=ablation_svg,
            force_rerender=args.force_rerender,
        )

        compare_page_name = f"{sample_slug}.compare.html"
        compare_page_path = os.path.join(compare_dir, compare_page_name)
        row["compare_page_name"] = os.path.join("compare_pages", compare_page_name)
        render_compare_page(
            summary=row,
            page_title=f"{row['sample_id']} | delta={row['delta']:.6f}",
            judger_report_path=judger_html,
            ablation_report_path=ablation_html,
            output_path=compare_page_path,
        )

    judger_metrics = load_json_if_exists(derive_metrics_path(args.judger_output_path))
    ablation_metrics = load_json_if_exists(derive_metrics_path(args.ablation_output_path))
    render_index_page(
        output_path=os.path.join(args.output_dir, "index.html"),
        judger_metrics=judger_metrics,
        ablation_metrics=ablation_metrics,
        positive_rows=positive_rows,
        negative_rows=negative_rows,
        metric_bucket=args.metric_bucket,
        metric_name=args.metric_name,
    )

    summary_payload = {
        "ablation_output_path": os.path.abspath(args.ablation_output_path),
        "judger_output_path": os.path.abspath(args.judger_output_path),
        "metric_bucket": args.metric_bucket,
        "metric_name": args.metric_name,
        "requested_sample_ids": requested_sample_ids,
        "missing_sample_ids": missing_sample_ids,
        "top_positive_k": args.top_positive_k,
        "top_negative_k": args.top_negative_k,
        "selected_positive": positive_rows,
        "selected_negative": negative_rows,
    }
    with open(os.path.join(args.output_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, ensure_ascii=False, indent=2)

    print(f"output_dir={os.path.abspath(args.output_dir)}")
    print(f"index={os.path.abspath(os.path.join(args.output_dir, 'index.html'))}")
    print(f"summary={os.path.abspath(os.path.join(args.output_dir, 'summary.json'))}")


if __name__ == "__main__":
    main()
