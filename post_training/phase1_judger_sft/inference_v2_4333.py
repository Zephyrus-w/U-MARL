#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Sequence


SCRIPT_DIR = Path(__file__).resolve().parent
V2_ROOT = SCRIPT_DIR.parent.parent
V2_SRC_DIR = V2_ROOT / "src"

if str(V2_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(V2_SRC_DIR))

from build_direct_aggregator_metrics import (  # noqa: E402
    compute_unsure_subset_metrics_dataset,
    compute_unsure_subset_metrics_per_sample,
)
from qe_pipeline.common import (  # noqa: E402
    derive_checkpoint_path,
    derive_metrics_path,
    derive_state_path,
    derive_trace_path,
    load_json_if_exists,
    load_jsonl_rows,
    save_json,
    save_jsonl,
    utcnow_iso,
)


DEFAULT_INPUT_PATH = str(V2_ROOT / "post_training" / "raw_data" / "en-mr-2022-train-span-4333.json")
DEFAULT_MODEL_PATH = "${MODEL_ROOT}/Qwen3-4B-Thinking-2507"
DEFAULT_OUTPUT_DIR = str(SCRIPT_DIR / "data" / "sample_result" / "Qwen3-4B-Thinking-2507" / "4333")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Summarize the V2 4333-sample run and build judger unsure-subset token-level metrics."
    )
    parser.add_argument("--input_path", type=str, default=DEFAULT_INPUT_PATH)
    parser.add_argument("--model_path", type=str, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--output_dir", type=str, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--final_output_path", type=str, default="")
    parser.add_argument("--primary_output_path", type=str, default="")
    parser.add_argument("--report_path", type=str, default="")
    parser.add_argument("--per_sample_path", type=str, default="")
    return parser.parse_args()


def derive_output_paths(output_dir: Path, input_path: Path) -> Dict[str, Path]:
    stem = input_path.stem
    base_name = f"output_{stem}"
    final_output_path = output_dir / f"{base_name}.jsonl"
    primary_output_path = output_dir / f"{base_name}.primary_only.jsonl"
    return {
        "primary_output_path": primary_output_path,
        "final_output_path": final_output_path,
        "primary_log_path": output_dir / f"{base_name}.primary_only.log",
        "final_log_path": output_dir / f"{base_name}.direct_judger.log",
    }


def count_unsure_items(row: Dict[str, Any]) -> int:
    return len(((row.get("direct_judger") or {}).get("items") or []))


def has_primary_valid_unsure(row: Dict[str, Any]) -> bool:
    return bool((row.get("primary") or {}).get("all_agents_valid")) and count_unsure_items(row) > 0


def build_per_sample_rows(rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    per_sample_rows: List[Dict[str, Any]] = []
    for row in rows:
        final = row.get("final") or {}
        direct_judger = row.get("direct_judger") or {}
        status = str(final.get("status", "") or "")
        resolved_spans = list(final.get("resolved_unsure_spans") or [])
        metric = None
        if status == "final":
            metric = compute_unsure_subset_metrics_per_sample(row, resolved_spans)

        per_sample_rows.append(
            {
                "sample_id": str(row.get("sample_id", "") or ""),
                "sample_index": int(row.get("sample_index", -1)),
                "primary_all_agents_valid": bool((row.get("primary") or {}).get("all_agents_valid")),
                "direct_judger_item_count": count_unsure_items(row),
                "direct_judger_complete": bool(direct_judger.get("complete")),
                "final_status": status,
                "resolved_keep_item_ids": list(final.get("resolved_keep_item_ids") or []),
                "resolved_drop_item_ids": list(final.get("resolved_drop_item_ids") or []),
                "invalid_direct_judger_item_ids": list(final.get("invalid_direct_judger_item_ids") or []),
                "resolved_unsure_spans": resolved_spans,
                "judger_unsure_subset_word_level": metric,
            }
        )
    return per_sample_rows


def build_judger_unsure_subset_summary(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    eligible_rows = [row for row in rows if has_primary_valid_unsure(row)]
    finalized_rows = [
        row for row in eligible_rows if str((row.get("final") or {}).get("status", "") or "") == "final"
    ]
    excluded_counter = Counter(
        str((row.get("final") or {}).get("status", "") or "unknown")
        for row in eligible_rows
        if str((row.get("final") or {}).get("status", "") or "") != "final"
    )
    metric_items = [
        {
            "sample": row,
            "spans": list((row.get("final") or {}).get("resolved_unsure_spans") or []),
        }
        for row in finalized_rows
    ]
    resolved_span_count = sum(len(item["spans"]) for item in metric_items)

    return {
        "definition": (
            "Use final.resolved_unsure_spans as the judger-selected BAD spans and compute token-level "
            "metrics on the unsure subset only, matching build_direct_aggregator_metrics."
        ),
        "eligible_primary_valid_with_unsure_sample_count": len(eligible_rows),
        "finalized_sample_count": len(finalized_rows),
        "excluded_status_counts": dict(sorted(excluded_counter.items())),
        "resolved_unsure_span_count": resolved_span_count,
        "word_level": compute_unsure_subset_metrics_dataset(metric_items),
    }


def main() -> None:
    args = parse_args()
    input_path = Path(args.input_path).resolve()
    output_dir = Path(args.output_dir).resolve()
    derived = derive_output_paths(output_dir=output_dir, input_path=input_path)

    primary_output_path = Path(args.primary_output_path).resolve() if args.primary_output_path else derived["primary_output_path"]
    final_output_path = Path(args.final_output_path).resolve() if args.final_output_path else derived["final_output_path"]
    primary_checkpoint_path = Path(derive_checkpoint_path(str(primary_output_path)))
    primary_trace_path = Path(derive_trace_path(str(primary_output_path)))
    primary_state_path = Path(derive_state_path(str(primary_output_path)))
    primary_metrics_path = Path(derive_metrics_path(str(primary_output_path)))
    final_checkpoint_path = Path(derive_checkpoint_path(str(final_output_path)))
    final_trace_path = Path(derive_trace_path(str(final_output_path)))
    final_state_path = Path(derive_state_path(str(final_output_path)))
    final_metrics_path = Path(derive_metrics_path(str(final_output_path)))

    if not final_output_path.exists():
        raise FileNotFoundError(f"Missing final output path: {final_output_path}")

    report_path = (
        Path(args.report_path).resolve()
        if args.report_path
        else final_output_path.with_name(final_output_path.stem + ".phase1_judger_sft.report.json")
    )
    per_sample_path = (
        Path(args.per_sample_path).resolve()
        if args.per_sample_path
        else final_output_path.with_name(final_output_path.stem + ".judger_unsure_subset.per_sample.jsonl")
    )

    rows = load_jsonl_rows(str(final_output_path))
    primary_metrics = load_json_if_exists(str(primary_metrics_path))
    final_metrics = load_json_if_exists(str(final_metrics_path))
    final_state = load_json_if_exists(str(final_state_path))

    per_sample_rows = build_per_sample_rows(rows)
    save_jsonl(str(per_sample_path), per_sample_rows)

    artifacts = {
        "input_path": str(input_path),
        "model_path": str(Path(args.model_path).resolve()),
        "output_dir": str(output_dir),
        "primary_output_path": str(primary_output_path),
        "final_output_path": str(final_output_path),
        "primary_log_path": str(derived["primary_log_path"]),
        "final_log_path": str(derived["final_log_path"]),
        "primary_checkpoint_path": str(primary_checkpoint_path),
        "final_checkpoint_path": str(final_checkpoint_path),
        "primary_trace_path": str(primary_trace_path),
        "final_trace_path": str(final_trace_path),
        "primary_state_path": str(primary_state_path),
        "final_state_path": str(final_state_path),
        "primary_metrics_path": str(primary_metrics_path),
        "final_metrics_path": str(final_metrics_path),
        "report_path": str(report_path),
        "per_sample_path": str(per_sample_path),
    }
    artifact_exists = {
        key: Path(path).exists() for key, path in artifacts.items() if key.endswith("_path") or key == "output_dir"
    }
    artifact_exists["report_path"] = True

    report = {
        "report_name": "phase1_judger_sft_v2_4333",
        "generated_at": utcnow_iso(),
        "artifacts": artifacts,
        "artifact_exists": artifact_exists,
        "pipeline": {
            "primary_summary": (primary_metrics or {}).get("summary"),
            "final_summary": (final_metrics or {}).get("summary"),
            "final_word_level": (final_metrics or {}).get("word_level"),
            "direct_judger": (final_metrics or {}).get("direct_judger"),
            "final_state_summary": (final_state or {}).get("summary"),
        },
        "judger_unsure_subset_token_level": build_judger_unsure_subset_summary(rows),
        "per_sample_record_count": len(per_sample_rows),
    }
    save_json(str(report_path), report)

    print(f"final_output_path={final_output_path}")
    print(f"per_sample_path={per_sample_path}")
    print(f"report_path={report_path}")
    print(
        "judger_unsure_subset_token_level="
        + json.dumps(report["judger_unsure_subset_token_level"], ensure_ascii=False)
    )


if __name__ == "__main__":
    main()
