#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import copy
import json
import os
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

from build_direct_aggregator_metrics import compute_word_metrics_dataset
from qe_pipeline.common import load_jsonl_rows, save_json, save_jsonl, utcnow_iso
from qe_pipeline.judge_metrics import compute_direct_judger_unsure_token_metrics
from run_qe_direct_judger import (
    build_direct_judger_stats,
    refresh_final_summary,
    summarize_rows,
)


VALID_DECISIONS = {"RESOLVED_KEEP", "RESOLVED_DROP"}
DEFAULT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INPUT_DIR = (
    DEFAULT_ROOT
    / "results"
    / "u_marl_pipeline_instruct_sft_agents"
    / "instruct_sft_agents_5primary_lang_enhanced_judge"
    / "instruct-2507_mr_3b_delta"
)
DEFAULT_PREDICTIONS = (
    DEFAULT_ROOT
    / "post_training"
    / "phase1_judger_sft"
    / "inference"
    / "results"
    / "instruct_no_reason_judger_real26000_plus_instruct_test450_4to1_epoch_sweep"
    / "instruct_no_reason_judger_real26000_plus_instruct_test450_4to1_epoch-4.test_unsure_predictions.jsonl"
)
DEFAULT_JUDGE_MODEL = (
    DEFAULT_ROOT
    / "post_training"
    / "phase1_judger_sft"
    / "models"
    / "instruct_no_reason_judger_real26000_plus_instruct_test450_4to1"
    / "epoch-4"
)
DEFAULT_OUTPUT_DIR = (
    DEFAULT_ROOT
    / "results"
    / "u_marl_pipeline_instruct_sft_agents"
    / "instruct_sft_agents_5primary_sft_judge_epoch4_backfill"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Backfill existing U-MARL pipeline outputs with cached SFT judge predictions "
            "and rebuild final metrics without rerunning any LLM."
        )
    )
    parser.add_argument(
        "--input_jsonl",
        action="append",
        default=[],
        help="Input in dataset=path form. Defaults to en-mr-2022 and en-mr-2023 cached outputs.",
    )
    parser.add_argument("--predictions_jsonl", default=str(DEFAULT_PREDICTIONS))
    parser.add_argument("--judge_model_path", default=str(DEFAULT_JUDGE_MODEL))
    parser.add_argument("--output_dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--missing_decision", choices=sorted(VALID_DECISIONS), default="RESOLVED_DROP")
    return parser.parse_args()


def default_inputs() -> List[Tuple[str, Path]]:
    return [
        ("en-mr-2022", DEFAULT_INPUT_DIR / "output_en-mr-2022-test-span.jsonl"),
        ("en-mr-2023", DEFAULT_INPUT_DIR / "output_en-mr-2023-test-span.jsonl"),
    ]


def parse_input_specs(specs: Sequence[str]) -> List[Tuple[str, Path]]:
    if not specs:
        return default_inputs()
    parsed: List[Tuple[str, Path]] = []
    for spec in specs:
        if "=" not in spec:
            raise ValueError(f"--input_jsonl must use dataset=path form: {spec}")
        dataset, raw_path = spec.split("=", 1)
        dataset = dataset.strip()
        if not dataset:
            raise ValueError(f"Empty dataset in --input_jsonl: {spec}")
        parsed.append((dataset, Path(raw_path).expanduser().resolve()))
    return parsed


def normalize_decision(decision: Any) -> str:
    text = str(decision or "").strip().upper()
    return text if text in VALID_DECISIONS else ""


def load_prediction_map(path: Path) -> Dict[Tuple[str, str, str], Dict[str, Any]]:
    pred_map: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
    duplicate_keys: Counter[Tuple[str, str, str]] = Counter()
    with path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if not isinstance(obj, dict):
                raise ValueError(f"Prediction line {line_no} is not a JSON object: {path}")
            key = (
                str(obj.get("dataset", "") or ""),
                str(obj.get("sample_id", "") or ""),
                str(obj.get("item_id", "") or ""),
            )
            if not all(key):
                raise ValueError(f"Prediction line {line_no} misses dataset/sample_id/item_id: {path}")
            if key in pred_map:
                duplicate_keys[key] += 1
            pred_map[key] = obj
    if duplicate_keys:
        print(f"[warn] duplicate prediction keys overwritten: {sum(duplicate_keys.values())}")
    return pred_map


def build_target_state_from_prediction(
    prediction: Dict[str, Any],
    *,
    judge_model_path: str,
) -> Tuple[Dict[str, Any], bool]:
    decision = normalize_decision(prediction.get("predicted_decision") or prediction.get("decision"))
    is_valid = bool(prediction.get("is_valid")) and bool(decision)
    if not is_valid:
        decision = "RESOLVED_DROP"
    final_response = str(prediction.get("final_response") or f"<decision>{decision}</decision>")
    raw_response = str(prediction.get("raw_response") or final_response)
    return (
        {
            "attempt_count": 1,
            "max_attempt_count": 3,
            "raw_response": raw_response,
            "final_response": final_response,
            "has_think_tag": bool(prediction.get("has_think_tag")),
            "is_valid": True,
            "parse_tier": str(prediction.get("parse_tier") or ("strict_xml" if is_valid else "invalid_prediction_default_drop")),
            "parse_errors": [] if is_valid else ["SFT_JUDGE_PREDICTION_INVALID_DEFAULT_DROP"],
            "decision": decision,
            "sft_judge_backfill": {
                "source": "cached_epoch_prediction",
                "prediction_is_valid": bool(prediction.get("is_valid")),
                "prediction_parse_tier": str(prediction.get("parse_tier") or ""),
                "judge_model_path": judge_model_path,
            },
        },
        is_valid,
    )


def build_missing_target_state(*, missing_decision: str, judge_model_path: str) -> Dict[str, Any]:
    return {
        "attempt_count": 1,
        "max_attempt_count": 3,
        "raw_response": f"<decision>{missing_decision}</decision>",
        "final_response": f"<decision>{missing_decision}</decision>",
        "has_think_tag": False,
        "is_valid": True,
        "parse_tier": "missing_prediction_default_drop",
        "parse_errors": ["SFT_JUDGE_PREDICTION_MISSING_DEFAULT_DROP"],
        "decision": missing_decision,
        "sft_judge_backfill": {
            "source": "missing_prediction_default",
            "prediction_is_valid": False,
            "prediction_parse_tier": "",
            "judge_model_path": judge_model_path,
        },
    }


def output_name_for_dataset(dataset: str) -> str:
    return f"output_{dataset}-test-span.jsonl"


def metric_items_from_rows(rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [
        {
            "sample": row,
            "is_valid": str((row.get("final") or {}).get("status", "")) == "final",
            "spans": list((row.get("final") or {}).get("final_spans") or []),
        }
        for row in rows
    ]


def rebuild_dataset(
    *,
    dataset: str,
    input_path: Path,
    output_dir: Path,
    prediction_map: Dict[Tuple[str, str, str], Dict[str, Any]],
    judge_model_path: str,
    missing_decision: str,
) -> Dict[str, Any]:
    rows = [copy.deepcopy(row) for row in load_jsonl_rows(str(input_path))]
    counts: Counter[str] = Counter()

    for row in rows:
        sample_id = str(row.get("sample_id", "") or "")
        items = ((row.get("direct_judger") or {}).get("items") or [])
        for item in items:
            item_id = str(item.get("item_id", "") or "")
            key = (dataset, sample_id, item_id)
            prediction = prediction_map.get(key)
            if prediction is None:
                counts["missing_prediction_count"] += 1
                item["target_14b"] = build_missing_target_state(
                    missing_decision=missing_decision,
                    judge_model_path=judge_model_path,
                )
            else:
                target_state, prediction_was_valid = build_target_state_from_prediction(
                    prediction,
                    judge_model_path=judge_model_path,
                )
                item["target_14b"] = target_state
                counts["matched_prediction_count"] += 1
                if not prediction_was_valid:
                    counts["invalid_prediction_default_drop_count"] += 1
        refresh_final_summary(row)

    output_path = output_dir / output_name_for_dataset(dataset)
    metrics_path = output_path.with_suffix("").with_suffix(".metrics.json")
    word_level, _ = compute_word_metrics_dataset(metric_items_from_rows(rows))
    metrics = {
        "metric_name": "sft_judge_epoch4_backfilled_pipeline",
        "generated_at": utcnow_iso(),
        "run_finished_at": datetime.now(timezone.utc).isoformat(),
        "dataset": dataset,
        "source_output_path": str(input_path.resolve()),
        "output_path": str(output_path.resolve()),
        "judge_model_path": judge_model_path,
        "missing_prediction_policy": missing_decision,
        "summary": summarize_rows(rows),
        "direct_judger": build_direct_judger_stats(rows),
        "word_level": word_level,
        "judge_unsure_token_level": {
            "candidate_invalid_skipped": compute_direct_judger_unsure_token_metrics(rows, invalid_as_drop=False),
            "candidate_invalid_as_drop": compute_direct_judger_unsure_token_metrics(rows, invalid_as_drop=True),
        },
        "backfill": dict(counts),
    }
    save_jsonl(str(output_path), rows)
    save_json(str(metrics_path), metrics)
    return {
        "dataset": dataset,
        "row_count": len(rows),
        "output_jsonl": str(output_path.resolve()),
        "metrics_json": str(metrics_path.resolve()),
        "metrics": metrics,
    }


def main() -> None:
    args = parse_args()
    input_specs = parse_input_specs(args.input_jsonl)
    predictions_path = Path(args.predictions_jsonl).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    missing_inputs = [path for _, path in input_specs if not path.exists()]
    if missing_inputs:
        raise FileNotFoundError("Missing input jsonl:\n" + "\n".join(str(path) for path in missing_inputs))
    if not predictions_path.exists():
        raise FileNotFoundError(f"Missing predictions jsonl: {predictions_path}")

    prediction_map = load_prediction_map(predictions_path)
    per_dataset: Dict[str, Any] = {}
    all_rows: List[Dict[str, Any]] = []

    for dataset, input_path in input_specs:
        result = rebuild_dataset(
            dataset=dataset,
            input_path=input_path,
            output_dir=output_dir,
            prediction_map=prediction_map,
            judge_model_path=str(Path(args.judge_model_path).expanduser().resolve()),
            missing_decision=args.missing_decision,
        )
        per_dataset[dataset] = result
        all_rows.extend(load_jsonl_rows(result["output_jsonl"]))

    combined = {
        "generated_at": utcnow_iso(),
        "predictions_jsonl": str(predictions_path),
        "judge_model_path": str(Path(args.judge_model_path).expanduser().resolve()),
        "missing_prediction_policy": args.missing_decision,
        "per_dataset": per_dataset,
        "combined": {
            "row_count": len(all_rows),
            "judge_unsure_token_level": {
                "candidate_invalid_skipped": compute_direct_judger_unsure_token_metrics(all_rows, invalid_as_drop=False),
                "candidate_invalid_as_drop": compute_direct_judger_unsure_token_metrics(all_rows, invalid_as_drop=True),
            },
        },
    }
    summary_path = output_dir / "sft_judge_epoch4_backfill_summary.json"
    save_json(str(summary_path), combined)
    print(f"summary_path={summary_path}")
    for dataset, payload in per_dataset.items():
        wl = (((payload.get("metrics") or {}).get("word_level") or {}).get("calculate_invalid") or {})
        backfill = ((payload.get("metrics") or {}).get("backfill") or {})
        print(
            f"{dataset}: P={wl.get('Precision'):.6f} R={wl.get('Recall'):.6f} "
            f"F1={wl.get('F1'):.6f} MCC={wl.get('MCC'):.6f} backfill={backfill}"
        )
    overall = (((combined.get("combined") or {}).get("judge_unsure_token_level") or {}).get("candidate_invalid_as_drop") or {}).get("overall") or {}
    print(
        "combined_judge_unsure_token_level: "
        f"P={overall.get('Precision'):.6f} R={overall.get('Recall'):.6f} "
        f"F1={overall.get('F1'):.6f} MCC={overall.get('MCC'):.6f} "
        f"counts={{TP:{overall.get('TP')}, FP:{overall.get('FP')}, FN:{overall.get('FN')}, TN:{overall.get('TN')}}}"
    )


if __name__ == "__main__":
    main()
