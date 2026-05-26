#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List

from qe_pipeline.common import load_jsonl_rows, save_json, utcnow_iso
from qe_pipeline.judge_metrics import compute_direct_judger_unsure_token_metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize instruct-SFT-agent U-MARL runs across datasets.")
    parser.add_argument("--output_jsonl", action="append", required=True)
    parser.add_argument("--metrics_json", action="append", default=[])
    parser.add_argument("--output_path", required=True)
    return parser.parse_args()


def dataset_name(path: Path) -> str:
    name = path.name
    if "2022" in name:
        return "en-mr-2022"
    if "2023" in name:
        return "en-mr-2023"
    return path.stem


def load_json(path: Path) -> Dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        data = json.load(handle)
    return data if isinstance(data, dict) else {}


def main() -> None:
    args = parse_args()
    output_paths = [Path(path).resolve() for path in args.output_jsonl]
    metrics_paths = [Path(path).resolve() for path in args.metrics_json]
    missing = [path for path in [*output_paths, *metrics_paths] if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing required paths:\n" + "\n".join(str(path) for path in missing))

    all_rows: List[Dict[str, Any]] = []
    per_dataset: Dict[str, Any] = {}
    for output_path in output_paths:
        rows = load_jsonl_rows(str(output_path))
        all_rows.extend(rows)
        per_dataset[dataset_name(output_path)] = {
            "output_jsonl": str(output_path),
            "row_count": len(rows),
            "judge_unsure_token_level": {
                "candidate_invalid_skipped": compute_direct_judger_unsure_token_metrics(rows, invalid_as_drop=False),
                "candidate_invalid_as_drop": compute_direct_judger_unsure_token_metrics(rows, invalid_as_drop=True),
            },
        }

    metric_payloads = {
        dataset_name(path): load_json(path)
        for path in metrics_paths
    }
    for name, payload in metric_payloads.items():
        per_dataset.setdefault(name, {})["metrics_json"] = payload

    report = {
        "generated_at": utcnow_iso(),
        "output_jsonls": [str(path) for path in output_paths],
        "metrics_jsons": [str(path) for path in metrics_paths],
        "per_dataset": per_dataset,
        "combined": {
            "row_count": len(all_rows),
            "judge_unsure_token_level": {
                "candidate_invalid_skipped": compute_direct_judger_unsure_token_metrics(all_rows, invalid_as_drop=False),
                "candidate_invalid_as_drop": compute_direct_judger_unsure_token_metrics(all_rows, invalid_as_drop=True),
            },
        },
    }
    save_json(str(Path(args.output_path).resolve()), report)
    print(f"summary_path={Path(args.output_path).resolve()}")
    print(json.dumps(report["combined"]["judge_unsure_token_level"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
