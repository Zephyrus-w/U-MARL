#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List

from build_judger_sft_data import (
    DEFAULT_SEED,
    decision_counts,
    iter_jsonl,
    make_direct_judge_examples,
)


PHASE_ROOT = Path(__file__).resolve().parent
V2_ROOT = PHASE_ROOT.parents[1]
DEFAULT_RESULT_JSONL = (
    PHASE_ROOT
    / "data/sample_result/Qwen3-4B-Instruct-2507/26000/output_en-mr-2022-train-span-26000.jsonl"
)
DEFAULT_PROMPT_PATH = V2_ROOT / "prompts/direct_judge.txt"
DEFAULT_OUTPUT_DIR = PHASE_ROOT / "data/train"
DEFAULT_OUTPUT_NAME = "direct_judger_real_unsure_26000_sft_train.jsonl"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build direct-judger SFT data from real pipeline unsure items only. "
            "No synthetic gold-token-only examples are added."
        )
    )
    parser.add_argument("--result_jsonl", default=str(DEFAULT_RESULT_JSONL))
    parser.add_argument("--prompt_path", default=str(DEFAULT_PROMPT_PATH))
    parser.add_argument("--output_dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--output_name", default=DEFAULT_OUTPUT_NAME)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--shuffle", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


def write_jsonl(path: Path, rows: Iterable[Dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    args = parse_args()
    result_jsonl = Path(args.result_jsonl).resolve()
    prompt_path = Path(args.prompt_path).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_path = output_dir / args.output_name
    report_path = output_path.with_name(output_path.stem + ".report.json")

    prompt_template = prompt_path.read_text(encoding="utf-8")
    rows = list(iter_jsonl(result_jsonl))
    primary_valid_rows = [row for row in rows if bool((row.get("primary") or {}).get("all_agents_valid"))]

    examples, direct_stats = make_direct_judge_examples(prompt_template, primary_valid_rows)
    if args.shuffle:
        random.Random(args.seed).shuffle(examples)

    write_jsonl(output_path, examples)

    output_counts = Counter(example["output"] for example in examples)
    report: Dict[str, Any] = {
        "result_jsonl": str(result_jsonl),
        "prompt_path": str(prompt_path),
        "output_path": str(output_path),
        "seed": args.seed,
        "shuffle": bool(args.shuffle),
        "format": {
            "jsonl_fields": ["input", "output"],
            "output_template": "<decision>RESOLVED_KEEP|RESOLVED_DROP</decision>",
            "note": "Only real direct_judger unsure items are used; no gold-token-only synthetic examples are added.",
        },
        "counts": {
            "rows": len(rows),
            "primary_valid_rows": len(primary_valid_rows),
            "total_examples": len(examples),
            "output_counts": dict(output_counts),
            "decision_counts": dict(decision_counts(examples)),
        },
        "direct_item_stats": direct_stats,
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"output_path={output_path}")
    print(f"report_path={report_path}")
    print(json.dumps(report["counts"], ensure_ascii=False, indent=2))
    print(json.dumps(report["direct_item_stats"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
