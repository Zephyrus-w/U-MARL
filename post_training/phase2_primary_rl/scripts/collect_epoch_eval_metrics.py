#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple


DEFAULT_EVAL_ROOT = Path(
    "${REPO_ROOT}/post_training/phase2_primary_rl/results/"
    "instruct_sft_bases_atgrpo/epoch_eval_gpu01"
)
COUNT_KEYS = ("TP", "FN", "FP", "TN", "G", "P", "num_tokens", "num_samples")
LANG_PAIRS = ("zh-en", "en-de", "en-mr")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Collect U-MARL epoch evaluation metrics and plot MCC/F1 curves.")
    parser.add_argument("--eval_root", default=str(DEFAULT_EVAL_ROOT))
    parser.add_argument("--epochs", default="1,2,3,4,5,6")
    parser.add_argument("--metric_mode", default="calculate_invalid", choices=["calculate_invalid", "not_calculate_invalid"])
    parser.add_argument("--output_json", default="")
    parser.add_argument("--output_csv", default="")
    parser.add_argument("--mcc_plot", default="")
    parser.add_argument("--f1_plot", default="")
    parser.add_argument(
        "--language_pair",
        default="",
        help="Language pair for metric filenames. Auto-detected from eval_root when omitted; fallback is en-mr.",
    )
    parser.add_argument(
        "--test_files",
        default="",
        help="Comma-separated test json filenames. Overrides --language_pair when provided.",
    )
    return parser.parse_args()


def normalize_language_pair(value: str) -> str:
    text = (value or "").strip().lower().replace("_", "-")
    return text if text in LANG_PAIRS else ""


def infer_language_pair(*texts: str) -> str:
    haystack = " ".join(texts).lower().replace("_", "-")
    for lang_pair in LANG_PAIRS:
        if lang_pair in haystack:
            return lang_pair
    return "en-mr"


def label_for_test_file(test_file: str) -> str:
    stem = Path(test_file).name
    match = re.search(r"-(20[0-9]{2})-test-span(?:\.json)?$", stem)
    if match:
        return match.group(1)
    return stem.replace(".json", "")


def dataset_files(language_pair: str, test_files: str) -> List[Tuple[str, str]]:
    if test_files.strip():
        files = [item.strip() for item in test_files.split(",") if item.strip()]
    else:
        files = [f"{language_pair}-2022-test-span.json", f"{language_pair}-2023-test-span.json"]
    return [(label_for_test_file(test_file), f"output_{Path(test_file).stem}.metrics.json") for test_file in files]


def safe_div(num: float, den: float) -> float:
    return float(num) / float(den) if den else 0.0


def metrics_from_counts(counts: Dict[str, Any]) -> Dict[str, Any]:
    tp = int(counts.get("TP", 0) or 0)
    fn = int(counts.get("FN", 0) or 0)
    fp = int(counts.get("FP", 0) or 0)
    tn = int(counts.get("TN", 0) or 0)
    precision = safe_div(tp, tp + fp)
    recall = safe_div(tp, tp + fn)
    f1 = safe_div(2 * precision * recall, precision + recall)
    denom = (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)
    mcc = safe_div(tp * tn - fp * fn, math.sqrt(denom)) if denom > 0 else 0.0
    out = {
        "TP": tp,
        "FN": fn,
        "FP": fp,
        "TN": tn,
        "G": int(counts.get("G", tp + fn) or 0),
        "P": int(counts.get("P", tp + fp) or 0),
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
        "MCC": mcc,
        "num_tokens": int(counts.get("num_tokens", tp + fn + fp + tn) or 0),
        "num_samples": int(counts.get("num_samples", 0) or 0),
    }
    return out


def add_counts(dst: Dict[str, int], src: Dict[str, Any]) -> None:
    for key in COUNT_KEYS:
        dst[key] = int(dst.get(key, 0)) + int(src.get(key, 0) or 0)


def find_metrics_file(epoch_dir: Path, filename: str) -> Optional[Path]:
    candidates = sorted(epoch_dir.glob(f"**/{filename}"))
    return candidates[0] if candidates else None


def load_word_metric(path: Path, metric_mode: str) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    word = (payload.get("word_level") or {}).get(metric_mode) or {}
    if not word:
        raise ValueError(f"Missing word_level.{metric_mode}: {path}")
    return metrics_from_counts(word) | {
        "source_metric": str(path),
        "metric_name": payload.get("metric_name", ""),
    }


def build_rows(
    eval_root: Path,
    epochs: Iterable[int],
    metric_mode: str,
    language_pair: str,
    test_files: str,
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    files = dataset_files(language_pair, test_files)
    for epoch in epochs:
        epoch_dir = eval_root / "pipeline" / f"epoch_{epoch}"
        combined_counts: Dict[str, int] = {}
        for dataset, filename in files:
            metric_path = find_metrics_file(epoch_dir, filename)
            if metric_path is None:
                continue
            metric = load_word_metric(metric_path, metric_mode)
            add_counts(combined_counts, metric)
            rows.append({"epoch": epoch, "language_pair": language_pair, "dataset": dataset, "metric_mode": metric_mode, **metric})
        if combined_counts:
            rows.append(
                {
                    "epoch": epoch,
                    "language_pair": language_pair,
                    "dataset": "combined",
                    "metric_mode": metric_mode,
                    **metrics_from_counts(combined_counts),
                    "source_metric": "",
                }
            )
    return rows


def write_csv(rows: List[Dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "epoch",
        "language_pair",
        "dataset",
        "metric_mode",
        "MCC",
        "F1",
        "Precision",
        "Recall",
        "TP",
        "FN",
        "FP",
        "TN",
        "G",
        "P",
        "num_tokens",
        "num_samples",
        "source_metric",
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})


def plot_metric(rows: List[Dict[str, Any]], metric_key: str, output_path: Path, dataset_order: List[str]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(8, 4.8))
    plotted = False
    for dataset in dataset_order:
        points = sorted((int(row["epoch"]), float(row.get(metric_key, 0.0))) for row in rows if row.get("dataset") == dataset)
        if not points:
            continue
        xs, ys = zip(*points)
        plt.plot(xs, ys, marker="o", label=dataset)
        plotted = True
    plt.xlabel("Epoch")
    plt.ylabel(metric_key)
    plt.title(f"U-MARL Phase2 Agent Eval {metric_key}")
    plt.grid(True, alpha=0.3)
    if plotted:
        plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()


def main() -> None:
    args = parse_args()
    eval_root = Path(args.eval_root).resolve()
    epochs = [int(item.strip()) for item in args.epochs.split(",") if item.strip()]
    language_pair = normalize_language_pair(args.language_pair) or infer_language_pair(str(eval_root), args.test_files)
    rows = build_rows(eval_root, epochs, args.metric_mode, language_pair, args.test_files)
    output_json = Path(args.output_json or eval_root / "epoch_eval_summary.json")
    output_csv = Path(args.output_csv or eval_root / "epoch_eval_summary.csv")
    mcc_plot = Path(args.mcc_plot or eval_root / "epoch_mcc.png")
    f1_plot = Path(args.f1_plot or eval_root / "epoch_f1.png")

    output_json.parent.mkdir(parents=True, exist_ok=True)
    with output_json.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "eval_root": str(eval_root),
                "language_pair": language_pair,
                "test_files": [item.strip() for item in args.test_files.split(",") if item.strip()]
                if args.test_files.strip()
                else [f"{language_pair}-2022-test-span.json", f"{language_pair}-2023-test-span.json"],
                "metric_mode": args.metric_mode,
                "rows": rows,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )
    write_csv(rows, output_csv)
    order = [label for label, _ in dataset_files(language_pair, args.test_files)] + ["combined"]
    plot_metric(rows, "MCC", mcc_plot, order)
    plot_metric(rows, "F1", f1_plot, order)
    print(f"[collect] rows={len(rows)}")
    print(f"[collect] json={output_json}")
    print(f"[collect] csv={output_csv}")
    print(f"[collect] mcc_plot={mcc_plot}")
    print(f"[collect] f1_plot={f1_plot}")


if __name__ == "__main__":
    main()
