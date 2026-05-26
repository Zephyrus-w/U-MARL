#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple


SCRIPT_PATH = Path(__file__).resolve()
PHASE_ROOT = SCRIPT_PATH.parents[1]
V2_ROOT = SCRIPT_PATH.parents[3]
V2_SRC = V2_ROOT / "src"
sys.path.insert(0, str(V2_SRC))

from build_direct_aggregator_metrics import _build_pred_token_labels  # noqa: E402
from qe_pipeline.constants import SYSTEM_PROMPT  # noqa: E402
from run_qe_direct_judger import parse_direct_judge_response  # noqa: E402


KEEP = "RESOLVED_KEEP"
DROP = "RESOLVED_DROP"
DECISIONS = {KEEP, DROP}

DEFAULT_RESULTS_DIR = V2_ROOT / "results/Qwen3-4B-Thinking-2507_with_4B-2507-judger"
DEFAULT_2022_SOURCE_JSONL = DEFAULT_RESULTS_DIR / "output_en-mr-2022-test-span.jsonl"
if not DEFAULT_2022_SOURCE_JSONL.exists():
    DEFAULT_2022_SOURCE_JSONL = DEFAULT_RESULTS_DIR / "output_en-mr-2022-test-span..jsonl"
DEFAULT_SOURCE_JSONLS = [
    DEFAULT_2022_SOURCE_JSONL,
    DEFAULT_RESULTS_DIR / "output_en-mr-2023-test-span.jsonl",
]
DEFAULT_PROMPT_PATH = V2_ROOT / "prompts/direct_judge.txt"
DEFAULT_OUTPUT_DIR = PHASE_ROOT / "inference/results"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run a candidate direct judger on en-mr-2022/en-mr-2023 baseline unsure items "
            "and report token-level metrics against gold BAD/OK tags."
        )
    )
    parser.add_argument("--model_path", required=True, help="Path to the candidate judger model.")
    parser.add_argument(
        "--source_jsonl",
        action="append",
        default=[],
        help="Baseline result jsonl containing direct_judger.items. Can be passed multiple times.",
    )
    parser.add_argument(
        "--eval_items_jsonl",
        default="",
        help=(
            "Pre-collected eval items JSONL containing prompt, selected_tokens, gold_bad_tokens, "
            "and gold_ok_tokens. When set, source_jsonl and prompt_path are not used to build prompts."
        ),
    )
    parser.add_argument("--prompt_path", default=str(DEFAULT_PROMPT_PATH))
    parser.add_argument("--output_dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--run_name", default="")
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--max_length", type=int, default=2048)
    parser.add_argument("--max_model_len", type=int, default=0)
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.9)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top_p", type=float, default=1.0)
    parser.add_argument("--thinking", choices=["yes", "no"], default="yes")
    parser.add_argument("--ray_address", default="")
    parser.add_argument("--max_items", type=int, default=0)
    parser.add_argument("--include_reason", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--dry_run", action="store_true")
    return parser.parse_args()


def normalize_text(value: Any) -> str:
    return " ".join(str(value or "").split())


def safe_model_name(model_path: str) -> str:
    name = Path(model_path).name or "model"
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name).strip("_") or "model"


def dataset_name_from_path(path: Path) -> str:
    match = re.search(r"output_(.+?)-test-span(?:\.primary_only)?\.jsonl$", path.name)
    if match:
        return match.group(1)
    name = path.name
    if "2022" in name:
        return "en-mr-2022"
    if "2023" in name:
        return "en-mr-2023"
    return path.stem


def iter_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def row_tokens_tags(row: Dict[str, Any]) -> Tuple[List[str], List[str]]:
    raw_tokens = row.get("mt_tok_list")
    if raw_tokens is None:
        raw_tokens = row.get("mt_tok") or []
    if isinstance(raw_tokens, str):
        tokens = raw_tokens.split()
    else:
        tokens = [str(token) for token in (raw_tokens or [])]

    raw_tags = row.get("tags_list")
    if raw_tags is None:
        raw_tags = row.get("tags") or []
    if isinstance(raw_tags, str):
        tags = raw_tags.split()
    else:
        tags = [str(tag) for tag in (raw_tags or [])]

    n = min(len(tokens), len(tags))
    return tokens[:n], [str(tag).strip().upper() for tag in tags[:n]]


def item_token_counts(row: Dict[str, Any], item: Dict[str, Any]) -> Tuple[int, int]:
    metrics = ((item.get("metrics") or {}).get("original_unsure_span_word_level") or {})
    try:
        selected = int(metrics.get("num_tokens", metrics.get("P", 0)) or 0)
        gold_bad = int(metrics.get("G", 0) or 0)
        if selected > 0 or metrics:
            return selected, gold_bad
    except Exception:
        pass

    tokens, tags = row_tokens_tags(row)
    if not tokens:
        return 0, 0
    labels = _build_pred_token_labels(str(row.get("mt", "") or ""), tokens, [str(item.get("error_mt", "") or "")])
    indices = [idx for idx, is_selected in enumerate(labels[: len(tags)]) if is_selected]
    gold_bad = sum(1 for idx in indices if tags[idx] == "BAD")
    return len(indices), gold_bad


def get_baseline_decision(item: Dict[str, Any]) -> str:
    for holder_name in ("resolution", "target_14b"):
        holder = item.get(holder_name) or {}
        decision = str(holder.get("decision", "") or "").strip().upper()
        if decision in DECISIONS:
            return decision
    return ""


def render_unsure_item_xml(error_src: str, error_mt: str, reason: str) -> str:
    parts = ["<unsure>"]
    if error_src:
        parts.append(f"<error_src>{error_src}</error_src>")
    parts.append(f"<error_mt>{error_mt}</error_mt>")
    if reason:
        parts.append(f"<reason>{reason}</reason>")
    parts.append("</unsure>")
    return "".join(parts)


def render_prompt(prompt_template: str, row: Dict[str, Any], item: Dict[str, Any], *, include_reason: bool) -> str:
    unsure_item = render_unsure_item_xml(
        error_src=str(item.get("error_src", "") or ""),
        error_mt=str(item.get("error_mt", "") or ""),
        reason=str(item.get("reason", "") or "") if include_reason else "",
    )
    return (
        prompt_template.replace("{src_sentence}", str(row.get("src", "") or ""))
        .replace("{mt_sentence}", str(row.get("mt", "") or ""))
        .replace("{unsure_item}", unsure_item)
    )


def load_eval_items(
    source_paths: Sequence[Path],
    prompt_template: str,
    max_items: int = 0,
    *,
    include_reason: bool = True,
) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    for source_path in source_paths:
        dataset = dataset_name_from_path(source_path)
        for row in iter_jsonl(source_path):
            if not bool((row.get("primary") or {}).get("all_agents_valid")):
                continue
            for item in ((row.get("direct_judger") or {}).get("items") or []):
                if not isinstance(item, dict):
                    continue
                baseline_decision = get_baseline_decision(item)
                if baseline_decision not in DECISIONS:
                    continue
                selected_tokens, gold_bad_tokens = item_token_counts(row, item)
                eval_item_id = f"{dataset}::{row.get('sample_id')}::{item.get('item_id')}"
                items.append(
                    {
                        "eval_item_id": eval_item_id,
                        "dataset": dataset,
                        "source_path": str(source_path),
                        "sample_id": str(row.get("sample_id", "")),
                        "sample_index": int(row.get("sample_index", -1)),
                        "item_id": str(item.get("item_id", "")),
                        "agent_id": str(item.get("agent_id", "")),
                        "agent_tag": str(item.get("agent_tag", "")),
                        "error_src": str(item.get("error_src", "") or ""),
                        "error_mt": str(item.get("error_mt", "") or ""),
                        "reason": str(item.get("reason", "") or ""),
                        "selected_tokens": selected_tokens,
                        "gold_bad_tokens": gold_bad_tokens,
                        "gold_ok_tokens": max(selected_tokens - gold_bad_tokens, 0),
                        "baseline_decision": baseline_decision,
                        "prompt": render_prompt(prompt_template, row, item, include_reason=include_reason),
                    }
                )
                if max_items > 0 and len(items) >= max_items:
                    return items
    return items


def load_existing_predictions(path: Path) -> Dict[str, Dict[str, Any]]:
    if not path.exists():
        return {}
    out: Dict[str, Dict[str, Any]] = {}
    for row in iter_jsonl(path):
        item_id = str(row.get("eval_item_id", "") or "")
        if item_id:
            out[item_id] = row
    return out


def load_precollected_eval_items(path: Path, max_items: int = 0) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    for line_no, row in enumerate(iter_jsonl(path), 1):
        eval_item_id = str(row.get("eval_item_id", "") or "")
        prompt = str(row.get("prompt", "") or "")
        if not eval_item_id:
            raise ValueError(f"{path}:{line_no} missing eval_item_id")
        if not prompt:
            raise ValueError(f"{path}:{line_no} missing prompt")
        items.append(row)
        if max_items > 0 and len(items) >= max_items:
            break
    return items


def append_jsonl(path: Path, records: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def finalize(tp: int, fp: int, fn: int, tn: int, num_items: int, invalid_items: int = 0) -> Dict[str, Any]:
    pred_pos = tp + fp
    gold_pos = tp + fn
    total = tp + fp + fn + tn
    precision = tp / pred_pos if pred_pos else 0.0
    recall = tp / gold_pos if gold_pos else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    accuracy = (tp + tn) / total if total else 0.0
    denom = (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)
    mcc = (tp * tn - fp * fn) / math.sqrt(denom) if denom else 0.0
    return {
        "G": gold_pos,
        "P": pred_pos,
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn,
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
        "Accuracy": accuracy,
        "MCC": mcc,
        "num_tokens": total,
        "num_items": num_items,
        "invalid_items": invalid_items,
    }


def add_decision_counts(counts: Counter[str], decision: str, gold_bad: int, gold_ok: int) -> None:
    if decision == KEEP:
        counts["TP"] += gold_bad
        counts["FP"] += gold_ok
    elif decision == DROP:
        counts["FN"] += gold_bad
        counts["TN"] += gold_ok


def metric_from_items(records: Sequence[Dict[str, Any]], decision_key: str, *, invalid_as_drop: bool) -> Dict[str, Any]:
    overall: Counter[str] = Counter()
    by_dataset: Dict[str, Counter[str]] = defaultdict(Counter)
    by_agent: Dict[str, Counter[str]] = defaultdict(Counter)
    decisions = Counter()
    invalid_items = 0
    zero_aligned_items = 0

    for record in records:
        if int(record.get("selected_tokens", 0) or 0) <= 0:
            zero_aligned_items += 1
        decision = str(record.get(decision_key, "") or "").strip().upper()
        if decision not in DECISIONS:
            invalid_items += 1
            if not invalid_as_drop:
                continue
            decision = DROP

        gold_bad = int(record.get("gold_bad_tokens", 0) or 0)
        gold_ok = int(record.get("gold_ok_tokens", 0) or 0)
        decisions[decision] += 1
        overall["items"] += 1
        overall["tokens"] += gold_bad + gold_ok
        add_decision_counts(overall, decision, gold_bad, gold_ok)

        dataset = str(record.get("dataset", "unknown") or "unknown")
        agent_id = str(record.get("agent_id", "unknown") or "unknown")
        for bucket in (by_dataset[dataset], by_agent[agent_id]):
            bucket["items"] += 1
            bucket["tokens"] += gold_bad + gold_ok
            bucket[decision] += 1
            add_decision_counts(bucket, decision, gold_bad, gold_ok)

    def pack_bucket(counter: Counter[str]) -> Dict[str, Any]:
        metrics = finalize(
            tp=int(counter["TP"]),
            fp=int(counter["FP"]),
            fn=int(counter["FN"]),
            tn=int(counter["TN"]),
            num_items=int(counter["items"]),
            invalid_items=invalid_items if counter is overall else 0,
        )
        metrics["decision_counts"] = {KEEP: int(counter[KEEP]), DROP: int(counter[DROP])}
        return metrics

    return {
        "overall": pack_bucket(overall),
        "by_dataset": {key: pack_bucket(value) for key, value in sorted(by_dataset.items())},
        "by_agent": {key: pack_bucket(value) for key, value in sorted(by_agent.items())},
        "decision_counts": dict(decisions),
        "invalid_items": invalid_items,
        "zero_aligned_items": zero_aligned_items,
        "invalid_as_drop": invalid_as_drop,
    }


def build_prediction_record(eval_item: Dict[str, Any], raw_response: str, thinking: str, model_path: str) -> Dict[str, Any]:
    parsed = parse_direct_judge_response(raw_response, thinking)
    return {
        key: value
        for key, value in eval_item.items()
        if key not in {"prompt"}
    } | {
        "model_path": model_path,
        "raw_response": raw_response,
        "final_response": parsed.final_response,
        "has_think_tag": parsed.has_think_tag,
        "is_valid": parsed.is_valid,
        "parse_tier": parsed.parse_tier,
        "parse_errors": parsed.parse_errors,
        "predicted_decision": parsed.decision,
    }


def print_metrics(label: str, metrics: Dict[str, Any]) -> None:
    overall = metrics["overall"]
    print(label)
    print(
        "  "
        + " ".join(
            f"{key}={overall[key]}"
            for key in ("num_items", "num_tokens", "G", "P", "TP", "FP", "FN", "TN", "invalid_items")
        )
    )
    print(
        "  "
        + " ".join(
            f"{key}={float(overall[key]):.6f}"
            for key in ("Precision", "Recall", "F1", "Accuracy", "MCC")
        )
    )
    print(f"  decision_counts={overall.get('decision_counts', {})}")


def main() -> None:
    args = parse_args()
    model_path = Path(args.model_path).resolve()
    prompt_path = Path(args.prompt_path).resolve() if args.prompt_path else Path()
    output_dir = Path(args.output_dir).resolve()
    eval_items_path = Path(args.eval_items_jsonl).resolve() if args.eval_items_jsonl else None
    source_paths = [] if eval_items_path else (
        [Path(path).resolve() for path in args.source_jsonl] or [path.resolve() for path in DEFAULT_SOURCE_JSONLS]
    )

    required_paths = [model_path]
    if eval_items_path:
        required_paths.append(eval_items_path)
    else:
        required_paths.extend([prompt_path, *source_paths])
    missing = [path for path in required_paths if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing required paths:\n" + "\n".join(str(path) for path in missing))

    run_name = args.run_name or safe_model_name(str(model_path))
    output_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = output_dir / f"{run_name}.test_unsure_predictions.jsonl"
    report_path = output_dir / f"{run_name}.test_unsure_metrics.json"

    if eval_items_path:
        eval_items = load_precollected_eval_items(eval_items_path, max_items=args.max_items)
    else:
        prompt_template = prompt_path.read_text(encoding="utf-8")
        eval_items = load_eval_items(
            source_paths,
            prompt_template=prompt_template,
            max_items=args.max_items,
            include_reason=bool(args.include_reason),
        )
    existing = load_existing_predictions(predictions_path) if args.resume else {}
    pending_items = [item for item in eval_items if item["eval_item_id"] not in existing]

    print("============================================================")
    print("[judger-test-unsure]")
    print(f"model_path={model_path}")
    if eval_items_path:
        print(f"eval_items_jsonl={eval_items_path}")
    else:
        print(f"prompt_path={prompt_path}")
        print(f"source_jsonl_count={len(source_paths)}")
        for path in source_paths:
            print(f"source_jsonl={path}")
    print(f"eval_items={len(eval_items)} existing_predictions={len(existing)} pending_items={len(pending_items)}")
    print(f"predictions_path={predictions_path}")
    print(f"report_path={report_path}")
    print(
        f"num_workers={args.num_workers} batch_size={args.batch_size} max_length={args.max_length} "
        f"max_model_len={args.max_model_len or 'legacy'} thinking={args.thinking} "
        f"temperature={args.temperature} top_p={args.top_p} include_reason={bool(args.include_reason)}"
    )
    print("============================================================")

    if args.dry_run:
        return

    if pending_items:
        from qe_pipeline.inference import RayVLLMContext

        indexed_prompts = [(idx, item["prompt"]) for idx, item in enumerate(pending_items)]

        def on_batch_done(batch_outputs: Dict[int, str], batch_meta: Dict[str, int]) -> None:
            records = [
                build_prediction_record(
                    pending_items[prompt_idx],
                    raw_response,
                    thinking=args.thinking,
                    model_path=str(model_path),
                )
                for prompt_idx, raw_response in sorted(batch_outputs.items())
            ]
            append_jsonl(predictions_path, records)
            print(
                f"[persist] worker={batch_meta['worker_id']} "
                f"worker_batch={batch_meta['worker_batch_index']} records={len(records)}"
            )

        with RayVLLMContext(args) as backend:
            backend.run_generation_stage_incremental(
                stage_name="judger_test_unsure",
                indexed_user_prompts=indexed_prompts,
                system_prompt=SYSTEM_PROMPT,
                batch_size=args.batch_size,
                thinking=args.thinking,
                on_batch_done=on_batch_done,
            )

    prediction_map = load_existing_predictions(predictions_path)
    merged_records = []
    missing_prediction_count = 0
    for item in eval_items:
        prediction = prediction_map.get(item["eval_item_id"])
        if prediction is None:
            missing_prediction_count += 1
            continue
        merged_records.append(prediction)

    baseline_records = [
        {key: value for key, value in item.items() if key != "prompt"}
        for item in eval_items
    ]
    baseline_metrics = metric_from_items(baseline_records, "baseline_decision", invalid_as_drop=False)
    candidate_metrics_invalid_as_drop = metric_from_items(merged_records, "predicted_decision", invalid_as_drop=True)
    candidate_metrics_parsed_only = metric_from_items(merged_records, "predicted_decision", invalid_as_drop=False)

    agreement = Counter()
    for record in merged_records:
        baseline = str(record.get("baseline_decision", "") or "")
        pred = str(record.get("predicted_decision", "") or "")
        if pred in DECISIONS and baseline in DECISIONS:
            agreement["compared"] += 1
            if pred == baseline:
                agreement["agree"] += 1
            else:
                agreement["disagree"] += 1
        elif pred not in DECISIONS:
            agreement["candidate_invalid"] += 1
    agreement_rate = agreement["agree"] / agreement["compared"] if agreement["compared"] else 0.0

    report = {
        "model_path": str(model_path),
        "prompt_path": str(prompt_path) if not eval_items_path else "",
        "eval_items_jsonl": str(eval_items_path) if eval_items_path else "",
        "source_jsonls": [str(path) for path in source_paths],
        "predictions_path": str(predictions_path),
        "eval_item_count": len(eval_items),
        "prediction_count": len(merged_records),
        "missing_prediction_count": missing_prediction_count,
        "baseline_4b_2507_judger": baseline_metrics,
        "candidate_invalid_as_drop": candidate_metrics_invalid_as_drop,
        "candidate_parsed_only": candidate_metrics_parsed_only,
        "candidate_vs_baseline": {
            **dict(agreement),
            "agreement_rate": agreement_rate,
        },
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print_metrics("baseline_4b_2507_judger", baseline_metrics)
    print_metrics("candidate_invalid_as_drop", candidate_metrics_invalid_as_drop)
    print_metrics("candidate_parsed_only", candidate_metrics_parsed_only)
    print(f"candidate_vs_baseline={dict(agreement)} agreement_rate={agreement_rate:.6f}")
    print(f"report_path={report_path}")


if __name__ == "__main__":
    main()
