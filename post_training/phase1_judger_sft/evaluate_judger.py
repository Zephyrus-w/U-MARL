#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple


DEFAULT_OUTPUT_JSONL = (
    "${REPO_ROOT}/post_training/phase1_judger_sft/"
    "data/sample_result/Qwen3-4B-Thinking-2507/4333/"
    "output_en-mr-2022-train-span-4333.jsonl"
)

KEEP = "RESOLVED_KEEP"
DROP = "RESOLVED_DROP"
DECISIONS = {KEEP, DROP}


def nfc(text: Any) -> str:
    return unicodedata.normalize("NFC", str(text or ""))


def collapse_whitespace(text: str) -> str:
    return " ".join(nfc(text).split())


def load_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def build_token_char_spans(mt: str, tokens: Sequence[str]) -> List[Tuple[int, int]]:
    spans: List[Tuple[int, int]] = []
    cursor = 0
    mt_n = nfc(mt)
    for token in tokens:
        tok = nfc(token)
        if not tok:
            spans.append((-1, -1))
            continue
        pos = mt_n.find(tok, cursor)
        if pos < 0:
            pos = mt_n.find(tok)
        if pos < 0:
            spans.append((-1, -1))
            continue
        end = pos + len(tok)
        spans.append((pos, end))
        cursor = end
    return spans


def span_token_indices(row: Dict[str, Any], span_text: str) -> List[int]:
    span = collapse_whitespace(span_text)
    if not span:
        return []

    raw_tokens = row.get("mt_tok_list") or row.get("mt_tok") or []
    if isinstance(raw_tokens, str):
        tokens = raw_tokens.split()
    else:
        tokens = [nfc(t) for t in raw_tokens]

    mt = nfc(row.get("mt") or row.get("tgt_mr") or "")
    token_spans = build_token_char_spans(mt, tokens)
    span_n = nfc(span)

    if span_n.upper() == "<EOS>":
        return [idx for idx, tok in enumerate(tokens) if nfc(tok).strip().upper() == "<EOS>"]

    if "[OMS]" in span_n:
        # Omission markers are between tokens. Assign the marker to the nearest right context token
        # when possible, otherwise the nearest left context token.
        left, right = [part.strip() for part in span_n.split("[OMS]", 1)]
        if right:
            for idx, tok in enumerate(tokens):
                if collapse_whitespace(tok) == collapse_whitespace(right):
                    return [idx]
        if left:
            for idx in range(len(tokens) - 1, -1, -1):
                if collapse_whitespace(tokens[idx]) == collapse_whitespace(left):
                    return [idx]
        return []

    pos = nfc(mt).find(span_n)
    if pos >= 0:
        end = pos + len(span_n)
        return [
            idx
            for idx, (start, stop) in enumerate(token_spans)
            if start >= 0 and stop > pos and start < end
        ]

    # Fallback for tokenized spans whose whitespace may not match the raw MT string exactly.
    span_tokens = span_n.split()
    if not span_tokens:
        return []
    for start in range(0, max(len(tokens) - len(span_tokens) + 1, 0)):
        window = [nfc(tok) for tok in tokens[start : start + len(span_tokens)]]
        if window == span_tokens:
            return list(range(start, start + len(span_tokens)))
    return []


def item_gold_counts(row: Dict[str, Any], item: Dict[str, Any]) -> Tuple[int, int]:
    """Return (selected_token_count, selected_gold_bad_count) for one unsure item."""
    existing = ((item.get("metrics") or {}).get("original_unsure_span_word_level") or {})
    try:
        selected = int(existing.get("num_tokens", existing.get("P", 0)) or 0)
        gold_bad = int(existing.get("G", 0) or 0)
        if selected > 0 or existing:
            return selected, gold_bad
    except Exception:
        pass

    raw_tags = row.get("tags_list") or row.get("tags") or []
    if isinstance(raw_tags, str):
        tags = raw_tags.split()
    else:
        tags = [str(t) for t in raw_tags]

    indices = span_token_indices(row, str(item.get("error_mt", "") or ""))
    valid_indices = [idx for idx in indices if 0 <= idx < len(tags)]
    gold_bad = sum(1 for idx in valid_indices if tags[idx].strip().upper() == "BAD")
    return len(valid_indices), gold_bad


def finalize(tp: int, fp: int, fn: int, tn: int, num_samples: int) -> Dict[str, Any]:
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
        "num_samples": num_samples,
    }


def format_float(value: float) -> str:
    return f"{value:.6f}"


def print_metrics(title: str, metrics: Dict[str, Any]) -> None:
    print(title)
    for key in ("G", "P", "TP", "FP", "FN", "TN", "num_tokens", "num_samples"):
        print(f"  {key}: {metrics[key]}")
    for key in ("Precision", "Recall", "F1", "Accuracy", "MCC"):
        print(f"  {key}: {format_float(float(metrics[key]))}")


def evaluate(output_jsonl: Path) -> None:
    sample_count = 0
    valid_sample_count = 0
    invalid_sample_count = 0
    decision_sample_indices = set()
    decision_counts: Counter[str] = Counter()
    decision_token_counts: Counter[str] = Counter()
    parse_invalid_decisions = 0
    zero_aligned_items = 0

    tp = fp = fn = tn = 0
    by_agent: Dict[str, Counter[str]] = defaultdict(Counter)

    for row in load_jsonl(output_jsonl):
        sample_count += 1
        primary_valid = bool((row.get("primary") or {}).get("all_agents_valid", False))
        if primary_valid:
            valid_sample_count += 1
        else:
            invalid_sample_count += 1
            continue

        row_had_decision = False
        for item in ((row.get("direct_judger") or {}).get("items") or []):
            target = item.get("target_14b") or {}
            resolution = item.get("resolution") or {}
            decision = str(resolution.get("decision") or target.get("decision") or "")
            if decision not in DECISIONS:
                if target.get("attempt_count", 0):
                    parse_invalid_decisions += 1
                continue

            selected_tokens, gold_bad_tokens = item_gold_counts(row, item)
            gold_ok_tokens = max(selected_tokens - gold_bad_tokens, 0)
            if selected_tokens == 0:
                zero_aligned_items += 1

            decision_counts[decision] += 1
            decision_token_counts[decision] += selected_tokens
            row_had_decision = True

            agent_id = str(item.get("agent_id") or "unknown")
            by_agent[agent_id]["items"] += 1
            by_agent[agent_id][decision] += 1
            by_agent[agent_id]["tokens"] += selected_tokens
            by_agent[agent_id]["gold_bad_tokens"] += gold_bad_tokens

            if decision == KEEP:
                tp += gold_bad_tokens
                fp += gold_ok_tokens
                by_agent[agent_id]["TP"] += gold_bad_tokens
                by_agent[agent_id]["FP"] += gold_ok_tokens
            else:
                fn += gold_bad_tokens
                tn += gold_ok_tokens
                by_agent[agent_id]["FN"] += gold_bad_tokens
                by_agent[agent_id]["TN"] += gold_ok_tokens

        if row_had_decision:
            decision_sample_indices.add(row.get("sample_index", sample_count - 1))

    overall = finalize(tp=tp, fp=fp, fn=fn, tn=tn, num_samples=len(decision_sample_indices))

    print(f"output_jsonl: {output_jsonl}")
    print("sample summary")
    print(f"  total_samples: {sample_count}")
    print(f"  primary_valid_samples: {valid_sample_count}")
    print(f"  primary_invalid_samples: {invalid_sample_count}")
    print(f"  valid_samples_with_judger_decision: {len(decision_sample_indices)}")
    print("decision summary")
    print(f"  decisions_total: {sum(decision_counts.values())}")
    print(f"  RESOLVED_KEEP_items: {decision_counts[KEEP]}")
    print(f"  RESOLVED_DROP_items: {decision_counts[DROP]}")
    print(f"  RESOLVED_KEEP_tokens: {decision_token_counts[KEEP]}")
    print(f"  RESOLVED_DROP_tokens: {decision_token_counts[DROP]}")
    print(f"  zero_aligned_items: {zero_aligned_items}")
    print(f"  parse_invalid_decisions: {parse_invalid_decisions}")
    print()
    print_metrics("judger token-level metrics on unsure-token decision instances", overall)

    print()
    print("by agent")
    for agent_id in sorted(by_agent):
        counts = by_agent[agent_id]
        metrics = finalize(
            tp=int(counts["TP"]),
            fp=int(counts["FP"]),
            fn=int(counts["FN"]),
            tn=int(counts["TN"]),
            num_samples=0,
        )
        print(
            f"  {agent_id}: items={counts['items']} "
            f"keep={counts[KEEP]} drop={counts[DROP]} tokens={counts['tokens']} "
            f"G={metrics['G']} P={metrics['P']} "
            f"TP={metrics['TP']} FP={metrics['FP']} FN={metrics['FN']} TN={metrics['TN']} "
            f"F1={format_float(metrics['F1'])} MCC={format_float(metrics['MCC'])}"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate direct judger KEEP/DROP decisions on the token subset covered by "
            "resolved unsure items."
        )
    )
    parser.add_argument("--output_jsonl", type=Path, default=Path(DEFAULT_OUTPUT_JSONL))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.output_jsonl.exists():
        raise FileNotFoundError(args.output_jsonl)
    evaluate(args.output_jsonl)


if __name__ == "__main__":
    main()
