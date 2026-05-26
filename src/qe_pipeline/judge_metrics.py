from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Any, Dict, List, Sequence, Tuple

from build_direct_aggregator_metrics import _build_pred_token_labels


KEEP = "RESOLVED_KEEP"
DROP = "RESOLVED_DROP"
DECISIONS = {KEEP, DROP}


def _tokens_and_tags(row: Dict[str, Any]) -> Tuple[List[str], List[str]]:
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
    """Return selected-token count and selected gold-BAD count for one unsure item."""
    metrics = ((item.get("metrics") or {}).get("original_unsure_span_word_level") or {})
    try:
        selected = int(metrics.get("num_tokens", metrics.get("P", 0)) or 0)
        gold_bad = int(metrics.get("G", 0) or 0)
        if selected > 0 or metrics:
            return selected, gold_bad
    except Exception:
        pass

    tokens, tags = _tokens_and_tags(row)
    if not tokens:
        return 0, 0
    labels = _build_pred_token_labels(
        str(row.get("mt", "") or ""),
        tokens,
        [str(item.get("error_mt", "") or "")],
    )
    indices = [idx for idx, selected in enumerate(labels[: len(tags)]) if selected]
    gold_bad = sum(1 for idx in indices if tags[idx] == "BAD")
    return len(indices), gold_bad


def _finalize(counter: Counter[str], *, invalid_items: int = 0, num_samples: int = 0) -> Dict[str, Any]:
    tp = int(counter["TP"])
    fp = int(counter["FP"])
    fn = int(counter["FN"])
    tn = int(counter["TN"])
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
        "num_items": int(counter["items"]),
        "num_samples": num_samples,
        "invalid_items": invalid_items,
        "zero_aligned_items": int(counter["zero_aligned_items"]),
        "decision_counts": {KEEP: int(counter[KEEP]), DROP: int(counter[DROP])},
    }


def _add_decision(counter: Counter[str], decision: str, gold_bad: int, gold_ok: int) -> None:
    counter["items"] += 1
    counter["tokens"] += gold_bad + gold_ok
    counter[decision] += 1
    if gold_bad + gold_ok == 0:
        counter["zero_aligned_items"] += 1
    if decision == KEEP:
        counter["TP"] += gold_bad
        counter["FP"] += gold_ok
    elif decision == DROP:
        counter["FN"] += gold_bad
        counter["TN"] += gold_ok


def get_direct_item_decision(item: Dict[str, Any]) -> str:
    for holder_name in ("resolution", "target_14b"):
        holder = item.get(holder_name) or {}
        decision = str(holder.get("decision", "") or "").strip().upper()
        if decision in DECISIONS:
            return decision
    return ""


def compute_direct_judger_unsure_token_metrics(
    rows: Sequence[Dict[str, Any]],
    *,
    invalid_as_drop: bool = False,
) -> Dict[str, Any]:
    overall: Counter[str] = Counter()
    by_agent: Dict[str, Counter[str]] = defaultdict(Counter)
    decision_sample_ids = set()
    invalid_items = 0
    attempted_invalid_items = 0

    for row in rows:
        if not bool((row.get("primary") or {}).get("all_agents_valid", False)):
            continue
        row_had_decision = False
        for item in ((row.get("direct_judger") or {}).get("items") or []):
            if not isinstance(item, dict):
                continue
            decision = get_direct_item_decision(item)
            target = item.get("target_14b") or {}
            if decision not in DECISIONS:
                invalid_items += 1
                if target.get("attempt_count", 0):
                    attempted_invalid_items += 1
                if not invalid_as_drop:
                    continue
                decision = DROP

            selected_tokens, gold_bad_tokens = item_token_counts(row, item)
            gold_ok_tokens = max(selected_tokens - gold_bad_tokens, 0)
            _add_decision(overall, decision, gold_bad_tokens, gold_ok_tokens)
            _add_decision(by_agent[str(item.get("agent_id") or "unknown")], decision, gold_bad_tokens, gold_ok_tokens)
            row_had_decision = True
        if row_had_decision:
            decision_sample_ids.add(str(row.get("sample_id", row.get("sample_index", ""))))

    return {
        "overall": _finalize(
            overall,
            invalid_items=invalid_items,
            num_samples=len(decision_sample_ids),
        ),
        "by_agent": {
            agent_id: _finalize(counter, invalid_items=0, num_samples=0)
            for agent_id, counter in sorted(by_agent.items())
        },
        "invalid_as_drop": bool(invalid_as_drop),
        "attempted_invalid_items": attempted_invalid_items,
    }
