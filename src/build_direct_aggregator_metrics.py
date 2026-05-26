#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import json
import math
import os
import re
import unicodedata
from datetime import datetime, timezone
from typing import Any, Dict, List, Sequence, Tuple


UNSURE_AGENT_IDS = ("factual", "term", "loanword")
AGENT_IDS = ("omission", "grammatical", "factual", "term", "loanword")


def collapse_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip())


def unique_keep_order(values: Sequence[str]) -> List[str]:
    seen = set()
    out: List[str] = []
    for value in values:
        key = value.strip()
        if not key or key in seen:
            continue
        seen.add(key)
        out.append(key)
    return out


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
    text_n = _nfc(text_raw)
    sub_n = _nfc(sub_raw)
    if not sub_n:
        return -1
    return text_n.find(sub_n, start)


def _sort_and_dedup_spans(mt: str, spans: Sequence[str]) -> List[str]:
    mt_n = _nfc(mt)

    def get_pos(span: str) -> int:
        span_n = _nfc(span)
        marker = "[OMS]"
        if marker in span_n:
            left, right = [p.strip() for p in span_n.split(marker, 1)]
            if left and right:
                left_pos = mt_n.find(left)
                if left_pos >= 0:
                    right_pos = mt_n.find(right, left_pos + len(left))
                    if right_pos >= 0:
                        return right_pos
            if left and not right:
                return len(mt_n) + 1
            return len(mt_n) + 2
        pos = mt_n.find(span_n)
        if pos >= 0:
            return pos
        return len(mt_n) + 3

    normalized = [collapse_whitespace(s) for s in spans if collapse_whitespace(s)]
    ordered = sorted(normalized, key=lambda s: (get_pos(s), len(_nfc(s)), s))
    return unique_keep_order(ordered)


def _build_token_char_spans(mt: str, tokens: List[str]) -> List[Tuple[int, int]]:
    spans: List[Tuple[int, int]] = []
    cursor = 0
    for tok in tokens:
        token = tok or ""
        if not token:
            spans.append((-1, -1))
            continue
        pos = _find_with_nfc(mt, token, cursor)
        if pos == -1:
            pos = _find_with_nfc(mt, token, 0)
        if pos == -1:
            spans.append((-1, -1))
            continue
        start = pos
        end = pos + len(_nfc(token))
        if start < 0 or end <= start:
            spans.append((-1, -1))
            continue
        spans.append((start, end))
        cursor = end
    return spans


def _build_pred_token_labels(mt: str, tokens: List[str], spans: List[str]) -> List[bool]:
    n_tok = len(tokens)
    pred = [False] * n_tok
    if not spans:
        return pred

    token_spans = _build_token_char_spans(mt, tokens)
    mt_n = _nfc(mt)
    eos_idx = next(
        (idx for idx in range(n_tok - 1, -1, -1) if _nfc(tokens[idx]).strip().upper() == "<EOS>"),
        -1,
    )

    def mark_token(idx: int) -> None:
        if 0 <= idx < n_tok:
            pred[idx] = True

    for raw_span in spans:
        span = _nfc(collapse_whitespace(raw_span))
        if not span:
            continue

        if span.upper() == "<EOS>":
            if eos_idx != -1:
                mark_token(eos_idx)
            continue

        if "[OMS]" in span:
            left, right = [p.strip() for p in span.split("[OMS]", 1)]
            if left and right:
                pos_left = mt_n.find(left)
                if pos_left == -1:
                    continue
                pos_right = mt_n.find(right, pos_left + len(left))
                if pos_right == -1:
                    continue
                for idx, (ts, te) in enumerate(token_spans):
                    if ts <= pos_right < te:
                        mark_token(idx)
                        break
                continue

            if left and not right:
                fallback = -1
                for idx in range(n_tok - 1, -1, -1):
                    ts, te = token_spans[idx]
                    if ts < 0 or te <= ts:
                        continue
                    tok = tokens[idx]
                    if any(ch.isalnum() for ch in tok):
                        mark_token(idx)
                        fallback = -1
                        break
                    if fallback == -1:
                        fallback = idx
                if fallback != -1:
                    mark_token(fallback)
                continue
            continue

        pos = mt_n.find(span)
        if pos == -1:
            continue
        start = pos
        end = pos + len(span)
        for idx, (ts, te) in enumerate(token_spans):
            if ts < 0 or te < 0:
                continue
            if max(start, ts) < min(end, te):
                mark_token(idx)

    return pred


def _finalize_word_metrics(
    G: int,
    P: int,
    TP: int,
    FN: int,
    FP: int,
    num_tokens: int,
    num_samples: int,
) -> Dict[str, Any]:
    recall = TP / G if G > 0 else 0.0
    precision = TP / P if P > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    tn = max(num_tokens - TP - FN - FP, 0)
    denom = (TP + FP) * (TP + FN) * (tn + FP) * (tn + FN)
    if denom > 0:
        mcc = (TP * tn - FP * FN) / math.sqrt(denom)
        mcc = min(1.0, max(-1.0, mcc))
    else:
        mcc = 0.0

    return {
        "G": G,
        "P": P,
        "TP": TP,
        "FN": FN,
        "FP": FP,
        "TN": tn,
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
        "MCC": mcc,
        "num_tokens": num_tokens,
        "num_samples": num_samples,
    }


def compute_word_metrics_per_sample(sample: Dict[str, Any], is_valid: bool, spans: List[str]) -> Dict[str, Any]:
    mt_raw = sample.get("mt", "") or ""
    mt = _nfc(str(mt_raw))

    raw_mt_tok = sample.get("mt_tok") or []
    raw_tags = sample.get("tags") or []

    if isinstance(raw_mt_tok, str):
        mt_tok = raw_mt_tok.split()
    else:
        mt_tok = list(raw_mt_tok)

    if isinstance(raw_tags, str):
        tags = raw_tags.split()
    else:
        tags = list(raw_tags)

    if not isinstance(mt_tok, list) or not isinstance(tags, list):
        return {}

    n_tok = min(len(mt_tok), len(tags))
    if n_tok == 0:
        return {}

    tokens = [_nfc(str(t)) for t in mt_tok[:n_tok]]
    gold_bad = [str(t).strip().upper() == "BAD" for t in tags[:n_tok]]
    pred_bad_all = _build_pred_token_labels(mt, tokens, spans) if is_valid else [False] * n_tok

    G = P = TP = FN = FP = 0
    for g, p in zip(gold_bad, pred_bad_all):
        if g:
            G += 1
        if p:
            P += 1
        if g and p:
            TP += 1
        elif g and (not p):
            FN += 1
        elif (not g) and p:
            FP += 1

    calc_invalid = _finalize_word_metrics(
        G=G,
        P=P,
        TP=TP,
        FN=FN,
        FP=FP,
        num_tokens=n_tok,
        num_samples=1,
    )

    if not is_valid:
        not_calc_invalid = None
    else:
        not_calc_invalid = dict(calc_invalid)

    return {
        "calculate_invalid": calc_invalid,
        "not_calculate_invalid": not_calc_invalid,
    }


def compute_word_metrics_dataset(metric_items: List[Dict[str, Any]]) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    G_all = P_all = TP_all = FN_all = FP_all = 0
    tok_all = 0
    sample_all = 0

    G_valid = P_valid = TP_valid = FN_valid = FP_valid = 0
    tok_valid = 0
    sample_valid = 0

    per_sample_metrics: List[Dict[str, Any]] = []

    for item in metric_items:
        sample = item["sample"]
        is_valid = bool(item["is_valid"])
        spans = item.get("spans") or []

        sample_metrics = compute_word_metrics_per_sample(sample=sample, is_valid=is_valid, spans=spans)
        per_sample_metrics.append(sample_metrics)

        calc_inv = sample_metrics.get("calculate_invalid")
        if isinstance(calc_inv, dict):
            G_all += int(calc_inv.get("G", 0))
            P_all += int(calc_inv.get("P", 0))
            TP_all += int(calc_inv.get("TP", 0))
            FN_all += int(calc_inv.get("FN", 0))
            FP_all += int(calc_inv.get("FP", 0))
            tok_all += int(calc_inv.get("num_tokens", 0))
            sample_all += 1

        not_calc = sample_metrics.get("not_calculate_invalid")
        if isinstance(not_calc, dict):
            G_valid += int(not_calc.get("G", 0))
            P_valid += int(not_calc.get("P", 0))
            TP_valid += int(not_calc.get("TP", 0))
            FN_valid += int(not_calc.get("FN", 0))
            FP_valid += int(not_calc.get("FP", 0))
            tok_valid += int(not_calc.get("num_tokens", 0))
            sample_valid += 1

    metrics = {
        "not_calculate_invalid": _finalize_word_metrics(
            G=G_valid,
            P=P_valid,
            TP=TP_valid,
            FN=FN_valid,
            FP=FP_valid,
            num_tokens=tok_valid,
            num_samples=sample_valid,
        ),
        "calculate_invalid": _finalize_word_metrics(
            G=G_all,
            P=P_all,
            TP=TP_all,
            FN=FN_all,
            FP=FP_all,
            num_tokens=tok_all,
            num_samples=sample_all,
        ),
    }

    return metrics, per_sample_metrics


def compute_unsure_subset_metrics_per_sample(sample: Dict[str, Any], spans: List[str]) -> Dict[str, Any]:
    mt_raw = sample.get("mt", "") or ""
    mt = _nfc(str(mt_raw))

    raw_mt_tok = sample.get("mt_tok") or []
    raw_tags = sample.get("tags") or []

    if isinstance(raw_mt_tok, str):
        mt_tok = raw_mt_tok.split()
    else:
        mt_tok = list(raw_mt_tok)

    if isinstance(raw_tags, str):
        tags = raw_tags.split()
    else:
        tags = list(raw_tags)

    if not isinstance(mt_tok, list) or not isinstance(tags, list):
        return {}

    n_tok = min(len(mt_tok), len(tags))
    if n_tok == 0:
        return {}

    tokens = [_nfc(str(t)) for t in mt_tok[:n_tok]]
    gold_bad = [str(t).strip().upper() == "BAD" for t in tags[:n_tok]]
    pred_bad = _build_pred_token_labels(mt, tokens, spans)

    selected_indices = [idx for idx, is_bad in enumerate(pred_bad) if is_bad]
    P = len(selected_indices)
    G = sum(1 for idx in selected_indices if gold_bad[idx])
    TP = G
    FN = 0
    FP = P - TP

    return _finalize_word_metrics(
        G=G,
        P=P,
        TP=TP,
        FN=FN,
        FP=FP,
        num_tokens=P,
        num_samples=1,
    )


def compute_unsure_subset_metrics_dataset(metric_items: List[Dict[str, Any]]) -> Dict[str, Any]:
    G = P = TP = FN = FP = 0
    num_tokens = 0
    num_samples = 0

    for item in metric_items:
        sample = item["sample"]
        spans = item.get("spans") or []
        sample_metrics = compute_unsure_subset_metrics_per_sample(sample=sample, spans=spans)
        if not sample_metrics:
            continue
        G += int(sample_metrics.get("G", 0))
        P += int(sample_metrics.get("P", 0))
        TP += int(sample_metrics.get("TP", 0))
        FN += int(sample_metrics.get("FN", 0))
        FP += int(sample_metrics.get("FP", 0))
        num_tokens += int(sample_metrics.get("num_tokens", 0))
        num_samples += 1

    return _finalize_word_metrics(
        G=G,
        P=P,
        TP=TP,
        FN=FN,
        FP=FP,
        num_tokens=num_tokens,
        num_samples=num_samples,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build direct_aggregator metrics from an existing output JSONL.")
    parser.add_argument("--output_jsonl_path", type=str, required=True)
    parser.add_argument("--metric_path", type=str, default=None)
    return parser.parse_args()


def derive_metric_path(output_jsonl_path: str) -> str:
    if output_jsonl_path.endswith(".jsonl"):
        return output_jsonl_path[:-6] + ".direct_aggregator.metrics.json"
    if output_jsonl_path.endswith(".json"):
        return output_jsonl_path[:-5] + ".direct_aggregator.metrics.json"
    return output_jsonl_path + ".direct_aggregator.metrics.json"


def ensure_parent_dir(path: str) -> None:
    folder = os.path.dirname(os.path.abspath(path))
    if folder and not os.path.exists(folder):
        os.makedirs(folder, exist_ok=True)


def load_jsonl_rows(path: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line_idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if not isinstance(obj, dict):
                raise ValueError(f"Line {line_idx + 1} is not a JSON object: {path}")
            rows.append(obj)
    return rows


def get_sample_is_valid(row: Dict[str, Any]) -> bool:
    if "all_agents_valid" in row:
        return bool(row.get("all_agents_valid"))

    agent_outputs = row.get("agent_outputs") or {}
    if not isinstance(agent_outputs, dict):
        return False
    return all(bool((agent_outputs.get(agent_id) or {}).get("is_valid", False)) for agent_id in AGENT_IDS)


def get_has_unsure(row: Dict[str, Any]) -> bool:
    if "unsure_in_last_three" in row:
        return bool(row.get("unsure_in_last_three"))

    agent_outputs = row.get("agent_outputs") or {}
    if not isinstance(agent_outputs, dict):
        return False
    return any(bool((agent_outputs.get(agent_id) or {}).get("has_unsure", False)) for agent_id in UNSURE_AGENT_IDS)


def get_direct_sure_spans(row: Dict[str, Any]) -> List[str]:
    direct = row.get("direct") or {}
    spans = direct.get("final_spans")
    if not isinstance(spans, list):
        spans = []
    return _sort_and_dedup_spans(str(row.get("mt", "") or ""), [str(s) for s in spans])


def get_unsure_spans(row: Dict[str, Any]) -> List[str]:
    spans: List[str] = []
    agent_outputs = row.get("agent_outputs") or {}
    if not isinstance(agent_outputs, dict):
        return spans

    for agent_id in UNSURE_AGENT_IDS:
        info = agent_outputs.get(agent_id) or {}
        unsure_items = info.get("unsure_items") or []
        if not isinstance(unsure_items, list):
            continue
        for item in unsure_items:
            if not isinstance(item, dict):
                continue
            error_mt = collapse_whitespace(str(item.get("error_mt", "") or ""))
            if error_mt:
                spans.append(error_mt)

    return _sort_and_dedup_spans(str(row.get("mt", "") or ""), spans)


def count_unsure_items(row: Dict[str, Any]) -> int:
    total = 0
    agent_outputs = row.get("agent_outputs") or {}
    if not isinstance(agent_outputs, dict):
        return 0
    for agent_id in UNSURE_AGENT_IDS:
        unsure_items = (agent_outputs.get(agent_id) or {}).get("unsure_items") or []
        if isinstance(unsure_items, list):
            total += sum(1 for item in unsure_items if isinstance(item, dict))
    return total


def collect_invalid_agents(row: Dict[str, Any]) -> List[Dict[str, Any]]:
    details: List[Dict[str, Any]] = []
    agent_outputs = row.get("agent_outputs") or {}
    if not isinstance(agent_outputs, dict):
        return details
    for agent_id in AGENT_IDS:
        info = agent_outputs.get(agent_id) or {}
        if bool(info.get("is_valid", False)):
            continue
        parse_errors = info.get("parse_errors") or []
        details.append(
            {
                "agent_id": agent_id,
                "has_unsure": bool(info.get("has_unsure", False)),
                "parse_errors": [str(err) for err in parse_errors if isinstance(err, str) and err],
            }
        )
    return details


def summarize_unsure_agents(rows: Sequence[Dict[str, Any]]) -> Dict[str, Dict[str, int]]:
    summary: Dict[str, Dict[str, int]] = {
        agent_id: {"sample_count": 0, "item_count": 0}
        for agent_id in UNSURE_AGENT_IDS
    }
    for row in rows:
        agent_outputs = row.get("agent_outputs") or {}
        if not isinstance(agent_outputs, dict):
            continue
        for agent_id in UNSURE_AGENT_IDS:
            info = agent_outputs.get(agent_id) or {}
            unsure_items = info.get("unsure_items") or []
            if not isinstance(unsure_items, list):
                continue
            item_count = sum(1 for item in unsure_items if isinstance(item, dict))
            if item_count <= 0:
                continue
            summary[agent_id]["sample_count"] += 1
            summary[agent_id]["item_count"] += item_count
    return summary


def make_metric_items(
    rows: Sequence[Dict[str, Any]],
    row_filter,
    span_getter,
    validity_getter,
) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    for row in rows:
        if not row_filter(row):
            continue
        items.append(
            {
                "sample": row,
                "is_valid": bool(validity_getter(row)),
                "spans": list(span_getter(row)),
            }
        )
    return items


def build_matrix(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    matrix = {
        "sure_valid": [],
        "sure_invalid": [],
        "unsure_valid": [],
        "unsure_invalid": [],
    }
    for row in rows:
        sample_index = int(row.get("sample_index", -1))
        sample_is_valid = get_sample_is_valid(row)
        has_unsure = get_has_unsure(row)
        if has_unsure and sample_is_valid:
            matrix["unsure_valid"].append(sample_index)
        elif has_unsure and (not sample_is_valid):
            matrix["unsure_invalid"].append(sample_index)
        elif (not has_unsure) and sample_is_valid:
            matrix["sure_valid"].append(sample_index)
        else:
            matrix["sure_invalid"].append(sample_index)

    return {
        key: {
            "count": len(indices),
            "sample_indices": indices,
        }
        for key, indices in matrix.items()
    }


def build_metrics(rows: Sequence[Dict[str, Any]], output_jsonl_path: str) -> Dict[str, Any]:
    matrix = build_matrix(rows)

    sure_valid_items = make_metric_items(
        rows=rows,
        row_filter=lambda row: (not get_has_unsure(row)) and get_sample_is_valid(row),
        span_getter=get_direct_sure_spans,
        validity_getter=lambda row: True,
    )
    sure_all_items = make_metric_items(
        rows=rows,
        row_filter=lambda row: not get_has_unsure(row),
        span_getter=lambda row: get_direct_sure_spans(row) if get_sample_is_valid(row) else [],
        validity_getter=get_sample_is_valid,
    )
    unsure_valid_items = make_metric_items(
        rows=rows,
        row_filter=lambda row: get_has_unsure(row) and get_sample_is_valid(row),
        span_getter=get_unsure_spans,
        validity_getter=lambda row: True,
    )

    sure_valid_word_level, _ = compute_word_metrics_dataset(sure_valid_items)
    sure_all_word_level, _ = compute_word_metrics_dataset(sure_all_items)
    unsure_valid_word_level = compute_unsure_subset_metrics_dataset(unsure_valid_items)

    valid_rows = [row for row in rows if get_sample_is_valid(row)]
    invalid_rows = [row for row in rows if not get_sample_is_valid(row)]
    unsure_rows = [row for row in rows if get_has_unsure(row)]
    sure_rows = [row for row in rows if not get_has_unsure(row)]

    unsure_valid_rows = [row for row in rows if get_has_unsure(row) and get_sample_is_valid(row)]
    sure_invalid_rows = [row for row in rows if (not get_has_unsure(row)) and (not get_sample_is_valid(row))]
    unsure_invalid_rows = [row for row in rows if get_has_unsure(row) and (not get_sample_is_valid(row))]

    unsure_span_count = sum(len(get_unsure_spans(row)) for row in unsure_valid_rows)
    unsure_item_count = sum(count_unsure_items(row) for row in unsure_valid_rows)
    invalid_sample_details = [
        {
            "sample_index": int(row.get("sample_index", -1)),
            "has_unsure": get_has_unsure(row),
            "invalid_agents": collect_invalid_agents(row),
        }
        for row in invalid_rows
    ]

    return {
        "metric_name": "direct_aggregator",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source_output_jsonl": os.path.abspath(output_jsonl_path),
        "num_samples": len(rows),
        "definitions": {
            "sample_is_valid": "A sample is valid iff all five primary agents are parse-valid. This matches all_agents_valid and excludes unsure from validity.",
            "has_unsure": "A sample has_unsure iff any of factual/term/loanword contains at least one <unsure> item. This matches unsure_in_last_three.",
            "sure": "Samples with has_unsure == false.",
            "invalid_as_all_ok": "When an invalid sample is included in a metric bucket, its predicted BAD set is forced to empty, equivalent to treating the model as predicting all tokens OK.",
            "unsure_valid_only_unsure_spans": "Metrics are restricted to the token subset aligned from unsure error_mt spans in valid unsure samples. P is the number of selected unsure tokens. G is the number of selected unsure tokens whose gold tag is BAD.",
        },
        "sample_dimensions": {
            "valid_count": len(valid_rows),
            "invalid_count": len(invalid_rows),
            "has_unsure_count": len(unsure_rows),
            "no_unsure_count": len(sure_rows),
            "matrix": matrix,
        },
        "parse_invalid_samples": {
            "count": len(invalid_rows),
            "sample_indices": [int(row.get("sample_index", -1)) for row in invalid_rows],
            "no_unsure_invalid_count": len(sure_invalid_rows),
            "no_unsure_invalid_sample_indices": [int(row.get("sample_index", -1)) for row in sure_invalid_rows],
            "has_unsure_invalid_count": len(unsure_invalid_rows),
            "has_unsure_invalid_sample_indices": [int(row.get("sample_index", -1)) for row in unsure_invalid_rows],
            "details": invalid_sample_details,
        },
        "direct_aggregator": {
            "sure_valid": {
                "sample_count": len(sure_valid_items),
                "word_level": sure_valid_word_level["not_calculate_invalid"],
            },
            "sure_all_samples_invalid_as_all_ok": {
                "sample_count": len(sure_all_items),
                "valid_count": matrix["sure_valid"]["count"],
                "invalid_count": matrix["sure_invalid"]["count"],
                "word_level": sure_all_word_level["calculate_invalid"],
            },
            "unsure_valid_only_unsure_spans": {
                "sample_count": len(unsure_valid_items),
                "unsure_item_count": unsure_item_count,
                "unsure_span_count": unsure_span_count,
                "unsure_by_agent": summarize_unsure_agents(unsure_valid_rows),
                "word_level": unsure_valid_word_level,
            },
        },
    }


def main() -> None:
    args = parse_args()
    metric_path = args.metric_path or derive_metric_path(args.output_jsonl_path)
    rows = load_jsonl_rows(args.output_jsonl_path)
    metrics_obj = build_metrics(rows, args.output_jsonl_path)

    ensure_parent_dir(metric_path)
    with open(metric_path, "w", encoding="utf-8") as f:
        json.dump(metrics_obj, f, ensure_ascii=False, indent=2)

    print(metric_path)


if __name__ == "__main__":
    main()
