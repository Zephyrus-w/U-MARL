#!/usr/bin/env python3
from __future__ import annotations

import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple


V2_SRC = Path(__file__).resolve().parents[2] / "src"
sys.path.insert(0, str(V2_SRC))

from build_direct_aggregator_metrics import _build_pred_token_labels  # noqa: E402


PHASE_ROOT = Path(__file__).resolve().parent
DEFAULT_RESULT_JSONL = (
    PHASE_ROOT
    / "data/sample_result/Qwen3-4B-Thinking-2507/4333/output_en-mr-2022-train-span-4333.jsonl"
)
DEFAULT_DIRECT_PROMPT = Path(__file__).resolve().parents[2] / "prompts/direct_judge.txt"
DEFAULT_OUTPUT_DIR = PHASE_ROOT / "data/train"
DEFAULT_SEED = 20260429
DIRECT_REPEAT_COUNT = 20
GOLD_BASE_SAMPLE_COUNT = 2000

GOLD_TOKEN_REASONS = [
    "The MT span may not fully preserve the meaning of the corresponding source expression in this context.",
    "The candidate span is semantically important, and its adequacy should be verified against the full source sentence.",
    "The MT wording may be acceptable in isolation, but its correspondence to the source meaning is uncertain.",
    "This span may introduce, omit, or shift part of the information expressed in the source sentence.",
    "The alignment between the source expression and the MT span is unclear, so this candidate requires further verification.",
    "The MT span appears to express a related meaning, but it may not match the intended source-side meaning in this context.",
    "This candidate may reflect a subtle adequacy issue rather than an obvious lexical error.",
    "The translation of this span may depend on surrounding context, making the correctness of the candidate uncertain.",
]


def normalize_text(value: Any) -> str:
    return " ".join(str(value or "").split())


def row_tokens_and_tags(row: Dict[str, Any]) -> Tuple[List[str], List[str]]:
    tokens = row.get("mt_tok_list")
    if tokens is None:
        raw = row.get("mt_tok") or ""
        tokens = str(raw).split()
    tags = row.get("tags_list")
    if tags is None:
        tags = str(row.get("tags", "") or "").split()
    tokens = [str(token) for token in (tokens or [])]
    tags = [str(tag).strip().upper() for tag in (tags or [])]
    n = min(len(tokens), len(tags))
    return tokens[:n], tags[:n]


def render_unsure_xml(error_mt: str, error_src: str = "", reason: str = "") -> str:
    parts = ["<unsure>"]
    if error_src:
        parts.append(f"<error_src>{error_src}</error_src>")
    parts.append(f"<error_mt>{error_mt}</error_mt>")
    if reason:
        parts.append(f"<reason>{reason}</reason>")
    parts.append("</unsure>")
    return "".join(parts)


def render_input(prompt_template: str, row: Dict[str, Any], unsure_xml: str) -> str:
    return (
        prompt_template.replace("{src_sentence}", str(row.get("src", "") or ""))
        .replace("{mt_sentence}", str(row.get("mt", "") or ""))
        .replace("{unsure_item}", unsure_xml)
    )


def render_output(decision: str) -> str:
    return f"<decision>{decision}</decision>"


def decision_counts(examples: Sequence[Dict[str, str]]) -> Counter:
    return Counter(example["output"] for example in examples)


def contiguous_label_runs(indices: Sequence[int], tags: Sequence[str]) -> List[Tuple[bool, List[int]]]:
    runs: List[Tuple[bool, List[int]]] = []
    for idx in sorted(indices):
        is_bad = idx < len(tags) and str(tags[idx]).upper() == "BAD"
        if not runs or runs[-1][0] != is_bad or runs[-1][1][-1] + 1 != idx:
            runs.append((is_bad, [idx]))
        else:
            runs[-1][1].append(idx)
    return runs


def token_run_text(tokens: Sequence[str], indices: Sequence[int]) -> str:
    return normalize_text(" ".join(tokens[idx] for idx in indices if 0 <= idx < len(tokens)))


def iter_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def get_direct_decision(item: Dict[str, Any]) -> str:
    for holder_name in ("resolution", "target_14b"):
        holder = item.get(holder_name) or {}
        decision = str(holder.get("decision", "") or "").strip().upper()
        if decision in {"RESOLVED_KEEP", "RESOLVED_DROP"}:
            return decision
    return ""


def make_direct_judge_examples(prompt_template: str, rows: Sequence[Dict[str, Any]]) -> Tuple[List[Dict[str, str]], Dict[str, Any]]:
    examples: List[Dict[str, str]] = []
    stats: Dict[str, Any] = {
        "resolved_direct_items": 0,
        "produced_examples": 0,
        "split_source_items": 0,
        "skipped_zero_aligned": 0,
        "decision_from_gold": Counter(),
        "agent_counts": Counter(),
    }

    for row in rows:
        mt = str(row.get("mt", "") or "")
        tokens, tags = row_tokens_and_tags(row)
        if not tokens:
            continue
        for item in ((row.get("direct_judger") or {}).get("items") or []):
            if not isinstance(item, dict):
                continue
            if not get_direct_decision(item):
                continue
            stats["resolved_direct_items"] += 1
            span = normalize_text(item.get("error_mt"))
            aligned = _build_pred_token_labels(mt, tokens, [span])
            indices = [idx for idx, keep in enumerate(aligned[: len(tags)]) if keep]
            if not indices:
                stats["skipped_zero_aligned"] += 1
                continue

            runs = contiguous_label_runs(indices, tags)
            if len(runs) > 1:
                stats["split_source_items"] += 1

            for is_bad, run_indices in runs:
                run_span = token_run_text(tokens, run_indices)
                if not run_span or run_span.upper() == "<EOS>":
                    continue
                decision = "RESOLVED_KEEP" if is_bad else "RESOLVED_DROP"
                unsure_xml = render_unsure_xml(
                    error_src=normalize_text(item.get("error_src")),
                    error_mt=run_span,
                    reason=normalize_text(item.get("reason")),
                )
                examples.append(
                    {
                        "input": render_input(prompt_template, row, unsure_xml),
                        "output": render_output(decision),
                    }
                )
                stats["decision_from_gold"][decision] += 1
                stats["agent_counts"][normalize_text(item.get("agent_id")) or "unknown"] += 1

    stats["produced_examples"] = len(examples)
    stats["decision_from_gold"] = dict(stats["decision_from_gold"])
    stats["agent_counts"] = dict(stats["agent_counts"])
    return examples, stats


def collect_gold_token_candidates(rows: Sequence[Dict[str, Any]]) -> Tuple[List[Tuple[Dict[str, Any], int]], List[Tuple[Dict[str, Any], int]]]:
    bad: List[Tuple[Dict[str, Any], int]] = []
    ok: List[Tuple[Dict[str, Any], int]] = []
    for row in rows:
        if not bool((row.get("primary") or {}).get("all_agents_valid")):
            continue
        tokens, tags = row_tokens_and_tags(row)
        for idx, (token, tag) in enumerate(zip(tokens, tags)):
            if str(token).strip().upper() == "<EOS>":
                continue
            if tag == "BAD":
                bad.append((row, idx))
            elif tag == "OK":
                ok.append((row, idx))
    return bad, ok


def make_gold_token_example(
    prompt_template: str,
    row: Dict[str, Any],
    token_idx: int,
    decision: str,
    reason: str,
) -> Dict[str, str]:
    tokens, _ = row_tokens_and_tags(row)
    token = normalize_text(tokens[token_idx])
    unsure_xml = render_unsure_xml(error_mt=token, reason=reason)
    return {
        "input": render_input(prompt_template, row, unsure_xml),
        "output": render_output(decision),
    }


def main() -> None:
    result_jsonl = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_RESULT_JSONL
    direct_prompt = Path(sys.argv[2]) if len(sys.argv) > 2 else DEFAULT_DIRECT_PROMPT
    output_dir = Path(sys.argv[3]) if len(sys.argv) > 3 else DEFAULT_OUTPUT_DIR

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "direct_judger_sft_train.jsonl"
    report_path = output_dir / "direct_judger_sft_train.report.json"

    prompt_template = direct_prompt.read_text(encoding="utf-8")
    rows = list(iter_jsonl(result_jsonl))

    direct_examples, direct_stats = make_direct_judge_examples(prompt_template, rows)
    bad_candidates, ok_candidates = collect_gold_token_candidates(rows)

    rng = random.Random(DEFAULT_SEED)
    repeated_direct_examples = direct_examples * DIRECT_REPEAT_COUNT
    direct_output_counts = decision_counts(repeated_direct_examples)
    direct_keep = direct_output_counts[render_output("RESOLVED_KEEP")]
    direct_drop = direct_output_counts[render_output("RESOLVED_DROP")]

    gold_bad_sample_count = GOLD_BASE_SAMPLE_COUNT
    gold_ok_sample_count = GOLD_BASE_SAMPLE_COUNT
    keep_after_base = direct_keep + gold_bad_sample_count
    drop_after_base = direct_drop + gold_ok_sample_count
    if keep_after_base < drop_after_base:
        gold_bad_sample_count += drop_after_base - keep_after_base
    elif drop_after_base < keep_after_base:
        gold_ok_sample_count += keep_after_base - drop_after_base

    if len(bad_candidates) < gold_bad_sample_count:
        raise ValueError(f"Need {gold_bad_sample_count} BAD token candidates, got {len(bad_candidates)}.")
    if len(ok_candidates) < gold_ok_sample_count:
        raise ValueError(f"Need {gold_ok_sample_count} OK token candidates, got {len(ok_candidates)}.")

    sampled_bad = rng.sample(bad_candidates, k=gold_bad_sample_count)
    sampled_ok = rng.sample(ok_candidates, k=gold_ok_sample_count)

    bad_examples = [
        make_gold_token_example(
            prompt_template,
            row,
            idx,
            "RESOLVED_KEEP",
            reason=rng.choice(GOLD_TOKEN_REASONS),
        )
        for row, idx in sampled_bad
    ]
    ok_examples = [
        make_gold_token_example(
            prompt_template,
            row,
            idx,
            "RESOLVED_DROP",
            reason=rng.choice(GOLD_TOKEN_REASONS),
        )
        for row, idx in sampled_ok
    ]

    all_examples = repeated_direct_examples + bad_examples + ok_examples
    rng.shuffle(all_examples)

    with output_path.open("w", encoding="utf-8") as handle:
        for example in all_examples:
            handle.write(json.dumps(example, ensure_ascii=False) + "\n")

    report = {
        "result_jsonl": str(result_jsonl),
        "direct_prompt": str(direct_prompt),
        "output_path": str(output_path),
        "seed": DEFAULT_SEED,
        "format": {
            "jsonl_fields": ["input", "output"],
            "output_template": "<decision>RESOLVED_KEEP|RESOLVED_DROP</decision>",
            "gold_token_unsure_xml": "<unsure><error_mt>...</error_mt><reason>...</reason></unsure>",
        },
        "counts": {
            "rows": len(rows),
            "primary_valid_rows": sum(1 for row in rows if bool((row.get("primary") or {}).get("all_agents_valid"))),
            "direct_examples": len(direct_examples),
            "direct_repeat_count": DIRECT_REPEAT_COUNT,
            "repeated_direct_examples": len(repeated_direct_examples),
            "direct_output_counts_after_repeat": dict(direct_output_counts),
            "gold_base_sample_count_per_label": GOLD_BASE_SAMPLE_COUNT,
            "gold_bad_token_examples": len(bad_examples),
            "gold_ok_token_examples": len(ok_examples),
            "total_examples": len(all_examples),
            "output_counts": dict(Counter(example["output"] for example in all_examples)),
        },
        "direct_item_stats": direct_stats,
        "gold_token_candidates": {
            "bad_tokens_from_primary_valid_rows": len(bad_candidates),
            "ok_tokens_from_primary_valid_rows_excluding_eos": len(ok_candidates),
            "sampled_bad_tokens": len(sampled_bad),
            "sampled_ok_tokens": len(sampled_ok),
        },
        "gold_token_reason_pool": GOLD_TOKEN_REASONS,
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"output_path={output_path}")
    print(f"report_path={report_path}")
    print(json.dumps(report["counts"], ensure_ascii=False, indent=2))
    print(json.dumps(report["direct_item_stats"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
