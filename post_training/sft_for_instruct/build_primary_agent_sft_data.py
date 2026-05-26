#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Set, Tuple


PHASE_ROOT = Path(__file__).resolve().parent
SYSTEM_ROOT = PHASE_ROOT.parents[1]
PROMPT_ROOT = SYSTEM_ROOT / "prompts" / "for_instruct"
RESULT_ROOT = PHASE_ROOT / "results" / "deepseek-v4-pro"
RAW_ROOT = SYSTEM_ROOT / "post_training" / "raw_data"
OUTPUT_ROOT = PHASE_ROOT / "data"

DEFAULT_SPAN_PATHS = [
    RESULT_ROOT / "en-mr-2022-train-span-4333_part0" / "span_annotations.jsonl",
    RESULT_ROOT / "en-mr-2022-train-span-4666_part1" / "span_annotations.jsonl",
]
DEFAULT_RAW_PATHS = [
    RAW_ROOT / "en-mr-2022-train-span-4333.json",
    RAW_ROOT / "en-mr-2022-train-span-4666_part1.json",
]

AGENT_CONFIGS = {
    "omission": {
        "category": "omission",
        "prompt_path": PROMPT_ROOT / "omission_agent_prompt_instruct.txt",
        "output_name": "omission_1660.jsonl",
        "error_count": None,
        "negative_count": 400,
        "unsure_count": 0,
    },
    "term": {
        "category": "term",
        "prompt_path": PROMPT_ROOT / "term_agent_prompt_instruct.txt",
        "output_name": "terminology_1006.jsonl",
        "error_count": None,
        "negative_count": 200,
        "unsure_count": 161,
    },
    "grammar": {
        "category": "grammar",
        "prompt_path": PROMPT_ROOT / "grammatical_error_instruct.txt",
        "output_name": "grammatical_600.jsonl",
        "error_count": 500,
        "negative_count": 100,
        "unsure_count": 0,
    },
    "fact": {
        "category": "fact",
        "prompt_path": PROMPT_ROOT / "factual_error_agent_prompt_instruct.txt",
        "output_name": "factual_600.jsonl",
        "error_count": 500,
        "negative_count": 100,
        "unsure_count": 100,
    },
    "loanword": {
        "category": "loanword",
        "prompt_path": PROMPT_ROOT / "loanword_agent_prompt_instruct.txt",
        "output_name": "loanword_600.jsonl",
        "error_count": 500,
        "negative_count": 100,
        "unsure_count": 100,
    },
}

EOS_FORMS = {"<EOS>", "[EOS]", "EOS"}
ANCHOR_STRIP_CHARS = "`'\"“”‘’.,;:!?()[]{}<>"


def normalize_text(value: Any) -> str:
    return " ".join(str(value or "").split())


def read_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {path}:{line_number}: {exc}") from exc


def write_jsonl(path: Path, records: Sequence[Dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def write_json(path: Path, obj: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def load_raw_rows(paths: Sequence[Path]) -> Tuple[List[Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    rows: List[Dict[str, Any]] = []
    by_id: Dict[str, Dict[str, Any]] = {}
    for path in paths:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, list):
            raise ValueError(f"Expected JSON array: {path}")
        for row in data:
            sample_id = str(row.get("sample_id", "") or "")
            if not sample_id:
                raise ValueError(f"Missing sample_id in {path}")
            rows.append(row)
            by_id[sample_id] = row
    return rows, by_id


def load_span_annotations(paths: Sequence[Path]) -> Tuple[List[Dict[str, Any]], Set[str]]:
    annotations: List[Dict[str, Any]] = []
    parse_error_sample_ids: Set[str] = set()
    for path in paths:
        for record in read_jsonl(path):
            sample_id = str(record.get("sample_id", "") or "")
            if record.get("parse_status") != "ok":
                if sample_id:
                    parse_error_sample_ids.add(sample_id)
                continue
            category = str(record.get("parsed_category", "") or "")
            if category in {"omission", "term", "grammar", "fact", "loanword"}:
                annotations.append(record)
    return annotations, parse_error_sample_ids


def render_input(prompt_template: str, row: Dict[str, Any]) -> str:
    return (
        prompt_template.replace("{src_sentence}", str(row.get("src", "") or ""))
        .replace("{mt_sentence}", str(row.get("mt", "") or ""))
        .replace("{src}", str(row.get("src", "") or ""))
        .replace("{mt}", str(row.get("mt", "") or ""))
    )


def row_tokens(row: Dict[str, Any]) -> List[str]:
    tokens = row.get("mt_tok_list")
    if tokens is None:
        tokens = str(row.get("mt_tok", "") or "").split()
    return [str(token) for token in (tokens or [])]


def row_tags(row: Dict[str, Any]) -> List[str]:
    tags = row.get("tags_list")
    if tags is None:
        tags = str(row.get("tags", "") or "").split()
    return [str(tag).strip().upper() for tag in (tags or [])]


def annotation_token_indices(annotation: Dict[str, Any], row: Dict[str, Any]) -> List[int]:
    tokens = row_tokens(row)
    tags = row_tags(row)
    out: List[int] = []
    for raw_idx in annotation.get("token_indices") or []:
        try:
            idx = int(raw_idx)
        except Exception:
            continue
        if idx < 0 or idx >= len(tokens) or idx >= len(tags):
            continue
        if is_eos(tokens[idx]):
            continue
        if tags[idx] != "BAD":
            raise ValueError(
                f"Annotation token index is not BAD: span_id={annotation.get('span_id')} "
                f"idx={idx} token={tokens[idx]!r} tag={tags[idx]!r}"
            )
        out.append(idx)
    if not out:
        raise ValueError(f"No BAD token indices for span_id={annotation.get('span_id')}")
    return sorted(set(out))


def annotation_bad_span(annotation: Dict[str, Any], row: Dict[str, Any]) -> str:
    tokens = row_tokens(row)
    indices = annotation_token_indices(annotation, row)
    return normalize_text(" ".join(tokens[idx] for idx in indices))


def is_eos(token: str) -> bool:
    return str(token or "").strip().upper() in EOS_FORMS


def is_usable_anchor(token: str) -> bool:
    value = str(token or "").strip()
    if not value or is_eos(value):
        return False
    return bool(value.strip(ANCHOR_STRIP_CHARS))


def previous_real_token(tokens: Sequence[str], index: int) -> str:
    for idx in range(index - 1, -1, -1):
        token = str(tokens[idx])
        if is_usable_anchor(token):
            return token
    return ""


def next_real_token(tokens: Sequence[str], index: int) -> str:
    for idx in range(index, len(tokens)):
        token = str(tokens[idx])
        if is_usable_anchor(token):
            return token
    return "<EOS>"


def omission_local_marker(annotation: Dict[str, Any], row: Dict[str, Any]) -> str:
    tokens = row_tokens(row)
    indices = annotation_token_indices(annotation, row)
    usable_bad_indices = [idx for idx in indices if is_usable_anchor(tokens[idx])]
    if not usable_bad_indices:
        return ""
    right_idx = usable_bad_indices[0]
    right = tokens[right_idx]
    left = previous_real_token(tokens, right_idx)
    if not left:
        return f"[OMS] {right}"
    return f"{left} [OMS] {right}"


def render_omission_positive(annotation: Dict[str, Any], row: Dict[str, Any]) -> str:
    miss = normalize_text(annotation.get("source_part"))
    subtype = str(annotation.get("omission_subtype", "") or "").strip().lower()
    if subtype == "local":
        marker = omission_local_marker(annotation, row)
        if marker:
            return f"Missing content: YES\n<miss>{miss}</miss><local>{marker}</local>"
        span = annotation_bad_span(annotation, row)
        return f"Missing content: YES\n<miss>{miss}</miss><structural>{span}</structural>"
    if subtype == "structural":
        span = annotation_bad_span(annotation, row)
        return f"Missing content: YES\n<miss>{miss}</miss><structural>{span}</structural>"
    raise ValueError(f"Unknown omission_subtype for {annotation.get('span_id')}: {subtype!r}")


def render_binary_positive(annotation: Dict[str, Any], *, agent: str, unsure: bool) -> str:
    src = normalize_text(annotation.get("source_part"))
    row = annotation.get("_row")
    if not isinstance(row, dict):
        raise ValueError(f"Missing attached raw row for span_id={annotation.get('span_id')}")
    mt = annotation_bad_span(annotation, row)
    tag = "unsure" if unsure else "sure"
    item = f"<{tag}><error_src>{src}</error_src><error_mt>{mt}</error_mt></{tag}>"
    if agent == "term":
        return f"Term error: Yes\n{item}"
    if agent == "fact":
        return f"Fact consistency error: YES\n{item}"
    if agent == "loanword":
        return f"Final judgement:\nLoanword error: Yes\n{item}"
    raise ValueError(f"Unsupported binary agent: {agent}")


def render_grammar_positive(annotation: Dict[str, Any]) -> str:
    row = annotation.get("_row")
    if not isinstance(row, dict):
        raise ValueError(f"Missing attached raw row for span_id={annotation.get('span_id')}")
    span = annotation_bad_span(annotation, row)
    return f"Grammatical error: YES\n<error>{span}</error>"


def render_negative(agent: str) -> str:
    if agent == "omission":
        return "Missing content: NO"
    if agent == "term":
        return "Term error: No"
    if agent == "grammar":
        return "Grammatical error: NO"
    if agent == "fact":
        return "Fact consistency error: NO"
    if agent == "loanword":
        return "Final judgement:\nLoanword error: No"
    raise ValueError(f"Unsupported agent: {agent}")


def make_record(prompt_template: str, row: Dict[str, Any], output: str) -> Dict[str, str]:
    return {
        "input": render_input(prompt_template, row),
        "output": output,
    }


def select_annotations(
    annotations: Sequence[Dict[str, Any]],
    *,
    count: int | None,
    rng: random.Random,
) -> List[Dict[str, Any]]:
    ordered = sorted(annotations, key=lambda item: str(item.get("span_id", "")))
    if count is None:
        return ordered
    if len(ordered) < count:
        raise ValueError(f"Requested {count} annotations, found only {len(ordered)}.")
    return sorted(rng.sample(ordered, count), key=lambda item: str(item.get("span_id", "")))


def select_unsure_ids(
    annotations: Sequence[Dict[str, Any]],
    *,
    count: int,
    rng: random.Random,
) -> Set[str]:
    if count <= 0:
        return set()
    if len(annotations) < count:
        raise ValueError(f"Requested {count} unsure annotations, found only {len(annotations)}.")
    return {str(item.get("span_id", "")) for item in rng.sample(list(annotations), count)}


def sample_negative_rows(
    rows: Sequence[Dict[str, Any]],
    *,
    forbidden_sample_ids: Set[str],
    parse_error_sample_ids: Set[str],
    count: int,
    rng: random.Random,
) -> List[Dict[str, Any]]:
    candidates = [
        row
        for row in rows
        if str(row.get("sample_id", "") or "") not in forbidden_sample_ids
        and str(row.get("sample_id", "") or "") not in parse_error_sample_ids
    ]
    if len(candidates) < count:
        raise ValueError(f"Requested {count} negative rows, found only {len(candidates)}.")
    return sorted(rng.sample(candidates, count), key=lambda row: int(row.get("sample_index", -1)))


def build_agent_examples(
    *,
    agent: str,
    config: Dict[str, Any],
    annotations_by_category: Dict[str, List[Dict[str, Any]]],
    sample_ids_by_category: Dict[str, Set[str]],
    parse_error_sample_ids: Set[str],
    raw_rows: Sequence[Dict[str, Any]],
    raw_by_id: Dict[str, Dict[str, Any]],
    seed: int,
) -> Tuple[List[Dict[str, str]], Dict[str, Any]]:
    rng = random.Random(seed)
    category = str(config["category"])
    prompt_template = Path(config["prompt_path"]).read_text(encoding="utf-8").strip()
    positives = select_annotations(annotations_by_category[category], count=config["error_count"], rng=rng)
    unsure_ids = select_unsure_ids(positives, count=int(config["unsure_count"]), rng=rng)
    negatives = sample_negative_rows(
        raw_rows,
        forbidden_sample_ids=sample_ids_by_category[category],
        parse_error_sample_ids=parse_error_sample_ids,
        count=int(config["negative_count"]),
        rng=rng,
    )

    records: List[Dict[str, str]] = []
    positive_kind_counts: Counter[str] = Counter()
    for annotation in positives:
        sample_id = str(annotation.get("sample_id", "") or "")
        row = raw_by_id.get(sample_id)
        if row is None:
            raise KeyError(f"Missing raw row for sample_id={sample_id}")
        annotation["_row"] = row
        if agent == "omission":
            output = render_omission_positive(annotation, row)
            positive_kind_counts[str(annotation.get("omission_subtype", "") or "unknown")] += 1
        elif agent == "grammar":
            output = render_grammar_positive(annotation)
            positive_kind_counts["error"] += 1
        elif agent in {"term", "fact", "loanword"}:
            is_unsure = str(annotation.get("span_id", "")) in unsure_ids
            output = render_binary_positive(annotation, agent=agent, unsure=is_unsure)
            positive_kind_counts["unsure" if is_unsure else "sure"] += 1
        else:
            raise ValueError(f"Unsupported agent: {agent}")
        records.append(make_record(prompt_template, row, output))

    for row in negatives:
        records.append(make_record(prompt_template, row, render_negative(agent)))

    rng.shuffle(records)
    report = {
        "agent": agent,
        "category": category,
        "output_name": str(config["output_name"]),
        "positive_count": len(positives),
        "negative_count": len(negatives),
        "total_count": len(records),
        "positive_kind_counts": dict(sorted(positive_kind_counts.items())),
        "negative_source": "part0_part1_rows_without_target_category_and_without_parse_errors",
    }
    return records, report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build SFT data for the five primary instruct QE agents.")
    parser.add_argument("--output_dir", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--seed", type=int, default=20260511)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    raw_rows, raw_by_id = load_raw_rows(DEFAULT_RAW_PATHS)
    annotations, parse_error_sample_ids = load_span_annotations(DEFAULT_SPAN_PATHS)

    annotations_by_category: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    sample_ids_by_category: Dict[str, Set[str]] = defaultdict(set)
    for annotation in annotations:
        category = str(annotation.get("parsed_category", "") or "")
        annotations_by_category[category].append(annotation)
        sample_ids_by_category[category].add(str(annotation.get("sample_id", "") or ""))

    report: Dict[str, Any] = {
        "seed": args.seed,
        "raw_paths": [str(path) for path in DEFAULT_RAW_PATHS],
        "span_paths": [str(path) for path in DEFAULT_SPAN_PATHS],
        "raw_row_count": len(raw_rows),
        "parse_error_sample_count": len(parse_error_sample_ids),
        "available_annotation_counts": {
            category: len(items) for category, items in sorted(annotations_by_category.items())
        },
        "agents": {},
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for offset, (agent, config) in enumerate(AGENT_CONFIGS.items()):
        records, agent_report = build_agent_examples(
            agent=agent,
            config=config,
            annotations_by_category=annotations_by_category,
            sample_ids_by_category=sample_ids_by_category,
            parse_error_sample_ids=parse_error_sample_ids,
            raw_rows=raw_rows,
            raw_by_id=raw_by_id,
            seed=args.seed + offset * 1009,
        )
        output_path = args.output_dir / str(config["output_name"])
        write_jsonl(output_path, records)
        report["agents"][agent] = {
            **agent_report,
            "output_path": str(output_path),
        }
        print(f"{agent}: wrote {len(records)} -> {output_path}")

    report_path = args.output_dir / "primary_agent_sft_data_report.json"
    write_json(report_path, report)
    print(f"report -> {report_path}")


if __name__ == "__main__":
    main()
