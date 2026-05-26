#!/usr/bin/env python3
from __future__ import annotations

import argparse
import glob
import html
import json
import os
import re
import sys
import time
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import requests


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_LANGUAGE_PAIR = "en-mr"
DEFAULT_INPUT_PATHS = {
    "en-mr": SCRIPT_DIR.parent / "raw_data" / "en-mr-2022-train-span-4333.json",
    "en-de": Path("${QE_DATA_ROOT}${DATA_ROOT}/w_span/processed/en-de-merged.json"),
    "zh-en": Path("${QE_DATA_ROOT}${DATA_ROOT}/w_span/processed/zh-en-merged.json"),
}
DEFAULT_PART_GLOBS = [
    str(SCRIPT_DIR.parent / "raw_data" / "en-mr-2022-train-span-4666_part*.json"),
    str(SCRIPT_DIR.parent / "raw_data" / "en-mr-2022-train-span-4666_part_*.json"),
]
DEFAULT_PROMPT_PATHS = {
    "en-mr": SCRIPT_DIR / "api_prompt_en-mr.txt",
    "en-de": SCRIPT_DIR / "api_prompt_en-de.txt",
    "zh-en": SCRIPT_DIR / "api_prompt_zh-en.txt",
}
DEFAULT_MODEL = "deepseek-v4-pro"
DEFAULT_BASE_URL = "https://api.deepseek.com"
DEFAULT_OUTPUT_ROOT = SCRIPT_DIR / "results"

VALID_CATEGORIES = {
    "omission",
    "grammar",
    "fact",
    "term",
    "loanword",
    "punctuation",
    "fluency",
    "style",
    "other",
}
OMISSION_SUBTYPES = {"local", "structural"}
OTHER_ALIASES = {
    "others": "other",
    "grammatical": "grammar",
    "grammatical error": "grammar",
    "factual": "fact",
    "factual error": "fact",
    "terminology": "term",
    "terminology error": "term",
    "loanword error": "loanword",
    "punct": "punctuation",
    "punctuation error": "punctuation",
    "fluency error": "fluency",
    "style error": "style",
}
EOS_INPUT_TOKEN = "[EOS]"
EOS_TOKEN_FORMS = {"<EOS>", "[EOS]", "EOS"}


@dataclass(frozen=True)
class SpanTask:
    span_id: str
    sample_id: str
    sample_index: int
    error_index: int
    error_span: str
    error_type: str
    error_text: str
    api_error_text: str
    char_start: int
    char_end: int
    token_indices: Tuple[int, ...]
    token_texts: Tuple[str, ...]
    language_pair: str
    src: str
    mt: str
    prompt: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Annotate English-Marathi MT error spans with DeepSeek and expand the span-level "
            "annotation to token-level jsonl records. Also supports en-de and zh-en span data."
        )
    )
    parser.add_argument(
        "--lang_pair",
        "--language_pair",
        choices=sorted(DEFAULT_INPUT_PATHS),
        default=DEFAULT_LANGUAGE_PAIR,
        help="Language pair configuration used for default input/prompt paths.",
    )
    parser.add_argument(
        "--input_path",
        default="",
        help="Single input JSON file. Defaults to the path configured by --lang_pair when no batch selector is used.",
    )
    parser.add_argument(
        "--extra_input_path",
        action="append",
        default=[],
        help="Additional input JSON file. Can be passed multiple times.",
    )
    parser.add_argument(
        "--input_glob",
        action="append",
        default=[],
        help="Glob pattern for input JSON files. Can be passed multiple times.",
    )
    parser.add_argument(
        "--all_parts",
        action="store_true",
        help="Annotate all default split part files matching en-mr-2022-train-span-4666_part*.json.",
    )
    parser.add_argument("--prompt_path", default="", help="Prompt template path. Defaults to api_prompt_<lang_pair>.txt.")
    parser.add_argument("--output_dir", default="")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--base_url", default=DEFAULT_BASE_URL)
    parser.add_argument("--api_key_env", default="DEEPSEEK_API_KEY")
    parser.add_argument("--max_items", type=int, default=0, help="Limit pending API calls; 0 means all.")
    parser.add_argument("--num_workers", "--num_worker", type=int, default=4)
    parser.add_argument(
        "--save_every",
        "--checkpoint_every",
        type=int,
        default=50,
        help="Rebuild token annotations and error_type_counts.json after this many completed API tasks. 0 disables periodic checkpoints.",
    )
    parser.add_argument("--timeout", type=float, default=60.0)
    parser.add_argument("--max_retries", type=int, default=3)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max_tokens", type=int, default=128)
    parser.add_argument("--thinking", choices=["disabled", "enabled"], default="disabled")
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--progress", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--verbose", action="store_true", help="Print one line per completed span in addition to progress.")
    parser.add_argument("--dry_run", action="store_true")
    return parser.parse_args()


def normalize_text(value: Any) -> str:
    return " ".join(str(value or "").split())


def json_dumps(record: Dict[str, Any]) -> str:
    return json.dumps(record, ensure_ascii=False, sort_keys=True)


def format_duration(seconds: float) -> str:
    if seconds < 0 or seconds == float("inf"):
        return "?:??"
    seconds_int = int(seconds)
    hours, rem = divmod(seconds_int, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours:d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:d}:{secs:02d}"


class ProgressReporter:
    def __init__(self, total: int, *, enabled: bool, stream: Any = None) -> None:
        self.total = max(total, 0)
        self.enabled = enabled and self.total > 0
        self.stream = stream or sys.stderr
        self.start_time = time.time()
        self.done = 0
        self.status_counts: Counter[str] = Counter()
        self._last_render_len = 0

    def update(self, status: str) -> None:
        self.done += 1
        self.status_counts[status or "unknown"] += 1
        self.render(final=False)

    def render(self, *, final: bool) -> None:
        if not self.enabled:
            return
        elapsed = max(time.time() - self.start_time, 1e-9)
        rate = self.done / elapsed
        remaining = (self.total - self.done) / rate if rate > 0 else float("inf")
        percent = (self.done / self.total * 100.0) if self.total else 100.0
        ok = self.status_counts.get("ok", 0)
        parse_error = self.status_counts.get("parse_error", 0)
        api_error = self.status_counts.get("api_error", 0)
        empty = self.status_counts.get("empty", 0)
        unknown = sum(
            count
            for status, count in self.status_counts.items()
            if status not in {"ok", "parse_error", "api_error", "empty"}
        )
        line = (
            f"progress {self.done}/{self.total} {percent:6.2f}% "
            f"ok={ok} parse_error={parse_error} api_error={api_error} empty={empty} other={unknown} "
            f"rate={rate:.2f}/s elapsed={format_duration(elapsed)} eta={format_duration(remaining)}"
        )
        padding = " " * max(self._last_render_len - len(line), 0)
        self.stream.write("\r" + line + padding)
        if final or self.done >= self.total:
            self.stream.write("\n")
        self.stream.flush()
        self._last_render_len = len(line)


def iter_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    if not path.exists():
        return
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {path}:{line_number}: {exc}") from exc


def append_jsonl(path: Path, records: Sequence[Dict[str, Any]], lock: Optional[Lock] = None) -> None:
    if not records:
        return

    def write() -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            for record in records:
                handle.write(json_dumps(record) + "\n")
            handle.flush()

    if lock is None:
        write()
    else:
        with lock:
            write()


def write_json(path: Path, obj: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_jsonl(path: Path, records: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json_dumps(record) + "\n")


def load_dataset(path: Path) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        rows = json.load(handle)
    if not isinstance(rows, list):
        raise ValueError(f"Expected a JSON array in {path}")
    return rows


def default_input_path(language_pair: str) -> Path:
    try:
        return DEFAULT_INPUT_PATHS[language_pair]
    except KeyError as exc:
        raise ValueError(f"Unsupported language pair: {language_pair}") from exc


def default_prompt_path(language_pair: str) -> Path:
    try:
        return DEFAULT_PROMPT_PATHS[language_pair]
    except KeyError as exc:
        raise ValueError(f"Unsupported language pair: {language_pair}") from exc


def natural_path_key(path: Path) -> Tuple[Any, ...]:
    parts = re.split(r"(\d+)", path.name)
    return tuple(int(part) if part.isdigit() else part for part in parts)


def resolve_input_paths(args: argparse.Namespace) -> List[Path]:
    raw_paths: List[str] = []
    if args.all_parts:
        if args.lang_pair != "en-mr":
            raise ValueError("--all_parts is only configured for en-mr split files.")
        for pattern in DEFAULT_PART_GLOBS:
            raw_paths.extend(glob.glob(pattern))
    if args.input_path:
        raw_paths.append(args.input_path)
    raw_paths.extend(args.extra_input_path or [])
    for pattern in args.input_glob or []:
        raw_paths.extend(glob.glob(pattern))
    if not raw_paths:
        raw_paths.append(str(default_input_path(args.lang_pair)))

    resolved: List[Path] = []
    seen: set[str] = set()
    for raw_path in raw_paths:
        path = Path(raw_path).expanduser().resolve()
        key = str(path)
        if key in seen:
            continue
        seen.add(key)
        resolved.append(path)

    if args.all_parts:
        default_single = default_input_path(args.lang_pair).resolve()
        part_paths = [
            Path(path).resolve()
            for pattern in DEFAULT_PART_GLOBS
            for path in glob.glob(pattern)
        ]
        if part_paths and default_single in resolved:
            resolved = [path for path in resolved if path != default_single]

    if not resolved:
        raise ValueError("No input files matched.")
    missing = [path for path in resolved if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing input files:\n" + "\n".join(str(path) for path in missing))
    return sorted(resolved, key=natural_path_key)


def row_tokens_tags_and_offsets(row: Dict[str, Any], mt: str) -> Tuple[List[str], Optional[List[str]], List[Tuple[int, int]]]:
    raw_tokens = row.get("mt_tok_list")
    if raw_tokens is None:
        mt_tok = row.get("mt_tok")
        raw_tokens = str(mt_tok or "").split() if mt_tok else None

    raw_tags = row.get("tags_list")
    if raw_tags is None:
        raw_tag_text = row.get("tags")
        raw_tags = str(raw_tag_text or "").split() if raw_tag_text else None

    if raw_tokens is None:
        matches = list(re.finditer(r"\w+(?:[’']\w+)?|[^\w\s]", mt))
        tokens = [match.group(0) for match in matches]
        offsets = [(match.start(), match.end()) for match in matches]
        return tokens, None, offsets

    tokens = [normalize_mt_token(token) for token in (raw_tokens or [])]
    tags = [str(tag).strip().upper() for tag in (raw_tags or [])] if raw_tags is not None else None

    if tags is not None and len(tokens) != len(tags):
        raise ValueError(
            f"Token/tag length mismatch for sample_id={row.get('sample_id')}: "
            f"{len(tokens)} tokens vs {len(tags)} tags"
        )
    return tokens, tags, compute_token_offsets(mt, tokens)


def normalize_mt_token(token: Any) -> str:
    token_text = html.unescape(str(token))
    if "<EOS>" in token_text.upper():
        return "<EOS>"
    return token_text


def parse_error_span(span: str) -> Tuple[int, int]:
    match = re.fullmatch(r"\s*(\d+)\s*-\s*(\d+)\s*", str(span or ""))
    if not match:
        raise ValueError(f"Invalid error span: {span!r}")
    start = int(match.group(1))
    end = int(match.group(2))
    if start < 0 or end < start:
        raise ValueError(f"Invalid error span range: {span!r}")
    return start, end


def is_eos_token(value: Any) -> bool:
    return str(value or "").strip().upper() in EOS_TOKEN_FORMS


def compute_token_offsets(mt: str, tokens: Sequence[str]) -> List[Tuple[int, int]]:
    offsets: List[Tuple[int, int]] = []
    cursor = 0
    for token in tokens:
        token_text = str(token)
        if is_eos_token(token_text):
            offsets.append((len(mt), len(mt)))
            continue
        idx = mt.find(token_text, cursor)
        if idx < 0:
            idx = mt.find(token_text)
        if idx < 0:
            raise ValueError(f"Could not align token {token_text!r} in MT sentence: {mt!r}")
        offsets.append((idx, idx + len(token_text)))
        cursor = idx + len(token_text)
    return offsets


def token_indices_for_char_span(
    offsets: Sequence[Tuple[int, int]],
    tokens: Sequence[str],
    start: int,
    end: int,
    mt_len: int,
) -> Tuple[int, ...]:
    if start == end == mt_len:
        return tuple(
            idx
            for idx, ((tok_start, tok_end), token) in enumerate(zip(offsets, tokens))
            if tok_start == tok_end == mt_len and is_eos_token(token)
        )
    return tuple(idx for idx, (tok_start, tok_end) in enumerate(offsets) if not (tok_end <= start or tok_start >= end))


def prompt_error_text(error_text: str, token_texts: Sequence[str], start: int, end: int, mt_len: int) -> str:
    if normalize_text(error_text) and not is_eos_token(error_text):
        return error_text
    if any(is_eos_token(token) for token in token_texts):
        return EOS_INPUT_TOKEN
    if start == end == mt_len:
        return EOS_INPUT_TOKEN
    return error_text


def render_prompt(prompt_template: str, src: str, mt: str, error: str) -> str:
    return (
        prompt_template.replace("{src_sentence}", src)
        .replace("{mt_sentence}", mt)
        .replace("{error}", error)
    )


def grouped_bad_token_errors(
    row: Dict[str, Any],
    tokens: Sequence[str],
    tags: Optional[Sequence[str]],
    offsets: Sequence[Tuple[int, int]],
    mt: str,
) -> List[Dict[str, Any]]:
    if not tags:
        return []
    starts = row.get("starts") if isinstance(row.get("starts"), list) else []
    ends = row.get("ends") if isinstance(row.get("ends"), list) else []
    severities = row.get("severities") if isinstance(row.get("severities"), list) else []
    severity_by_span = {
        (int(start), int(end)): str(severity)
        for start, end, severity in zip(starts, ends, severities)
        if isinstance(start, int) and isinstance(end, int) and start >= 0 and end >= start
    }

    errors: List[Dict[str, Any]] = []
    idx = 0
    while idx < len(tags):
        if str(tags[idx]).strip().upper() != "BAD":
            idx += 1
            continue
        group_start = idx
        while idx < len(tags) and str(tags[idx]).strip().upper() == "BAD":
            idx += 1
        group_indices = tuple(range(group_start, idx))
        non_eos_offsets = [
            offsets[token_idx]
            for token_idx in group_indices
            if token_idx < len(offsets) and not is_eos_token(tokens[token_idx])
        ]
        if non_eos_offsets:
            char_start = min(start for start, _ in non_eos_offsets)
            char_end = max(end for _, end in non_eos_offsets)
            error_text = mt[char_start:char_end]
        else:
            char_start = len(mt)
            char_end = len(mt)
            error_text = EOS_INPUT_TOKEN

        error_type = severity_by_span.get((char_start, char_end), "")
        if not error_type and severities and len(severities) == 1 and str(severities[0]) != "no-error":
            error_type = str(severities[0])
        errors.append(
            {
                "span": f"{char_start}-{char_end}",
                "type": error_type,
                "text": error_text,
                "token_indices": list(group_indices),
            }
        )
    return errors


def first_present_text(row: Dict[str, Any], keys: Sequence[str]) -> str:
    for key in keys:
        value = row.get(key)
        if value is not None and str(value):
            return str(value)
    return ""


def source_text_for(row: Dict[str, Any], language_pair: str) -> str:
    source_keys_by_pair = {
        "en-mr": ("src", "src_en"),
        "en-de": ("src", "src_en"),
        "zh-en": ("src", "src_zh"),
    }
    keys = source_keys_by_pair.get(language_pair, ("src", "src_en", "src_zh", "source"))
    return first_present_text(row, (*keys, "source", "source_text"))


def mt_text_for(row: Dict[str, Any], language_pair: str) -> str:
    mt_keys_by_pair = {
        "en-mr": ("mt", "tgt_mr"),
        "en-de": ("mt", "tgt_de"),
        "zh-en": ("mt", "tgt_en"),
    }
    keys = mt_keys_by_pair.get(language_pair, ("mt", "tgt_mr", "tgt_de", "tgt_en", "target"))
    return first_present_text(row, (*keys, "target", "translation"))


def build_span_tasks(
    rows: Sequence[Dict[str, Any]],
    prompt_template: str,
    *,
    language_pair: str,
    input_stem: str,
) -> List[SpanTask]:
    tasks: List[SpanTask] = []
    for row_index, row in enumerate(rows):
        sample_index = int(row.get("sample_index", row_index))
        sample_id = str(row.get("sample_id", "") or f"{input_stem}-{sample_index}")
        src = source_text_for(row, language_pair)
        mt = mt_text_for(row, language_pair)
        if not src:
            raise ValueError(f"Missing source text for sample_id={sample_id}")
        if not mt:
            raise ValueError(f"Missing MT text for sample_id={sample_id}")
        tokens, tags, offsets = row_tokens_tags_and_offsets(row, mt)
        errors = row.get("errors") or grouped_bad_token_errors(row, tokens, tags, offsets, mt)
        if not isinstance(errors, list):
            raise ValueError(f"Expected errors list for sample_id={sample_id}")

        for error_index, error in enumerate(errors):
            if not isinstance(error, dict):
                raise ValueError(f"Expected error dict for sample_id={sample_id} error_index={error_index}")
            span = str(error.get("span", "") or "")
            start, end = parse_error_span(span)
            if end > len(mt):
                raise ValueError(
                    f"Error span {span!r} exceeds MT length {len(mt)} for sample_id={sample_id}"
                )
            error_text = str(error.get("text", "") or mt[start:end])
            explicit_indices = error.get("token_indices")
            if isinstance(explicit_indices, list):
                indices = tuple(int(item) for item in explicit_indices)
            else:
                indices = token_indices_for_char_span(offsets, tokens, start, end, len(mt))
            if not indices:
                raise ValueError(f"No tokens aligned to error span {span!r} for sample_id={sample_id}")
            non_bad = [idx for idx in indices if tags is not None and tags[idx] != "BAD"]
            if tags is not None and non_bad:
                raise ValueError(
                    f"Error span {span!r} for sample_id={sample_id} overlaps non-BAD token indices {non_bad}"
                )
            token_texts = tuple(tokens[idx] for idx in indices)
            api_error_text = prompt_error_text(error_text, token_texts, start, end, len(mt))
            span_id = f"{sample_id}::error-{error_index:04d}::{start}-{end}"
            tasks.append(
                SpanTask(
                    span_id=span_id,
                    sample_id=sample_id,
                    sample_index=sample_index,
                    error_index=error_index,
                    error_span=span,
                    error_type=str(error.get("type", "") or ""),
                    error_text=error_text,
                    api_error_text=api_error_text,
                    char_start=start,
                    char_end=end,
                    token_indices=indices,
                    token_texts=token_texts,
                    language_pair=language_pair,
                    src=src,
                    mt=mt,
                    prompt=render_prompt(prompt_template, src=src, mt=mt, error=api_error_text),
                )
            )
    return tasks


def output_dir_for(args: argparse.Namespace, input_path: Path, *, multiple_inputs: bool) -> Path:
    if args.output_dir:
        base = Path(args.output_dir).resolve()
        return (base / input_path.stem).resolve() if multiple_inputs else base
    return (DEFAULT_OUTPUT_ROOT / args.model / input_path.stem).resolve()


def task_metadata(task: SpanTask) -> Dict[str, Any]:
    return {
        "span_id": task.span_id,
        "sample_id": task.sample_id,
        "sample_index": task.sample_index,
        "error_index": task.error_index,
        "error_span": task.error_span,
        "error_type": task.error_type,
        "error_text": task.error_text,
        "api_error_text": task.api_error_text,
        "char_start": task.char_start,
        "char_end": task.char_end,
        "token_indices": list(task.token_indices),
        "token_texts": list(task.token_texts),
        "language_pair": task.language_pair,
        "src": task.src,
        "mt": task.mt,
    }


def normalize_category(category: str) -> str:
    lowered = category.lower().strip()
    return OTHER_ALIASES.get(lowered, lowered)


def bracket_tags(line: str) -> List[str]:
    return [normalize_category(item) for item in re.findall(r"\[([^\[\]]+)\]", line)]


def parse_other_reason(
    lines: Sequence[str],
    category_line_index: int,
    source_line_index: Optional[int],
) -> str:
    first_line_reason = ""
    if 0 <= category_line_index < len(lines):
        first_line_reason = re.sub(r"\[[^\[\]]+\]", "", lines[category_line_index]).strip(" :-\t")
    if source_line_index is None:
        candidate_lines = lines[category_line_index + 1 :]
    else:
        candidate_lines = lines[category_line_index + 1 : source_line_index]
    cleaned: List[str] = []
    if first_line_reason and not first_line_reason.lower().startswith("source:"):
        cleaned.append(first_line_reason)
    for line in candidate_lines:
        text = line.strip()
        if not text:
            continue
        if text.lower().startswith("source:"):
            continue
        cleaned.append(text)
    return normalize_text(" ".join(cleaned))


def parse_response(raw_response: str) -> Dict[str, Any]:
    text = str(raw_response or "").strip()
    if not text:
        return {
            "parse_status": "empty",
            "parse_errors": ["empty_response"],
            "parsed_category": "",
            "omission_subtype": "",
            "source_part": "",
            "other_reason": "",
        }

    lines = [line.rstrip() for line in text.splitlines() if line.strip()]
    category_line_index = -1
    tags: List[str] = []
    for idx, line in enumerate(lines):
        line_tags = bracket_tags(line)
        if any(tag in VALID_CATEGORIES for tag in line_tags):
            category_line_index = idx
            tags = line_tags
            break
    category = ""
    omission_subtype = ""
    parse_errors: List[str] = []
    for tag in tags:
        normalized = normalize_category(tag)
        if normalized in VALID_CATEGORIES and not category:
            category = normalized
        if normalized in OMISSION_SUBTYPES and not omission_subtype:
            omission_subtype = normalized

    if not category:
        parse_errors.append("missing_category")
    if category == "omission" and omission_subtype not in OMISSION_SUBTYPES:
        parse_errors.append("missing_omission_subtype")

    source_part = ""
    source_line_index: Optional[int] = None
    for idx, line in enumerate(lines):
        match = re.match(r"^\s*source\s*:\s*(.*)$", line, flags=re.IGNORECASE)
        if match:
            source_line_index = idx
            source_part = normalize_text(match.group(1))
            if not source_part and idx + 1 < len(lines):
                source_part = normalize_text(lines[idx + 1])
            break

    if source_line_index is None:
        parse_errors.append("missing_source_line")

    other_reason = parse_other_reason(lines, category_line_index, source_line_index) if category == "other" else ""
    if category == "other" and not other_reason:
        parse_errors.append("missing_other_reason")

    return {
        "parse_status": "ok" if not parse_errors else "parse_error",
        "parse_errors": parse_errors,
        "parsed_category": category,
        "omission_subtype": omission_subtype if category == "omission" else "",
        "source_part": source_part,
        "other_reason": other_reason,
    }


def build_messages(prompt: str) -> List[Dict[str, str]]:
    return [{"role": "user", "content": prompt}]


def extract_response_content(payload: Dict[str, Any]) -> Tuple[str, str, Dict[str, Any]]:
    choices = payload.get("choices") or []
    if not choices:
        return "", "", payload.get("usage") or {}
    choice = choices[0] or {}
    message = choice.get("message") or {}
    content = message.get("content")
    if content is None:
        content = ""
    return str(content), str(choice.get("finish_reason", "") or ""), payload.get("usage") or {}


def call_deepseek(task: SpanTask, args: argparse.Namespace, api_key: str) -> Tuple[str, str, Dict[str, Any], Dict[str, Any]]:
    url = args.base_url.rstrip("/") + "/chat/completions"
    body: Dict[str, Any] = {
        "model": args.model,
        "messages": build_messages(task.prompt),
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        "stream": False,
        "thinking": {"type": args.thinking},
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    response = requests.post(url, headers=headers, json=body, timeout=args.timeout)
    response.raise_for_status()
    payload = response.json()
    content, finish_reason, usage = extract_response_content(payload)
    return content, finish_reason, usage, {
        "response_id": payload.get("id", ""),
        "response_model": payload.get("model", ""),
        "system_fingerprint": payload.get("system_fingerprint", ""),
    }


def build_attempt_record(
    task: SpanTask,
    args: argparse.Namespace,
    *,
    attempt: int,
    raw_response: str = "",
    finish_reason: str = "",
    usage: Optional[Dict[str, Any]] = None,
    response_meta: Optional[Dict[str, Any]] = None,
    api_error: str = "",
) -> Dict[str, Any]:
    parsed = parse_response(raw_response) if raw_response else {
        "parse_status": "api_error" if api_error else "empty",
        "parse_errors": [api_error] if api_error else ["empty_response"],
        "parsed_category": "",
        "omission_subtype": "",
        "source_part": "",
        "other_reason": "",
    }
    status = parsed.get("parse_status", "")
    if api_error:
        status = "api_error"
    return {
        **task_metadata(task),
        "model": args.model,
        "base_url": args.base_url,
        "attempt": attempt,
        "created_at_unix": time.time(),
        "raw_response": raw_response,
        "finish_reason": finish_reason,
        "usage": usage or {},
        "api_error": api_error,
        "parse_status": status,
        "parse_errors": parsed.get("parse_errors", []),
        "parsed_category": parsed.get("parsed_category", ""),
        "omission_subtype": parsed.get("omission_subtype", ""),
        "source_part": parsed.get("source_part", ""),
        "other_reason": parsed.get("other_reason", ""),
        **(response_meta or {}),
    }


def run_task_with_retries(task: SpanTask, args: argparse.Namespace, api_key: str) -> List[Dict[str, Any]]:
    attempts: List[Dict[str, Any]] = []
    total_attempts = max(args.max_retries, 0) + 1
    for attempt in range(1, total_attempts + 1):
        try:
            raw_response, finish_reason, usage, response_meta = call_deepseek(task, args, api_key)
            record = build_attempt_record(
                task,
                args,
                attempt=attempt,
                raw_response=raw_response,
                finish_reason=finish_reason,
                usage=usage,
                response_meta=response_meta,
            )
        except Exception as exc:
            record = build_attempt_record(task, args, attempt=attempt, api_error=repr(exc))

        attempts.append(record)
        if record.get("parse_status") == "ok":
            break
        if attempt < total_attempts:
            time.sleep(min(2 ** (attempt - 1), 30))
    return attempts


def latest_successful_records(path: Path) -> Dict[str, Dict[str, Any]]:
    latest: Dict[str, Dict[str, Any]] = {}
    for record in iter_jsonl(path):
        if record.get("parse_status") == "ok":
            span_id = str(record.get("span_id", "") or "")
            if span_id:
                latest[span_id] = record
    return latest


def expand_tokens(tasks: Sequence[SpanTask], successful: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    task_map = {task.span_id: task for task in tasks}
    for span_id in sorted(successful, key=lambda item: (task_map.get(item).sample_index if task_map.get(item) else 10**18, item)):
        record = successful[span_id]
        task = task_map.get(span_id)
        token_indices = list(record.get("token_indices") or (list(task.token_indices) if task else []))
        token_texts = list(record.get("token_texts") or (list(task.token_texts) if task else []))
        for local_index, token_index in enumerate(token_indices):
            token_text = token_texts[local_index] if local_index < len(token_texts) else ""
            rows.append(
                {
                    "token_annotation_id": f"{span_id}::tok-{token_index}",
                    "span_id": span_id,
                    "sample_id": record.get("sample_id", ""),
                    "sample_index": record.get("sample_index", -1),
                    "error_index": record.get("error_index", -1),
                    "token_index": token_index,
                    "token_text": token_text,
                    "error_text": record.get("error_text", ""),
                    "api_error_text": record.get("api_error_text", ""),
                    "error_span": record.get("error_span", ""),
                    "language_pair": record.get("language_pair", ""),
                    "src": record.get("src", ""),
                    "mt": record.get("mt", ""),
                    "model": record.get("model", ""),
                    "raw_response": record.get("raw_response", ""),
                    "finish_reason": record.get("finish_reason", ""),
                    "usage": record.get("usage", {}),
                    "parse_status": record.get("parse_status", ""),
                    "parse_errors": record.get("parse_errors", []),
                    "parsed_category": record.get("parsed_category", ""),
                    "omission_subtype": record.get("omission_subtype", ""),
                    "source_part": record.get("source_part", ""),
                    "other_reason": record.get("other_reason", ""),
                }
            )
    return rows


def count_records(span_records: Sequence[Dict[str, Any]], token_records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    span_category_counts = Counter(str(record.get("parsed_category", "") or "unknown") for record in span_records)
    token_category_counts = Counter(str(record.get("parsed_category", "") or "unknown") for record in token_records)
    span_omission_counts = Counter(
        str(record.get("omission_subtype", "") or "unknown")
        for record in span_records
        if record.get("parsed_category") == "omission"
    )
    token_omission_counts = Counter(
        str(record.get("omission_subtype", "") or "unknown")
        for record in token_records
        if record.get("parsed_category") == "omission"
    )
    span_other_reasons = Counter(
        normalize_text(record.get("other_reason"))
        for record in span_records
        if record.get("parsed_category") == "other"
    )
    token_other_reasons = Counter(
        normalize_text(record.get("other_reason"))
        for record in token_records
        if record.get("parsed_category") == "other"
    )
    span_other_reasons.pop("", None)
    token_other_reasons.pop("", None)

    return {
        "successful_span_count": len(span_records),
        "token_annotation_count": len(token_records),
        "token_error_type_counts": dict(sorted(token_category_counts.items())),
        "span_error_type_counts": dict(sorted(span_category_counts.items())),
        "token_omission_subtype_counts": dict(sorted(token_omission_counts.items())),
        "span_omission_subtype_counts": dict(sorted(span_omission_counts.items())),
        "token_other_reason_counts": dict(sorted(token_other_reasons.items())),
        "span_other_reason_counts": dict(sorted(span_other_reasons.items())),
        "other_reasons": sorted(span_other_reasons),
    }


def rebuild_derived_outputs(tasks: Sequence[SpanTask], span_path: Path, token_path: Path, counts_path: Path) -> None:
    successful_map = latest_successful_records(span_path)
    task_order = {task.span_id: index for index, task in enumerate(tasks)}
    span_records = [
        record
        for _, record in sorted(
            successful_map.items(),
            key=lambda item: task_order.get(item[0], 10**18),
        )
    ]
    token_records = expand_tokens(tasks, successful_map)
    write_jsonl(token_path, token_records)
    write_json(counts_path, count_records(span_records, token_records))


def save_checkpoint(
    tasks: Sequence[SpanTask],
    span_path: Path,
    token_path: Path,
    counts_path: Path,
    *,
    completed: int,
    total: int,
    reason: str,
    progress_enabled: bool,
) -> Dict[str, int]:
    if progress_enabled:
        print()
    rebuild_derived_outputs(tasks, span_path, token_path, counts_path)
    latest_successes = latest_successful_records(span_path)
    token_count = sum(len(record.get("token_indices") or []) for record in latest_successes.values())
    print(
        f"[checkpoint:{reason}] completed={completed}/{total} "
        f"successful_span_count={len(latest_successes)} successful_token_count={token_count} "
        f"counts_path={counts_path}"
    )
    return {
        "successful_span_count": len(latest_successes),
        "successful_token_count": token_count,
    }


def print_dry_run(tasks: Sequence[SpanTask], output_dir: Path, span_path: Path, token_path: Path, counts_path: Path) -> None:
    print(f"output_dir={output_dir}")
    print(f"span_annotations_path={span_path}")
    print(f"token_annotations_path={token_path}")
    print(f"error_type_counts_path={counts_path}")
    print(f"span_tasks={len(tasks)}")
    print(f"bad_tokens_in_tasks={sum(len(task.token_indices) for task in tasks)}")
    for task in tasks[: min(3, len(tasks))]:
        print("------------------------------------------------------------")
        print(f"span_id={task.span_id}")
        print(f"sample_id={task.sample_id} sample_index={task.sample_index} error_index={task.error_index}")
        print(f"language_pair={task.language_pair}")
        print(f"error_text={task.error_text}")
        print(f"api_error_text={task.api_error_text}")
        print(f"token_indices={list(task.token_indices)}")
        print(f"token_texts={list(task.token_texts)}")
        print("prompt_preview=")
        print(task.prompt[:1000])


def process_input_path(
    input_path: Path,
    prompt_template: str,
    args: argparse.Namespace,
    *,
    api_key: str,
    multiple_inputs: bool,
    file_index: int,
    file_count: int,
) -> Dict[str, Any]:
    output_dir = output_dir_for(args, input_path, multiple_inputs=multiple_inputs)
    span_path = output_dir / "span_annotations.jsonl"
    token_path = output_dir / "token_annotations.jsonl"
    counts_path = output_dir / "error_type_counts.json"

    rows = load_dataset(input_path)
    tasks = build_span_tasks(
        rows,
        prompt_template,
        language_pair=args.lang_pair,
        input_stem=input_path.stem,
    )
    if args.max_items > 0:
        tasks_for_run = tasks[: args.max_items]
    else:
        tasks_for_run = list(tasks)

    existing_successes = latest_successful_records(span_path) if args.resume else {}
    pending_tasks = [task for task in tasks_for_run if task.span_id not in existing_successes]

    print("============================================================")
    print("[deepseek-span-annotate]")
    print(f"file={file_index}/{file_count}")
    print(f"input_path={input_path}")
    print(f"model={args.model}")
    print(f"base_url={args.base_url}")
    print(f"output_dir={output_dir}")
    print(f"all_span_tasks={len(tasks)} run_span_tasks={len(tasks_for_run)}")
    print(f"existing_successes={len(existing_successes)} pending_tasks={len(pending_tasks)}")
    print(f"num_workers={args.num_workers} max_retries={args.max_retries} thinking={args.thinking}")
    print(f"save_every={args.save_every}")
    print("============================================================")

    if args.dry_run:
        print_dry_run(tasks_for_run, output_dir, span_path, token_path, counts_path)
        return {
            "input_path": str(input_path),
            "output_dir": str(output_dir),
            "span_tasks": len(tasks),
            "run_span_tasks": len(tasks_for_run),
            "pending_tasks": len(pending_tasks),
            "dry_run": True,
        }

    interrupted = False
    completed_this_run = 0
    if pending_tasks:
        lock = Lock()
        progress = ProgressReporter(len(pending_tasks), enabled=args.progress)
        executor: Optional[ThreadPoolExecutor] = None
        try:
            if args.num_workers <= 1:
                for idx, task in enumerate(pending_tasks, start=1):
                    records = run_task_with_retries(task, args, api_key)
                    append_jsonl(span_path, records, lock=lock)
                    final_status = records[-1].get("parse_status", "unknown") if records else "unknown"
                    progress.update(str(final_status))
                    completed_this_run = idx
                    if args.verbose:
                        if args.progress:
                            print()
                        print(f"[{idx}/{len(pending_tasks)}] span_id={task.span_id} status={final_status}")
                    if args.save_every > 0 and idx % args.save_every == 0:
                        save_checkpoint(
                            tasks,
                            span_path,
                            token_path,
                            counts_path,
                            completed=idx,
                            total=len(pending_tasks),
                            reason="periodic",
                            progress_enabled=args.progress,
                        )
            else:
                executor = ThreadPoolExecutor(max_workers=args.num_workers)
                task_iter = iter(pending_tasks)
                future_map = {}
                for _ in range(min(args.num_workers, len(pending_tasks))):
                    task = next(task_iter)
                    future_map[executor.submit(run_task_with_retries, task, args, api_key)] = task

                while future_map:
                    done_futures, _ = wait(future_map, return_when=FIRST_COMPLETED)
                    for future in done_futures:
                        task = future_map[future]
                        del future_map[future]
                        records = future.result()
                        append_jsonl(span_path, records, lock=lock)
                        final_status = records[-1].get("parse_status", "unknown") if records else "unknown"
                        idx = completed_this_run + 1
                        progress.update(str(final_status))
                        completed_this_run = idx
                        if args.verbose:
                            if args.progress:
                                print()
                            print(f"[{idx}/{len(pending_tasks)}] span_id={task.span_id} status={final_status}")
                        if args.save_every > 0 and idx % args.save_every == 0:
                            save_checkpoint(
                                tasks,
                                span_path,
                                token_path,
                                counts_path,
                                completed=idx,
                                total=len(pending_tasks),
                                reason="periodic",
                                progress_enabled=args.progress,
                            )
                        try:
                            next_task = next(task_iter)
                        except StopIteration:
                            continue
                        future_map[executor.submit(run_task_with_retries, next_task, args, api_key)] = next_task
                executor.shutdown(wait=True)
                executor = None
            progress.render(final=True)
        except KeyboardInterrupt:
            interrupted = True
            if executor is not None:
                executor.shutdown(wait=False, cancel_futures=True)
            print("\n[interrupted] rebuilding token annotations and metrics from completed span annotations...")

    save_checkpoint(
        tasks,
        span_path,
        token_path,
        counts_path,
        completed=completed_this_run,
        total=len(pending_tasks),
        reason="final" if not interrupted else "interrupted",
        progress_enabled=False,
    )
    latest_successes = latest_successful_records(span_path)
    token_count = sum(len(record.get("token_indices") or []) for record in latest_successes.values())
    print(f"span_annotations_path={span_path}")
    print(f"token_annotations_path={token_path}")
    print(f"error_type_counts_path={counts_path}")
    print(f"successful_span_count={len(latest_successes)}")
    print(f"successful_token_count={token_count}")
    return {
        "input_path": str(input_path),
        "output_dir": str(output_dir),
        "span_annotations_path": str(span_path),
        "token_annotations_path": str(token_path),
        "error_type_counts_path": str(counts_path),
        "span_tasks": len(tasks),
        "run_span_tasks": len(tasks_for_run),
        "successful_span_count": len(latest_successes),
        "successful_token_count": token_count,
        "pending_tasks_at_start": len(pending_tasks),
        "interrupted": interrupted,
        "dry_run": False,
    }


def main() -> None:
    args = parse_args()
    prompt_path = Path(args.prompt_path).resolve() if args.prompt_path else default_prompt_path(args.lang_pair).resolve()
    input_paths = resolve_input_paths(args)
    prompt_template = prompt_path.read_text(encoding="utf-8")

    print("============================================================")
    print("[deepseek-span-annotate-batch]")
    print(f"lang_pair={args.lang_pair}")
    print(f"prompt_path={prompt_path}")
    print(f"input_file_count={len(input_paths)}")
    for path in input_paths:
        print(f"input_file={path}")
    print("============================================================")

    api_key = ""
    if not args.dry_run:
        api_key = os.environ.get(args.api_key_env, "").strip()
        if not api_key:
            raise RuntimeError(f"Missing API key. Set environment variable {args.api_key_env}.")

    summaries: List[Dict[str, Any]] = []
    multiple_inputs = len(input_paths) > 1
    for index, input_path in enumerate(input_paths, start=1):
        summary = process_input_path(
            input_path,
            prompt_template,
            args,
            api_key=api_key,
            multiple_inputs=multiple_inputs,
            file_index=index,
            file_count=len(input_paths),
        )
        summaries.append(summary)
        if summary.get("interrupted"):
            break

    if len(summaries) > 1:
        print("============================================================")
        print("[deepseek-span-annotate-batch-summary]")
        print(f"files={len(summaries)}")
        print(f"span_tasks={sum(int(item.get('span_tasks', 0) or 0) for item in summaries)}")
        print(f"run_span_tasks={sum(int(item.get('run_span_tasks', 0) or 0) for item in summaries)}")
        print(f"successful_span_count={sum(int(item.get('successful_span_count', 0) or 0) for item in summaries)}")
        print(f"successful_token_count={sum(int(item.get('successful_token_count', 0) or 0) for item in summaries)}")
        print("============================================================")


if __name__ == "__main__":
    main()
