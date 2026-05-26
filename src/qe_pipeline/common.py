from __future__ import annotations

import hashlib
import json
import os
import re
import unicodedata
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence

from .constants import SAMPLE_ID_KEYS


def str2bool(value: Any) -> bool:
    return str(value).strip().lower() in {"1", "true", "t", "yes", "y"}


def utcnow_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def collapse_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", text or "").strip())


def unique_keep_order(values: Sequence[str]) -> List[str]:
    seen = set()
    out: List[str] = []
    for value in values:
        key = str(value).strip()
        if not key or key in seen:
            continue
        seen.add(key)
        out.append(key)
    return out


def ensure_parent_dir(path: str) -> None:
    folder = os.path.dirname(os.path.abspath(path))
    if folder and not os.path.exists(folder):
        os.makedirs(folder, exist_ok=True)


def derive_checkpoint_path(output_path: str) -> str:
    if output_path.endswith(".jsonl"):
        return output_path[:-6] + ".checkpoint.jsonl"
    if output_path.endswith(".json"):
        return output_path[:-5] + ".checkpoint.jsonl"
    return output_path + ".checkpoint.jsonl"


def derive_trace_path(output_path: str) -> str:
    if output_path.endswith(".jsonl"):
        return output_path[:-6] + ".trace.jsonl"
    if output_path.endswith(".json"):
        return output_path[:-5] + ".trace.jsonl"
    return output_path + ".trace.jsonl"


def derive_state_path(output_path: str) -> str:
    if output_path.endswith(".jsonl"):
        return output_path[:-6] + ".state.json"
    if output_path.endswith(".json"):
        return output_path[:-5] + ".state.json"
    return output_path + ".state.json"


def derive_metrics_path(output_path: str) -> str:
    if output_path.endswith(".jsonl"):
        return output_path[:-6] + ".metrics.json"
    if output_path.endswith(".json"):
        return output_path[:-5] + ".metrics.json"
    return output_path + ".metrics.json"


def derive_advanced_batch_state_path(output_path: str) -> str:
    if output_path.endswith(".jsonl"):
        return output_path[:-6] + ".advanced_batch_state.json"
    if output_path.endswith(".json"):
        return output_path[:-5] + ".advanced_batch_state.json"
    return output_path + ".advanced_batch_state.json"


def derive_advanced_batch_input_path(output_path: str) -> str:
    if output_path.endswith(".jsonl"):
        return output_path[:-6] + ".advanced_batch_input.jsonl"
    if output_path.endswith(".json"):
        return output_path[:-5] + ".advanced_batch_input.jsonl"
    return output_path + ".advanced_batch_input.jsonl"


def derive_advanced_batch_output_path(output_path: str) -> str:
    if output_path.endswith(".jsonl"):
        return output_path[:-6] + ".advanced_batch_output.jsonl"
    if output_path.endswith(".json"):
        return output_path[:-5] + ".advanced_batch_output.jsonl"
    return output_path + ".advanced_batch_output.jsonl"


def derive_advanced_batch_error_path(output_path: str) -> str:
    if output_path.endswith(".jsonl"):
        return output_path[:-6] + ".advanced_batch_error.jsonl"
    if output_path.endswith(".json"):
        return output_path[:-5] + ".advanced_batch_error.jsonl"
    return output_path + ".advanced_batch_error.jsonl"


def sha1_text(text: str) -> str:
    return hashlib.sha1((text or "").encode("utf-8")).hexdigest()


def load_input_data(input_path: str) -> List[Dict[str, Any]]:
    with open(input_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"Input file must be a JSON list: {input_path}")
    return data


def get_sample_id(sample: Dict[str, Any], index: int) -> str:
    for key in SAMPLE_ID_KEYS:
        value = sample.get(key)
        if value is not None and str(value).strip():
            return str(value)
    return f"idx_{index}"


def get_result_id(obj: Dict[str, Any], line_index: int) -> str:
    sample_id = obj.get("sample_id")
    if sample_id is not None and str(sample_id).strip():
        return str(sample_id)

    sample_index = obj.get("sample_index")
    if sample_index is not None and str(sample_index).strip():
        return f"idx_{sample_index}"

    for key in SAMPLE_ID_KEYS:
        value = obj.get(key)
        if value is not None and str(value).strip():
            return str(value)

    return f"line_{line_index}"


def load_jsonl_rows(path: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line_idx, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if not isinstance(obj, dict):
                raise ValueError(f"Line {line_idx} is not a JSON object: {path}")
            rows.append(obj)
    return rows


def load_latest_jsonl_map(paths: Sequence[str]) -> Dict[str, Dict[str, Any]]:
    latest: Dict[str, Dict[str, Any]] = {}
    for path in paths:
        if not path or not os.path.exists(path):
            continue
        with open(path, "r", encoding="utf-8") as f:
            for line_idx, line in enumerate(f):
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(obj, dict):
                    continue
                sid = get_result_id(obj, line_idx)
                latest[sid] = obj
    return latest


def merge_sample_with_existing(
    sample: Dict[str, Any],
    existing: Dict[str, Any],
    sample_id: str,
    sample_index: int,
) -> Dict[str, Any]:
    merged = dict(sample)
    for key, value in existing.items():
        if key in {"src", "mt", "tags", "mt_tok"}:
            continue
        merged[key] = value
    merged["sample_id"] = sample_id
    merged["sample_index"] = sample_index
    return merged


def save_jsonl(path: str, rows: Sequence[Dict[str, Any]]) -> None:
    ensure_parent_dir(path)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def append_jsonl(path: str, rows: Sequence[Dict[str, Any]]) -> None:
    if not rows:
        return
    ensure_parent_dir(path)
    with open(path, "a", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def save_json(path: str, payload: Dict[str, Any]) -> None:
    ensure_parent_dir(path)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def load_json_if_exists(path: str) -> Optional[Dict[str, Any]]:
    if not path or not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        if isinstance(payload, dict):
            return payload
    except Exception:
        return None
    return None
