from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Dict, Sequence

from openai import OpenAI

from .advanced_api import AdvancedAPIConfig, normalize_chat_content
from .common import ensure_parent_dir, load_json_if_exists, save_json, sha1_text, utcnow_iso


ACTIVE_BATCH_STATUSES = {"prepared", "uploaded", "validating", "in_progress", "finalizing", "cancelling"}
TERMINAL_BATCH_STATUSES = {"completed", "failed", "expired", "cancelled"}


def _json_dumps_compact(payload: Dict[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _build_batch_request_rows(
    config: AdvancedAPIConfig,
    request_entries: Sequence[Dict[str, str]],
) -> Sequence[Dict[str, Any]]:
    request_rows = []
    for entry in request_entries:
        request_rows.append(
            {
                "custom_id": str(entry["custom_id"]),
                "method": "POST",
                "url": config.batch_endpoint or "/v1/chat/completions",
                "body": {
                    "model": config.model_name,
                    "messages": [
                        {
                            "role": "system",
                            "content": config.system_prompt or "You are a helpful assistant.",
                        },
                        {
                            "role": "user",
                            "content": str(entry.get("prompt", "") or ""),
                        },
                    ],
                },
            }
        )
    return request_rows


def _compute_request_signature(request_rows: Sequence[Dict[str, Any]]) -> str:
    payload_lines = [_json_dumps_compact(row) for row in request_rows]
    return sha1_text("\n".join(payload_lines))


def _save_batch_request_jsonl(path: str, request_rows: Sequence[Dict[str, Any]]) -> str:
    payload_lines = [_json_dumps_compact(row) for row in request_rows]
    request_signature = sha1_text("\n".join(payload_lines))
    ensure_parent_dir(path)
    with open(path, "w", encoding="utf-8") as f:
        for line in payload_lines:
            f.write(line + "\n")
    return request_signature


def _extract_batch_payload(batch_obj: Any) -> Dict[str, Any]:
    if hasattr(batch_obj, "model_dump"):
        payload = batch_obj.model_dump()
        if isinstance(payload, dict):
            return payload
    if isinstance(batch_obj, dict):
        return dict(batch_obj)
    payload = {}
    for key in (
        "id",
        "status",
        "input_file_id",
        "output_file_id",
        "error_file_id",
        "endpoint",
        "completion_window",
        "created_at",
        "in_progress_at",
        "finalizing_at",
        "completed_at",
        "failed_at",
        "expired_at",
        "cancelled_at",
        "request_counts",
        "errors",
    ):
        if hasattr(batch_obj, key):
            payload[key] = getattr(batch_obj, key)
    return payload


def _save_state(batch_state_path: str, state: Dict[str, Any]) -> None:
    state["updated_at"] = utcnow_iso()
    save_json(batch_state_path, state)


def _create_fresh_state(
    batch_state_path: str,
    batch_input_path: str,
    batch_output_path: str,
    batch_error_path: str,
    request_signature: str,
    request_count: int,
) -> Dict[str, Any]:
    state = {
        "status": "prepared",
        "request_signature": request_signature,
        "request_count": int(request_count),
        "input_jsonl_path": batch_input_path,
        "output_jsonl_path": batch_output_path,
        "error_jsonl_path": batch_error_path,
        "input_file_id": "",
        "batch_id": "",
        "output_file_id": "",
        "error_file_id": "",
        "poll_count": 0,
        "submitted_at": "",
        "completed_at": "",
        "consumed_at": "",
        "created_at": utcnow_iso(),
        "updated_at": utcnow_iso(),
        "batch_payload": {},
    }
    _save_state(batch_state_path, state)
    return state


def _load_or_prepare_state(
    *,
    batch_state_path: str,
    batch_input_path: str,
    batch_output_path: str,
    batch_error_path: str,
    request_signature: str,
    request_count: int,
) -> Dict[str, Any]:
    existing = load_json_if_exists(batch_state_path) or {}
    if existing and not str(existing.get("consumed_at", "") or ""):
        old_signature = str(existing.get("request_signature", "") or "")
        if old_signature and old_signature != request_signature:
            raise RuntimeError(
                "Found an unconsumed advanced batch state for a different pending-item set. "
                f"state_path={batch_state_path} old_signature={old_signature} new_signature={request_signature}. "
                "Please finish/consume the old batch or remove that state file before submitting a new one."
            )
        return existing
    return _create_fresh_state(
        batch_state_path=batch_state_path,
        batch_input_path=batch_input_path,
        batch_output_path=batch_output_path,
        batch_error_path=batch_error_path,
        request_signature=request_signature,
        request_count=request_count,
    )


def _upload_batch_input_if_needed(
    *,
    client: OpenAI,
    batch_state_path: str,
    batch_input_path: str,
    state: Dict[str, Any],
) -> Dict[str, Any]:
    if str(state.get("input_file_id", "") or ""):
        return state
    file_object = client.files.create(file=Path(batch_input_path), purpose="batch")
    state["input_file_id"] = str(getattr(file_object, "id", "") or "")
    state["status"] = "uploaded"
    _save_state(batch_state_path, state)
    return state


def _create_batch_job_if_needed(
    *,
    client: OpenAI,
    config: AdvancedAPIConfig,
    batch_state_path: str,
    state: Dict[str, Any],
) -> Dict[str, Any]:
    if str(state.get("batch_id", "") or ""):
        return state
    batch_obj = client.batches.create(
        input_file_id=str(state["input_file_id"]),
        endpoint=config.batch_endpoint or "/v1/chat/completions",
        completion_window=config.batch_completion_window or "24h",
        metadata={
            "ds_name": "multi-agent-qe-advanced",
            "ds_description": "Advanced LLM resolution for pending QE unsure items",
        },
    )
    payload = _extract_batch_payload(batch_obj)
    state["batch_id"] = str(payload.get("id", "") or "")
    state["status"] = str(payload.get("status", "") or "validating")
    state["output_file_id"] = str(payload.get("output_file_id", "") or state.get("output_file_id", "") or "")
    state["error_file_id"] = str(payload.get("error_file_id", "") or state.get("error_file_id", "") or "")
    state["submitted_at"] = state.get("submitted_at") or utcnow_iso()
    state["batch_payload"] = payload
    _save_state(batch_state_path, state)
    return state


def _refresh_batch_status_once(
    *,
    client: OpenAI,
    batch_state_path: str,
    state: Dict[str, Any],
) -> Dict[str, Any]:
    batch_obj = client.batches.retrieve(str(state["batch_id"]))
    payload = _extract_batch_payload(batch_obj)
    state["batch_payload"] = payload
    state["status"] = str(payload.get("status", "") or state.get("status", "") or "")
    state["output_file_id"] = str(payload.get("output_file_id", "") or state.get("output_file_id", "") or "")
    state["error_file_id"] = str(payload.get("error_file_id", "") or state.get("error_file_id", "") or "")
    state["poll_count"] = int(state.get("poll_count", 0) or 0) + 1
    if state["status"] in TERMINAL_BATCH_STATUSES:
        state["completed_at"] = state.get("completed_at") or utcnow_iso()
    _save_state(batch_state_path, state)
    return state


def _poll_until_terminal(
    *,
    client: OpenAI,
    config: AdvancedAPIConfig,
    batch_state_path: str,
    state: Dict[str, Any],
) -> Dict[str, Any]:
    started = time.perf_counter()
    while str(state.get("status", "") or "") in ACTIVE_BATCH_STATUSES:
        state = _refresh_batch_status_once(client=client, batch_state_path=batch_state_path, state=state)
        status = str(state.get("status", "") or "")
        print(
            f"[advanced-batch] batch_id={state.get('batch_id')} status={status} "
            f"poll_count={state.get('poll_count')} request_count={state.get('request_count')}"
        )
        if status in TERMINAL_BATCH_STATUSES:
            break
        if time.perf_counter() - started >= float(config.batch_max_wait_sec):
            print(
                f"[advanced-batch] batch_id={state.get('batch_id')} still {status}; "
                f"stop polling after {config.batch_max_wait_sec}s and resume next run."
            )
            break
        time.sleep(max(1, int(config.batch_poll_interval_sec)))
    return state


def _download_file_content(client: OpenAI, file_id: str, output_path: str) -> None:
    if not file_id:
        return
    if output_path and os.path.exists(output_path) and os.path.getsize(output_path) > 0:
        return
    ensure_parent_dir(output_path)
    content_obj = client.files.content(file_id)
    with open(output_path, "wb") as f:
        f.write(content_obj.content)


def _download_outputs_if_ready(
    *,
    client: OpenAI,
    batch_state_path: str,
    state: Dict[str, Any],
) -> Dict[str, Any]:
    status = str(state.get("status", "") or "")
    if status not in TERMINAL_BATCH_STATUSES:
        return state
    _download_file_content(
        client=client,
        file_id=str(state.get("output_file_id", "") or ""),
        output_path=str(state.get("output_jsonl_path", "") or ""),
    )
    _download_file_content(
        client=client,
        file_id=str(state.get("error_file_id", "") or ""),
        output_path=str(state.get("error_jsonl_path", "") or ""),
    )
    _save_state(batch_state_path, state)
    return state


def _parse_result_line(obj: Dict[str, Any]) -> Dict[str, Any]:
    response_obj = obj.get("response") or {}
    body = response_obj.get("body") or {}
    choices = body.get("choices") or []
    message = (choices[0] or {}).get("message") or {} if choices else {}
    error_obj = obj.get("error")
    if isinstance(error_obj, dict):
        error_message = _json_dumps_compact(error_obj)
    else:
        error_message = str(error_obj or "")
    return {
        "custom_id": str(obj.get("custom_id", "") or ""),
        "raw_response": normalize_chat_content(message.get("content")),
        "error_message": error_message,
        "status_code": response_obj.get("status_code"),
        "request_id": response_obj.get("request_id"),
        "usage": body.get("usage") or {},
    }


def load_batch_response_map(state: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    response_map: Dict[str, Dict[str, Any]] = {}
    for path in (
        str(state.get("output_jsonl_path", "") or ""),
        str(state.get("error_jsonl_path", "") or ""),
    ):
        if not path or not os.path.exists(path):
            continue
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                if not isinstance(obj, dict):
                    continue
                parsed = _parse_result_line(obj)
                custom_id = str(parsed.get("custom_id", "") or "")
                if custom_id:
                    response_map[custom_id] = parsed
    return response_map


def mark_batch_state_consumed(batch_state_path: str, state: Dict[str, Any]) -> Dict[str, Any]:
    state["consumed_at"] = utcnow_iso()
    _save_state(batch_state_path, state)
    return state


def run_or_resume_batch_job(
    *,
    client: OpenAI,
    config: AdvancedAPIConfig,
    batch_state_path: str,
    batch_input_path: str,
    batch_output_path: str,
    batch_error_path: str,
    request_entries: Sequence[Dict[str, str]],
) -> Dict[str, Any]:
    if str(config.api_style or "") != "chat_completions":
        raise ValueError(
            "Advanced Batch API currently supports api_style='chat_completions' only, "
            f"got {config.api_style!r}."
        )
    if len(request_entries) > int(config.batch_max_requests):
        raise ValueError(
            f"Pending advanced requests={len(request_entries)} exceeds batch_max_requests={config.batch_max_requests}. "
            "Please split the job or increase --advanced_batch_max_requests if your service quota allows it."
        )

    request_rows = _build_batch_request_rows(config=config, request_entries=request_entries)
    request_signature = _compute_request_signature(request_rows)

    state = _load_or_prepare_state(
        batch_state_path=batch_state_path,
        batch_input_path=batch_input_path,
        batch_output_path=batch_output_path,
        batch_error_path=batch_error_path,
        request_signature=request_signature,
        request_count=len(request_rows),
    )
    if not str(state.get("input_file_id", "") or ""):
        _save_batch_request_jsonl(batch_input_path, request_rows)
    elif not os.path.exists(batch_input_path):
        _save_batch_request_jsonl(batch_input_path, request_rows)
    state["input_jsonl_path"] = batch_input_path
    state["output_jsonl_path"] = batch_output_path
    state["error_jsonl_path"] = batch_error_path
    _save_state(batch_state_path, state)

    state = _upload_batch_input_if_needed(
        client=client,
        batch_state_path=batch_state_path,
        batch_input_path=batch_input_path,
        state=state,
    )
    state = _create_batch_job_if_needed(
        client=client,
        config=config,
        batch_state_path=batch_state_path,
        state=state,
    )
    state = _poll_until_terminal(
        client=client,
        config=config,
        batch_state_path=batch_state_path,
        state=state,
    )
    state = _download_outputs_if_ready(
        client=client,
        batch_state_path=batch_state_path,
        state=state,
    )
    state["response_map"] = load_batch_response_map(state)
    return state
