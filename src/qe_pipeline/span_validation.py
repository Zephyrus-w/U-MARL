from __future__ import annotations

import re
from typing import Any, Dict, List, Sequence, Tuple

from build_direct_aggregator_metrics import _build_pred_token_labels

from .common import collapse_whitespace, unique_keep_order


PRIMARY_PLACEHOLDER_PARSE_ERROR = "PRIMARY_PLACEHOLDER_MT_SPAN"
PRIMARY_UNALIGNED_MT_SPAN_PARSE_ERROR = "PRIMARY_MT_SPAN_NOT_ALIGNED"

PLACEHOLDER_EXACT = {
    "...",
    "span",
    "left_word",
    "right_word",
    "source word",
    "target word",
    "english word from source",
    "marathi word/phrase",
    "marathi word/phrase in mt",
    "corresponding mt word/phrase",
    "corresponding marathi word/phrase",
    "corresponding marathi word/phrase in mt",
}

PLACEHOLDER_RE = re.compile(
    r"\b(?:corresponding\s+)?(?:marathi|mt|target)\s+word(?:/phrase)?(?:\s+in\s+mt)?\b",
    re.IGNORECASE,
)


def get_row_mt_tokens(row: Dict[str, Any]) -> List[str]:
    raw_tokens = row.get("mt_tok_list")
    if raw_tokens is None:
        raw_tokens = row.get("mt_tok") or []
    if isinstance(raw_tokens, str):
        return raw_tokens.split()
    if isinstance(raw_tokens, list):
        return [str(token) for token in raw_tokens]
    return []


def span_is_placeholder(span: str) -> bool:
    text = collapse_whitespace(str(span or ""))
    lowered = text.lower()
    if not lowered:
        return False
    if lowered in PLACEHOLDER_EXACT:
        return True
    if "..." in lowered:
        return True
    if PLACEHOLDER_RE.search(lowered):
        return True
    return False


def span_aligns_to_mt_token(row: Dict[str, Any], span: str) -> bool:
    text = collapse_whitespace(str(span or ""))
    if not text:
        return False
    mt = str(row.get("mt", "") or row.get("tgt_mr", "") or "")
    tokens = get_row_mt_tokens(row)
    if not tokens:
        return False
    return any(_build_pred_token_labels(mt, tokens, [text]))


def iter_primary_mt_spans(agent_output: Dict[str, Any]) -> List[Tuple[str, str]]:
    spans: List[Tuple[str, str]] = []
    for item_kind in ("sure_items", "unsure_items"):
        items = agent_output.get(item_kind) or []
        if not isinstance(items, list):
            continue
        for item_index, item in enumerate(items):
            if not isinstance(item, dict):
                continue
            for key in ("error_mt", "error", "direct_span"):
                value = collapse_whitespace(str(item.get(key, "") or ""))
                if value:
                    spans.append((f"{item_kind}[{item_index}].{key}", value))

    sure_spans = agent_output.get("sure_mt_spans") or []
    if isinstance(sure_spans, list):
        for span_index, span in enumerate(sure_spans):
            value = collapse_whitespace(str(span or ""))
            if value:
                spans.append((f"sure_mt_spans[{span_index}]", value))
    return spans


def validate_primary_agent_mt_spans(row: Dict[str, Any], agent_output: Dict[str, Any]) -> List[Dict[str, str]]:
    errors: List[Dict[str, str]] = []
    if not bool((agent_output or {}).get("is_valid")):
        return errors

    for source, span in iter_primary_mt_spans(agent_output):
        if span_is_placeholder(span):
            errors.append(
                {
                    "parse_error": PRIMARY_PLACEHOLDER_PARSE_ERROR,
                    "source": source,
                    "span": span,
                }
            )
        elif not span_aligns_to_mt_token(row, span):
            errors.append(
                {
                    "parse_error": PRIMARY_UNALIGNED_MT_SPAN_PARSE_ERROR,
                    "source": source,
                    "span": span,
                }
            )
    return errors


def invalidate_agent_output_for_span_errors(
    agent_output: Dict[str, Any],
    span_errors: Sequence[Dict[str, str]],
    *,
    force_final_attempt: bool = False,
) -> bool:
    if not span_errors:
        return False

    parse_errors = list(agent_output.get("parse_errors") or [])
    parse_errors.extend(str(error.get("parse_error", "") or "") for error in span_errors)
    agent_output["parse_errors"] = unique_keep_order(parse_errors)
    agent_output["span_grounding_errors"] = [dict(error) for error in span_errors]
    agent_output["is_valid"] = False
    agent_output["sure_items"] = []
    agent_output["unsure_items"] = []
    agent_output["sure_mt_spans"] = []
    agent_output["validated_lines"] = []
    agent_output["has_unsure"] = False

    if force_final_attempt:
        try:
            max_attempt_count = int(agent_output.get("max_attempt_count", 3))
        except Exception:
            max_attempt_count = 3
        try:
            attempt_count = int(agent_output.get("attempt_count", 0))
        except Exception:
            attempt_count = 0
        agent_output["attempt_count"] = max(attempt_count, max_attempt_count, 3)
    return True


def enforce_primary_span_grounding(
    row: Dict[str, Any],
    *,
    force_final_attempt: bool = False,
) -> List[str]:
    changed_agents: List[str] = []
    agent_outputs = ((row.get("primary") or {}).get("agent_outputs") or {})
    if not isinstance(agent_outputs, dict):
        return changed_agents

    for agent_id, agent_output in agent_outputs.items():
        if not isinstance(agent_output, dict):
            continue
        span_errors = validate_primary_agent_mt_spans(row, agent_output)
        if invalidate_agent_output_for_span_errors(
            agent_output,
            span_errors,
            force_final_attempt=force_final_attempt,
        ):
            changed_agents.append(str(agent_id))
    return changed_agents
