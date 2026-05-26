from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .common import collapse_whitespace, unique_keep_order
from .constants import AGENT_SPEC_BY_ID


JSON_FENCE_PATTERN = re.compile(r"^\s*```(?:json)?\s*|\s*```\s*$", re.IGNORECASE | re.DOTALL)
TAG_PATTERN_CACHE: Dict[str, re.Pattern] = {}

STRICT_QUERYLESS_RE = re.compile(
    r"^\s*<evidence_useful>\s*(YES|NO)\s*</evidence_useful>\s*"
    r"<decision>\s*(RESOLVED_KEEP|RESOLVED_DROP|NEED_LLM_QUERY)\s*</decision>\s*$",
    re.DOTALL,
)
VALID_EVIDENCE_VALUES = ("YES", "NO")
VALID_QUERYLESS_DECISIONS = ("RESOLVED_KEEP", "RESOLVED_DROP", "NEED_LLM_QUERY")

STRICT_ADVANCED_DECISION_RE = re.compile(r"^\s*(RESOLVED_KEEP|RESOLVED_DROP)\s*$", re.IGNORECASE)
ADVANCED_DECISION_SEARCH_RE = re.compile(r"\b(RESOLVED_KEEP|RESOLVED_DROP)\b", re.IGNORECASE)
INSTRUCT_NO_REASON_PROFILES = {"instruct", "instruct_no_reason", "no_reason"}


def _uses_instruct_no_reason_profile(parser_profile: str) -> bool:
    return str(parser_profile or "").strip().lower() in INSTRUCT_NO_REASON_PROFILES


def _compile_tag_pattern(tag: str) -> re.Pattern:
    cached = TAG_PATTERN_CACHE.get(tag)
    if cached is not None:
        return cached
    pattern = re.compile(rf"<{tag}>\s*(.*?)\s*</{tag}>", re.IGNORECASE | re.DOTALL)
    TAG_PATTERN_CACHE[tag] = pattern
    return pattern


def _find_tag_content(text: str, tag: str) -> Optional[str]:
    pattern = _compile_tag_pattern(tag)
    m = pattern.search(text or "")
    if not m:
        return None
    return collapse_whitespace(m.group(1))


def _find_tag_content_loose(text: str, tag: str) -> Optional[str]:
    exact = _find_tag_content(text, tag)
    if exact is not None:
        return exact
    open_pat = re.compile(rf"<{tag}>\s*", re.IGNORECASE)
    open_m = open_pat.search(text or "")
    if not open_m:
        return None
    rest = (text or "")[open_m.end() :]
    close_pat = re.compile(rf"</{tag}>", re.IGNORECASE)
    close_m = close_pat.search(rest)
    content = rest[: close_m.start()] if close_m else rest
    content = collapse_whitespace(content)
    return content or None


def extract_final_answer(raw_text: str, thinking: str) -> Tuple[str, bool, List[str]]:
    text = (raw_text or "").strip()
    errors: List[str] = []
    thinking_enabled = str(thinking).strip().lower() in {"yes", "true", "1"}

    if not text:
        errors.append("EMPTY_RESPONSE")
        if thinking_enabled:
            errors.append("MISSING_THINK_TAG")
        return "", False, errors

    if thinking_enabled:
        if "</think>" not in text:
            errors.append("MISSING_THINK_TAG")
            return text, False, errors
        tail = text.rsplit("</think>", 1)[-1].strip()
        if not tail:
            errors.append("NO_CONTENT_AFTER_THINK")
            return "", True, errors
        return tail, True, errors

    if "</think>" in text:
        tail = text.rsplit("</think>", 1)[-1].strip()
    else:
        tail = text
    if not tail:
        errors.append("EMPTY_RESPONSE")
    return tail, ("</think>" in text), errors


def _normalize_omission_marker(text: str, target: str) -> str:
    if not text:
        return ""
    out = re.sub(
        r"<\s*/?\s*(?:oms|omission|missing|gap)\s*>",
        target,
        text,
        flags=re.IGNORECASE,
    )
    out = re.sub(
        r"\[\s*(?:oms|omission|omitted|missing(?:\s+content)?|gap|insert(?:ion)?|blank|缺失|遗漏|省略)\s*\]",
        target,
        out,
        flags=re.IGNORECASE,
    )
    if target not in out:
        bracket_markers = list(re.finditer(r"\[[^\[\]\n]{1,80}\]", out))
        if len(bracket_markers) == 1:
            marker = bracket_markers[0]
            out = out[: marker.start()] + target + out[marker.end() :]
    return collapse_whitespace(out)


OMISSION_JUDGEMENT_LINE_RE = re.compile(r"^\s*(?:[-*]\s*)?Missing\s+content\s*:\s*(YES|NO)\b", re.IGNORECASE)


def _find_omission_judgement(text: str) -> Optional[str]:
    stripped_text = (text or "").strip()
    if re.fullmatch(
        r"<miss>\s*(?:no|none|nothing|no\s+missing\s+content|no\s+omission)\s*</miss>",
        stripped_text,
        flags=re.IGNORECASE,
    ):
        return "NO"

    for line in stripped_text.splitlines():
        first_line = collapse_whitespace(line).strip("`'\"“”‘’")
        if not first_line:
            continue
        line_match = OMISSION_JUDGEMENT_LINE_RE.search(first_line)
        if line_match:
            return line_match.group(1).upper()
        bare_match = re.fullmatch(
            r"(?:Missing\s+content\s*:\s*)?(YES|NO)[.!]?",
            first_line,
            flags=re.IGNORECASE,
        )
        if bare_match:
            return bare_match.group(1).upper()
        if re.fullmatch(
            r"(?:No\s+)?(?:missing\s+content|omission)(?:\s+found)?[.!]?",
            first_line,
            flags=re.IGNORECASE,
        ):
            return "NO"
        return None
    return None


def _extract_direct_span_from_local(local_text: str) -> Optional[str]:
    def normalize_anchor_token(token: str) -> Optional[str]:
        candidate = collapse_whitespace(token)
        if not candidate:
            return None
        if candidate.upper() == "<EOS>":
            return "<EOS>"
        candidate = candidate.strip("`'\"“”‘’.,;:!?()[]{}<>")
        if not candidate:
            return None
        if candidate.upper() == "EOS":
            return "<EOS>"
        return candidate

    def pick_first_anchor(text: str) -> Optional[str]:
        for token in collapse_whitespace(text).split():
            anchor = normalize_anchor_token(token)
            if anchor:
                return anchor
        return None

    def pick_last_anchor(text: str) -> Optional[str]:
        tokens = collapse_whitespace(text).split()
        for token in reversed(tokens):
            anchor = normalize_anchor_token(token)
            if anchor:
                return anchor
        return None

    normalized = _normalize_omission_marker(local_text, "[OMS]")
    if "[OMS]" in normalized:
        left, right = normalized.split("[OMS]", 1)
        right = collapse_whitespace(right)
        if right:
            right_word = pick_first_anchor(right)
            if right_word:
                return right_word

        left = collapse_whitespace(left)
        if left:
            left_word = pick_last_anchor(left)
            if left_word:
                return left_word
        return None

    return None


@dataclass
class AgentParseResult:
    agent_id: str
    role_name: str
    raw_response: str
    final_response: str
    has_think_tag: bool
    is_valid: bool
    parse_errors: List[str]
    sure_items: List[Dict[str, Any]]
    unsure_items: List[Dict[str, Any]]
    sure_mt_spans: List[str]
    validated_lines: List[str]
    has_unsure: bool


@dataclass
class FilterParseResult:
    raw_response: str
    final_response: str
    has_think_tag: bool
    is_valid: bool
    parse_errors: List[str]
    decision: str


@dataclass
class QuerylessParseResult:
    raw_response: str
    final_response: str
    has_think_tag: bool
    is_valid: bool
    parse_tier: str
    parse_errors: List[str]
    strict_xml_valid: bool
    strict_xml_errors: List[str]
    tolerant_valid: bool
    tolerant_errors: List[str]
    evidence_useful: str
    decision: str


@dataclass
class AdvancedParseResult:
    raw_response: str
    final_response: str
    is_valid: bool
    strict_valid: bool
    parse_mode: str
    parse_errors: List[str]
    decision: str


def parse_omission_response(
    agent_id: str,
    role_name: str,
    raw_response: str,
    thinking: str,
    parser_profile: str = "default",
) -> AgentParseResult:
    final_text, has_think_tag, think_errors = extract_final_answer(raw_response, thinking)
    errors = list(think_errors)
    sure_items: List[Dict[str, Any]] = []
    sure_spans: List[str] = []
    validated_lines: List[str] = []

    if not final_text and think_errors:
        return AgentParseResult(
            agent_id=agent_id,
            role_name=role_name,
            raw_response=raw_response,
            final_response=final_text,
            has_think_tag=has_think_tag,
            is_valid=False,
            parse_errors=unique_keep_order(errors),
            sure_items=[],
            unsure_items=[],
            sure_mt_spans=[],
            validated_lines=[],
            has_unsure=False,
        )

    judgement = _find_omission_judgement(final_text)

    pair_pattern = re.compile(
        r"<miss>\s*(?P<miss>.*?)\s*</miss>\s*"
        r"<(?P<tag>local|structural)>\s*"
        r"(?P<body>.*?)\s*</(?P=tag)>",
        re.IGNORECASE | re.DOTALL,
    )

    for match in pair_pattern.finditer(final_text):
        miss_text = collapse_whitespace(match.group("miss"))
        tag_name = str(match.group("tag") or "").lower()
        body_text = match.group("body") or ""

        if tag_name == "local":
            local_raw = collapse_whitespace(body_text)
            local_for_validated = _normalize_omission_marker(local_raw, "[OMS]")
            direct_span = _extract_direct_span_from_local(local_raw)
            if direct_span is None:
                errors.append("LOCAL_OMISSION_FORMAT_ERROR")
            else:
                sure_spans.append(direct_span)
            sure_items.append({"type": "local", "miss": miss_text, "local": local_raw, "direct_span": direct_span})
            validated_lines.append(f"<miss>{miss_text}</miss><local>{local_for_validated}</local>")
        else:
            structural_raw = collapse_whitespace(body_text)
            if not structural_raw:
                errors.append("STRUCTURAL_OMISSION_EMPTY_SPAN")
                continue
            sure_items.append({"type": "structural", "miss": miss_text, "structural": structural_raw})
            sure_spans.append(structural_raw)
            validated_lines.append(f"<miss>{miss_text}</miss><structural>{structural_raw}</structural>")

    inferred_yes = judgement is None and bool(sure_items)
    judged_yes = judgement == "YES" or inferred_yes
    judged_no = judgement == "NO"

    if judgement is None and not inferred_yes:
        errors.append("MISSING_JUDGEMENT")
    if judged_yes and not sure_items:
        errors.append("NO_ERROR_ITEMS_FOUND")
    if judged_no and sure_items:
        errors.append("EXTRA_ITEMS_WHEN_NO")

    return AgentParseResult(
        agent_id=agent_id,
        role_name=role_name,
        raw_response=raw_response,
        final_response=final_text,
        has_think_tag=has_think_tag,
        is_valid=len(errors) == 0,
        parse_errors=unique_keep_order(errors),
        sure_items=sure_items,
        unsure_items=[],
        sure_mt_spans=unique_keep_order(sure_spans),
        validated_lines=validated_lines,
        has_unsure=False,
    )


def parse_grammatical_response(agent_id: str, role_name: str, raw_response: str, thinking: str) -> AgentParseResult:
    final_text, has_think_tag, think_errors = extract_final_answer(raw_response, thinking)
    errors = list(think_errors)
    sure_items: List[Dict[str, Any]] = []
    sure_spans: List[str] = []
    validated_lines: List[str] = []

    if not final_text and think_errors:
        return AgentParseResult(
            agent_id=agent_id,
            role_name=role_name,
            raw_response=raw_response,
            final_response=final_text,
            has_think_tag=has_think_tag,
            is_valid=False,
            parse_errors=unique_keep_order(errors),
            sure_items=[],
            unsure_items=[],
            sure_mt_spans=[],
            validated_lines=[],
            has_unsure=False,
        )

    judgement = re.search(r"Grammatical\s+error\s*:\s*(YES|NO)", final_text, re.IGNORECASE)
    judged_yes = bool(judgement and judgement.group(1).upper() == "YES")
    if not judgement:
        errors.append("MISSING_JUDGEMENT")

    item_pattern = re.compile(r"<error>\s*(.*?)\s*</error>", re.IGNORECASE | re.DOTALL)
    for match in item_pattern.finditer(final_text):
        err_span = collapse_whitespace(match.group(1))
        if not err_span:
            continue
        sure_items.append({"error": err_span})
        sure_spans.append(err_span)
        validated_lines.append(f"<error>{err_span}</error>")

    if judged_yes and not sure_items:
        errors.append("NO_ERROR_ITEMS_FOUND")
    if judgement and (not judged_yes) and sure_items:
        errors.append("EXTRA_ITEMS_WHEN_NO")

    return AgentParseResult(
        agent_id=agent_id,
        role_name=role_name,
        raw_response=raw_response,
        final_response=final_text,
        has_think_tag=has_think_tag,
        is_valid=len(errors) == 0,
        parse_errors=unique_keep_order(errors),
        sure_items=sure_items,
        unsure_items=[],
        sure_mt_spans=unique_keep_order(sure_spans),
        validated_lines=validated_lines,
        has_unsure=False,
    )


def _parse_sure_unsure_items(
    final_text: str,
    require_reason: bool,
    allow_reason: bool,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[str], List[str], List[str]]:
    errors: List[str] = []
    sure_items: List[Dict[str, Any]] = []
    unsure_items: List[Dict[str, Any]] = []
    sure_spans: List[str] = []
    validated_lines: List[str] = []

    def parse_block(block_text: str, block_kind: str) -> Optional[Dict[str, Any]]:
        error_src = _find_tag_content(block_text, "error_src")
        error_mt = _find_tag_content(block_text, "error_mt")
        reason = _find_tag_content(block_text, "reason")

        if not error_src:
            errors.append(f"{block_kind.upper()}_MISSING_ERROR_SRC")
        if not error_mt:
            errors.append(f"{block_kind.upper()}_MISSING_ERROR_MT")
        if require_reason and not reason:
            errors.append(f"{block_kind.upper()}_MISSING_REASON")

        if not error_src or not error_mt:
            return None

        item = {"error_src": error_src, "error_mt": error_mt}
        if allow_reason:
            item["reason"] = reason or ""
        return item

    open_pat = re.compile(r"<(sure|unsure)>", re.IGNORECASE)
    open_matches = list(open_pat.finditer(final_text))
    for idx, m in enumerate(open_matches):
        kind = m.group(1).lower()
        content_start = m.end()
        next_open_start = open_matches[idx + 1].start() if idx + 1 < len(open_matches) else len(final_text)
        close_pat = re.compile(rf"</{kind}>", re.IGNORECASE)
        close_m = close_pat.search(final_text, content_start)
        if close_m is not None and close_m.start() <= next_open_start:
            content_end = close_m.start()
        else:
            content_end = next_open_start
        block_text = final_text[content_start:content_end].strip()
        if not block_text:
            continue
        item = parse_block(block_text, kind)
        if not item:
            continue
        if kind == "sure":
            sure_items.append(item)
            sure_spans.append(item["error_mt"])
            if allow_reason and item.get("reason"):
                validated_lines.append(
                    f"<error_src>{item['error_src']}</error_src>"
                    f"<error_mt>{item['error_mt']}</error_mt>"
                    f"<reason>{item['reason']}</reason>"
                )
            else:
                validated_lines.append(
                    f"<error_src>{item['error_src']}</error_src>"
                    f"<error_mt>{item['error_mt']}</error_mt>"
                )
        else:
            unsure_items.append(item)

    return sure_items, unsure_items, unique_keep_order(sure_spans), validated_lines, errors


def parse_binary_sure_unsure_response(
    agent_id: str,
    role_name: str,
    raw_response: str,
    thinking: str,
    judgement_regex: str,
    require_reason: bool,
    allow_reason: bool,
) -> AgentParseResult:
    final_text, has_think_tag, think_errors = extract_final_answer(raw_response, thinking)
    errors = list(think_errors)
    if not final_text and think_errors:
        return AgentParseResult(
            agent_id=agent_id,
            role_name=role_name,
            raw_response=raw_response,
            final_response=final_text,
            has_think_tag=has_think_tag,
            is_valid=False,
            parse_errors=unique_keep_order(errors),
            sure_items=[],
            unsure_items=[],
            sure_mt_spans=[],
            validated_lines=[],
            has_unsure=False,
        )

    judgement = re.search(judgement_regex, final_text, re.IGNORECASE)
    judged_yes = bool(judgement and judgement.group(1).upper() == "YES")
    if not judgement:
        errors.append("MISSING_JUDGEMENT")

    sure_items, unsure_items, sure_spans, validated_lines, local_errors = _parse_sure_unsure_items(
        final_text=final_text,
        require_reason=require_reason,
        allow_reason=allow_reason,
    )
    errors.extend(local_errors)

    if judged_yes and not sure_items and not unsure_items:
        errors.append("NO_ERROR_ITEMS_FOUND")
    if judgement and (not judged_yes) and (sure_items or unsure_items):
        errors.append("EXTRA_ITEMS_WHEN_NO")

    return AgentParseResult(
        agent_id=agent_id,
        role_name=role_name,
        raw_response=raw_response,
        final_response=final_text,
        has_think_tag=has_think_tag,
        is_valid=len(errors) == 0,
        parse_errors=unique_keep_order(errors),
        sure_items=sure_items,
        unsure_items=unsure_items,
        sure_mt_spans=sure_spans,
        validated_lines=validated_lines,
        has_unsure=len(unsure_items) > 0,
    )


def parse_agent_response(
    agent_id: str,
    raw_response: str,
    thinking: str,
    parser_profile: str = "default",
) -> AgentParseResult:
    spec = AGENT_SPEC_BY_ID[agent_id]
    role_name = spec["role_name"]
    instruct_profile = _uses_instruct_no_reason_profile(parser_profile)
    require_reason_for_binary_agents = not instruct_profile
    allow_reason_for_binary_agents = not instruct_profile
    if agent_id == "omission":
        return parse_omission_response(agent_id, role_name, raw_response, thinking, parser_profile=parser_profile)
    if agent_id == "grammatical":
        return parse_grammatical_response(agent_id, role_name, raw_response, thinking)
    if agent_id == "factual":
        return parse_binary_sure_unsure_response(
            agent_id=agent_id,
            role_name=role_name,
            raw_response=raw_response,
            thinking=thinking,
            judgement_regex=r"Fact\s+consistency\s+error\s*:\s*(YES|NO)",
            require_reason=require_reason_for_binary_agents,
            allow_reason=allow_reason_for_binary_agents,
        )
    if agent_id == "term":
        return parse_binary_sure_unsure_response(
            agent_id=agent_id,
            role_name=role_name,
            raw_response=raw_response,
            thinking=thinking,
            judgement_regex=r"Term\s+error\s*:\s*(YES|NO)",
            require_reason=require_reason_for_binary_agents,
            allow_reason=allow_reason_for_binary_agents,
        )
    if agent_id == "loanword":
        return parse_binary_sure_unsure_response(
            agent_id=agent_id,
            role_name=role_name,
            raw_response=raw_response,
            thinking=thinking,
            judgement_regex=r"Loanword\s+error\s*:\s*(YES|NO)",
            require_reason=False,
            allow_reason=allow_reason_for_binary_agents,
        )
    raise ValueError(f"Unknown agent_id: {agent_id}")


def _sanitize_loose_field(text: str) -> str:
    value = collapse_whitespace(text)
    return value.strip().strip("`\"'“”‘’")


def _dedup_items_keep_order(items: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    seen = set()
    out: List[Dict[str, Any]] = []
    for item in items:
        key = (
            str(item.get("error_src", "") or ""),
            str(item.get("error_mt", "") or ""),
            str(item.get("reason", "") or ""),
        )
        if not key[0] or not key[1] or key in seen:
            continue
        seen.add(key)
        out.append(
            {
                "error_src": key[0],
                "error_mt": key[1],
                "reason": key[2],
            }
        )
    return out


def _build_validated_lines_from_items(items: Sequence[Dict[str, Any]]) -> List[str]:
    validated_lines: List[str] = []
    for item in items:
        error_src = str(item.get("error_src", "") or "")
        error_mt = str(item.get("error_mt", "") or "")
        reason = str(item.get("reason", "") or "")
        if not error_mt:
            continue
        parts = []
        if error_src:
            parts.append(f"<error_src>{error_src}</error_src>")
        parts.append(f"<error_mt>{error_mt}</error_mt>")
        if reason:
            parts.append(f"<reason>{reason}</reason>")
        validated_lines.append("".join(parts))
    return validated_lines


def _slice_blocks_by_markers(text: str, marker_re: re.Pattern) -> List[str]:
    blocks: List[str] = []
    matches = list(marker_re.finditer(text or ""))
    for idx, match in enumerate(matches):
        start = match.start()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text or "")
        block = (text or "")[start:end].strip()
        if block:
            blocks.append(block)
    return blocks


def _iter_loose_item_blocks(text: str) -> List[str]:
    raw_text = (text or "").strip()
    if not raw_text:
        return []

    blocks: List[str] = []
    blocks.extend(part.strip() for part in re.split(r"\n\s*\n+", raw_text) if part.strip())
    blocks.extend(
        _slice_blocks_by_markers(
            raw_text,
            re.compile(
                r"(?im)^\s*(?:\d+[.)]|[-*])\s+|^\s*(?:source(?:\s+(?:term|span|word|phrase|expression|item|text))?|error_src|src)\s*[:：]",
            ),
        )
    )
    blocks.extend(
        _slice_blocks_by_markers(
            raw_text,
            re.compile(r"(?is)<(?:error_src|src)>\s*"),
        )
    )
    blocks.append(raw_text)

    seen = set()
    out: List[str] = []
    for block in blocks:
        normalized = collapse_whitespace(block)
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)
        out.append(block)
    return out


LOOSE_SOURCE_LABEL_RE = (
    r"(?:error_src|src|source|english\s+source)"
    r"(?:\s+(?:term|span|word|phrase|expression|item|text))?"
)
LOOSE_MT_LABEL_RE = (
    r"(?:error_mt|mt|target|translation|marathi)"
    r"(?:\s+(?:term|span|word|phrase|expression|item|text))?"
)
LOOSE_REASON_LABEL_RE = r"reason|explanation|why"
LOOSE_ALL_LABEL_RE = rf"(?:{LOOSE_SOURCE_LABEL_RE}|{LOOSE_MT_LABEL_RE}|{LOOSE_REASON_LABEL_RE})"


def _extract_labeled_field(block: str, label_re: str) -> str:
    pattern = re.compile(
        rf"(?is)(?:^|\n)\s*(?:[-*]\s+|\d+[.)]\s+)?(?:{label_re})\s*[:：]\s*(.+?)"
        rf"(?=(?:\n\s*(?:[-*]\s+|\d+[.)]\s+)?(?:{LOOSE_ALL_LABEL_RE})\s*[:：])|\Z)"
    )
    match = pattern.search(block or "")
    if not match:
        return ""
    return _sanitize_loose_field(match.group(1))


def _extract_loose_items(text: str) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    for block in _iter_loose_item_blocks(text):
        error_src = _sanitize_loose_field(
            _find_tag_content(block, "error_src")
            or _find_tag_content(block, "src")
            or _extract_labeled_field(block, LOOSE_SOURCE_LABEL_RE)
        )
        error_mt = _sanitize_loose_field(
            _find_tag_content(block, "error_mt")
            or _find_tag_content(block, "mt")
            or _extract_labeled_field(block, LOOSE_MT_LABEL_RE)
        )
        reason = _sanitize_loose_field(
            _find_tag_content(block, "reason")
            or _extract_labeled_field(block, LOOSE_REASON_LABEL_RE)
        )
        if not error_mt:
            arrow_match = re.search(r"(?m)^\s*(.+?)\s*(?:->|=>|→)\s*(.+?)\s*$", block)
            if arrow_match:
                error_src = error_src or _sanitize_loose_field(arrow_match.group(1))
                error_mt = _sanitize_loose_field(arrow_match.group(2))
        if not error_src or not error_mt:
            continue
        items.append(
            {
                "error_src": error_src,
                "error_mt": error_mt,
                "reason": reason,
            }
        )
    return _dedup_items_keep_order(items)


def _extract_loose_judgement(
    final_text: str,
    explicit_patterns: Sequence[str],
    positive_patterns: Sequence[str],
    negative_patterns: Sequence[str],
) -> Tuple[str, int]:
    for pattern in explicit_patterns:
        matches = list(re.finditer(pattern, final_text or "", re.IGNORECASE | re.DOTALL))
        if matches:
            match = matches[-1]
            return str(match.group(1)).upper(), match.end()

    leading_match = re.search(r"^\s*(YES|NO)\b", final_text or "", re.IGNORECASE)
    if leading_match:
        return str(leading_match.group(1)).upper(), leading_match.end()

    for pattern in negative_patterns:
        match = re.search(pattern, final_text or "", re.IGNORECASE | re.DOTALL)
        if match:
            return "NO", match.end()

    for pattern in positive_patterns:
        match = re.search(pattern, final_text or "", re.IGNORECASE | re.DOTALL)
        if match:
            return "YES", match.end()

    return "", -1


def _extract_final_answer_no_unsure(raw_text: str, thinking: str) -> Tuple[str, bool, List[str]]:
    final_text, has_think_tag, errors = extract_final_answer(raw_text, thinking)
    if final_text:
        return final_text, has_think_tag, [e for e in errors if e != "MISSING_THINK_TAG"]

    raw_text = (raw_text or "").strip()
    if raw_text and "MISSING_THINK_TAG" in errors:
        kept_errors = [e for e in errors if e != "MISSING_THINK_TAG"]
        return raw_text, False, kept_errors
    return final_text, has_think_tag, errors


def _parse_flat_error_items(
    text: str,
    require_reason: bool,
    allow_reason: bool,
) -> Tuple[List[Dict[str, Any]], List[str], List[str], List[str]]:
    errors: List[str] = []
    sure_items: List[Dict[str, Any]] = []
    sure_spans: List[str] = []
    validated_lines: List[str] = []

    item_pattern = re.compile(
        r"<error_src>\s*(.*?)\s*</error_src>\s*"
        r"<error_mt>\s*(.*?)\s*</error_mt>"
        r"(?:\s*<reason>\s*(.*?)\s*</reason>)?",
        re.IGNORECASE | re.DOTALL,
    )

    for match in item_pattern.finditer(text or ""):
        error_src = collapse_whitespace(match.group(1))
        error_mt = collapse_whitespace(match.group(2))
        reason = collapse_whitespace(match.group(3) or "")

        if not error_src:
            errors.append("MISSING_ERROR_SRC")
            continue
        if not error_mt:
            errors.append("MISSING_ERROR_MT")
            continue
        if require_reason and not reason:
            errors.append("MISSING_REASON")

        item = {"error_src": error_src, "error_mt": error_mt}
        if allow_reason:
            item["reason"] = reason
        sure_items.append(item)
        sure_spans.append(error_mt)

        if allow_reason and reason:
            validated_lines.append(
                f"<error_src>{error_src}</error_src><error_mt>{error_mt}</error_mt><reason>{reason}</reason>"
            )
        else:
            validated_lines.append(
                f"<error_src>{error_src}</error_src><error_mt>{error_mt}</error_mt>"
            )

    return sure_items, unique_keep_order(sure_spans), validated_lines, unique_keep_order(errors)


def _parse_binary_no_unsure_strict_response(
    agent_id: str,
    role_name: str,
    raw_response: str,
    thinking: str,
    judgement_regex: str,
    require_reason: bool,
    allow_reason: bool,
) -> AgentParseResult:
    final_text, has_think_tag, errors = _extract_final_answer_no_unsure(raw_response, thinking)
    if not final_text and errors:
        return AgentParseResult(
            agent_id=agent_id,
            role_name=role_name,
            raw_response=raw_response,
            final_response=final_text,
            has_think_tag=has_think_tag,
            is_valid=False,
            parse_errors=unique_keep_order(errors),
            sure_items=[],
            unsure_items=[],
            sure_mt_spans=[],
            validated_lines=[],
            has_unsure=False,
        )

    judgement = re.search(judgement_regex, final_text or "", re.IGNORECASE)
    judged_yes = bool(judgement and judgement.group(1).upper() == "YES")
    if not judgement:
        errors.append("MISSING_JUDGEMENT")
        return AgentParseResult(
            agent_id=agent_id,
            role_name=role_name,
            raw_response=raw_response,
            final_response=final_text,
            has_think_tag=has_think_tag,
            is_valid=False,
            parse_errors=unique_keep_order(errors),
            sure_items=[],
            unsure_items=[],
            sure_mt_spans=[],
            validated_lines=[],
            has_unsure=False,
        )

    parse_region = final_text[judgement.end() :]
    sure_items, sure_spans, validated_lines, local_errors = _parse_flat_error_items(
        text=parse_region,
        require_reason=require_reason,
        allow_reason=allow_reason,
    )
    errors.extend(local_errors)

    if judged_yes and not sure_items:
        errors.append("NO_ERROR_ITEMS_FOUND")
    if (not judged_yes) and sure_items:
        errors.append("EXTRA_ITEMS_WHEN_NO")

    return AgentParseResult(
        agent_id=agent_id,
        role_name=role_name,
        raw_response=raw_response,
        final_response=final_text,
        has_think_tag=has_think_tag,
        is_valid=len(errors) == 0,
        parse_errors=unique_keep_order(errors),
        sure_items=sure_items,
        unsure_items=[],
        sure_mt_spans=sure_spans,
        validated_lines=validated_lines,
        has_unsure=False,
    )


def _drop_unsure_items_in_no_unsure_mode(parsed: AgentParseResult) -> Optional[AgentParseResult]:
    if not parsed.is_valid:
        return None
    if not parsed.unsure_items:
        return AgentParseResult(
            agent_id=parsed.agent_id,
            role_name=parsed.role_name,
            raw_response=parsed.raw_response,
            final_response=parsed.final_response,
            has_think_tag=parsed.has_think_tag,
            is_valid=parsed.is_valid,
            parse_errors=list(parsed.parse_errors or []),
            sure_items=list(parsed.sure_items or []),
            unsure_items=[],
            sure_mt_spans=list(parsed.sure_mt_spans or []),
            validated_lines=list(parsed.validated_lines or []),
            has_unsure=False,
        )
    if parsed.sure_items:
        return AgentParseResult(
            agent_id=parsed.agent_id,
            role_name=parsed.role_name,
            raw_response=parsed.raw_response,
            final_response=parsed.final_response,
            has_think_tag=parsed.has_think_tag,
            is_valid=True,
            parse_errors=list(parsed.parse_errors or []),
            sure_items=list(parsed.sure_items or []),
            unsure_items=[],
            sure_mt_spans=list(parsed.sure_mt_spans or []),
            validated_lines=list(parsed.validated_lines or []),
            has_unsure=False,
        )
    return None


def parse_binary_no_unsure_response(
    agent_id: str,
    role_name: str,
    raw_response: str,
    thinking: str,
    judgement_regex: str,
    require_reason: bool,
    explicit_patterns: Sequence[str],
    positive_patterns: Sequence[str],
    negative_patterns: Sequence[str],
) -> AgentParseResult:
    strict_flat = _parse_binary_no_unsure_strict_response(
        agent_id=agent_id,
        role_name=role_name,
        raw_response=raw_response,
        thinking=thinking,
        judgement_regex=judgement_regex,
        require_reason=require_reason,
        allow_reason=True,
    )
    if strict_flat.is_valid:
        return strict_flat

    strict_parsed = parse_binary_sure_unsure_response(
        agent_id=agent_id,
        role_name=role_name,
        raw_response=raw_response,
        thinking=thinking,
        judgement_regex=judgement_regex,
        require_reason=require_reason,
        allow_reason=True,
    )
    cleaned_strict = _drop_unsure_items_in_no_unsure_mode(strict_parsed)
    if cleaned_strict is not None:
        return cleaned_strict

    final_text, has_think_tag, think_errors = _extract_final_answer_no_unsure(raw_response, thinking)
    errors = list(think_errors)
    if not final_text and think_errors:
        return AgentParseResult(
            agent_id=agent_id,
            role_name=role_name,
            raw_response=raw_response,
            final_response=final_text,
            has_think_tag=has_think_tag,
            is_valid=False,
            parse_errors=unique_keep_order(errors),
            sure_items=[],
            unsure_items=[],
            sure_mt_spans=[],
            validated_lines=[],
            has_unsure=False,
        )

    judgement, judgement_end = _extract_loose_judgement(
        final_text=final_text,
        explicit_patterns=explicit_patterns,
        positive_patterns=positive_patterns,
        negative_patterns=negative_patterns,
    )
    if not judgement:
        errors.append("MISSING_JUDGEMENT")

    sure_items: List[Dict[str, Any]] = []
    if judgement == "YES":
        parse_region = final_text[judgement_end:] if judgement_end >= 0 else final_text
        sure_items = _extract_loose_items(parse_region)
        if not sure_items and parse_region != final_text:
            sure_items = _extract_loose_items(final_text)
        if require_reason and any(not str(item.get("reason", "") or "") for item in sure_items):
            errors.append("MISSING_REASON")
        if not sure_items:
            errors.append("NO_ERROR_ITEMS_FOUND")
    elif judgement == "NO":
        sure_items = []

    sure_items = _dedup_items_keep_order(sure_items)
    sure_spans = unique_keep_order([str(item.get("error_mt", "") or "") for item in sure_items if item.get("error_mt")])
    validated_lines = _build_validated_lines_from_items(sure_items)

    return AgentParseResult(
        agent_id=agent_id,
        role_name=role_name,
        raw_response=raw_response,
        final_response=final_text,
        has_think_tag=has_think_tag,
        is_valid=len(errors) == 0,
        parse_errors=unique_keep_order(errors),
        sure_items=sure_items,
        unsure_items=[],
        sure_mt_spans=sure_spans,
        validated_lines=validated_lines,
        has_unsure=False,
    )


def parse_agent_response_no_unsure(agent_id: str, raw_response: str, thinking: str) -> AgentParseResult:
    spec = AGENT_SPEC_BY_ID[agent_id]
    role_name = spec["role_name"]
    if agent_id == "omission":
        return parse_omission_response(agent_id, role_name, raw_response, thinking)
    if agent_id == "grammatical":
        return parse_grammatical_response(agent_id, role_name, raw_response, thinking)
    if agent_id == "factual":
        return parse_binary_no_unsure_response(
            agent_id=agent_id,
            role_name=role_name,
            raw_response=raw_response,
            thinking=thinking,
            judgement_regex=r"Fact\s+consistency\s+error\s*:\s*(YES|NO)",
            require_reason=True,
            explicit_patterns=[
                r"Fact(?:ual)?(?:\s+consistency)?\s+error\s*:\s*(YES|NO)\b",
                r"Factual\s+consistency\s+error\s*:\s*(YES|NO)\b",
            ],
            positive_patterns=[
                r"\bfactual\s+consistency\s+error\s+exists\b",
                r"\bfact\s+consistency\s+error\s+exists\b",
                r"\bthere\s+(?:is|are)\s+(?:a|an|at\s+least\s+one)\s+factual(?:\s+consistency)?\s+error",
                r"\bfactual(?:\s+consistency)?\s+error(?:s)?\s+(?:exist|exists|are present|is present)\b",
            ],
            negative_patterns=[
                r"\bthere\s+(?:is|are)\s+no\s+factual(?:\s+consistency)?\s+error",
                r"\bno\s+factual(?:\s+consistency)?\s+error(?:s)?\b",
            ],
        )
    if agent_id == "term":
        return parse_binary_no_unsure_response(
            agent_id=agent_id,
            role_name=role_name,
            raw_response=raw_response,
            thinking=thinking,
            judgement_regex=r"Term\s+error\s*:\s*(YES|NO)",
            require_reason=True,
            explicit_patterns=[
                r"Term(?:inology)?\s+error\s*:\s*(YES|NO)\b",
            ],
            positive_patterns=[
                r"\bterminology\s+error\s+exists\b",
                r"\bterm\s+error\s+exists\b",
                r"\bthere\s+(?:is|are)\s+(?:a|an|at\s+least\s+one)\s+term(?:inology)?\s+error",
                r"\bterm(?:inology)?\s+error(?:s)?\s+(?:exist|exists|are present|is present)\b",
            ],
            negative_patterns=[
                r"\bthere\s+(?:is|are)\s+no\s+term(?:inology)?\s+error",
                r"\bno\s+term(?:inology)?\s+error(?:s)?\b",
            ],
        )
    if agent_id == "loanword":
        return parse_binary_no_unsure_response(
            agent_id=agent_id,
            role_name=role_name,
            raw_response=raw_response,
            thinking=thinking,
            judgement_regex=r"Loanword\s+error\s*:\s*(YES|NO)",
            require_reason=False,
            explicit_patterns=[
                r"Loanword(?:\s+error)?\s*:\s*(YES|NO)\b",
                r"Final\s+judg(?:e)?ment\s*:\s*Loanword\s+error\s*:\s*(YES|NO)\b",
            ],
            positive_patterns=[
                r"\bloanword\s+error\s+exists\b",
                r"\bthere\s+(?:is|are)\s+(?:a|an|at\s+least\s+one)\s+loanword\s+error",
                r"\bloanword\s+error(?:s)?\s+(?:exist|exists|are present|is present)\b",
            ],
            negative_patterns=[
                r"\bthere\s+(?:is|are)\s+no\s+loanword\s+error",
                r"\bno\s+loanword\s+error(?:s)?\b",
                r"\ball\s+detected\s+items\s+are\s+(?:acceptable|fine)\b",
            ],
        )
    raise ValueError(f"Unknown agent_id: {agent_id}")


def build_validated_findings(agent_outputs: Dict[str, Dict[str, Any]]) -> str:
    blocks: List[str] = []
    for agent_id, spec in AGENT_SPEC_BY_ID.items():
        parsed = agent_outputs.get(agent_id) or {}
        validated_lines = parsed.get("validated_lines") or []
        if not validated_lines:
            continue
        lines = [f"<agent>{spec['role_name']}</agent>"] + list(validated_lines)
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def parse_filter_response(raw_response: str, thinking: str) -> FilterParseResult:
    final_text, has_think_tag, errors = extract_final_answer(raw_response, thinking)
    cleaned = collapse_whitespace(final_text).upper()
    decision = ""
    if cleaned in {"USEFUL", "USELESS"}:
        decision = cleaned
    else:
        match = re.search(r"\b(USEFUL|USELESS)\b", final_text or "", re.IGNORECASE)
        if match:
            decision = match.group(1).upper()
        else:
            errors.append("FILTER_DECISION_PARSE_ERROR")

    return FilterParseResult(
        raw_response=raw_response,
        final_response=final_text,
        has_think_tag=has_think_tag,
        is_valid=len(errors) == 0 and decision in {"USEFUL", "USELESS"},
        parse_errors=unique_keep_order(errors),
        decision=decision,
    )


def render_queryless_xml(evidence_useful: str, decision: str) -> str:
    return (
        f"<evidence_useful>{str(evidence_useful or '').upper()}</evidence_useful>\n"
        f"<decision>{str(decision or '').upper()}</decision>"
    )


def _search_last_enum_tag_value(text: str, tag: str, allowed_values: Sequence[str]) -> Optional[str]:
    if not text:
        return None
    allowed = "|".join(re.escape(v) for v in allowed_values)
    patterns = [
        re.compile(rf"<{tag}>\s*({allowed})\s*</{tag}>", re.IGNORECASE | re.DOTALL),
        re.compile(rf"<{tag}>\s*({allowed})(?:\s*</{tag}>)?", re.IGNORECASE | re.DOTALL),
        re.compile(rf"\b{tag}\b\s*[:=]\s*({allowed})\b", re.IGNORECASE),
    ]
    for pattern in patterns:
        matches = list(pattern.finditer(text))
        if matches:
            return str(matches[-1].group(1)).upper()
    return None


def parse_queryless_response(raw_response: str, thinking: str) -> QuerylessParseResult:
    strict_final_text, has_think_tag, base_errors = extract_final_answer(raw_response, thinking)
    strict_ok = False
    strict_errors = list(base_errors)
    strict_final_response = strict_final_text
    if strict_final_text:
        strict_match = STRICT_QUERYLESS_RE.match(strict_final_text)
        if strict_match:
            strict_ok = True
            strict_final_response = render_queryless_xml(strict_match.group(1).upper(), strict_match.group(2).upper())
            strict_errors = []
        else:
            exact_evidence = (_find_tag_content(strict_final_text, "evidence_useful") or "").upper()
            exact_decision = (_find_tag_content(strict_final_text, "decision") or "").upper()
            if exact_evidence not in VALID_EVIDENCE_VALUES:
                strict_errors.append("STRICT_XML_EVIDENCE_USEFUL_PARSE_ERROR")
            if exact_decision not in VALID_QUERYLESS_DECISIONS:
                strict_errors.append("STRICT_XML_DECISION_PARSE_ERROR")
            if exact_evidence in VALID_EVIDENCE_VALUES and exact_decision in VALID_QUERYLESS_DECISIONS:
                strict_errors.append("STRICT_XML_EXTRA_CONTENT")
    elif "EMPTY_RESPONSE" not in strict_errors:
        strict_errors.append("EMPTY_RESPONSE")

    tolerant_ok = False
    tolerant_errors: List[str] = []
    tolerant_final_response = strict_final_text or raw_response
    if has_think_tag:
        evidence_useful = _search_last_enum_tag_value(strict_final_text, "evidence_useful", VALID_EVIDENCE_VALUES) or ""
        decision = _search_last_enum_tag_value(strict_final_text, "decision", VALID_QUERYLESS_DECISIONS) or ""
        if evidence_useful and decision:
            tolerant_ok = True
            tolerant_final_response = render_queryless_xml(evidence_useful, decision)
        else:
            if not evidence_useful:
                tolerant_errors.append("TOLERANT_EVIDENCE_USEFUL_PARSE_ERROR")
            if not decision:
                tolerant_errors.append("TOLERANT_DECISION_PARSE_ERROR")
    else:
        tolerant_errors.append("MISSING_THINK_TAG")

    if strict_ok:
        parse_tier = "strict_xml"
        final_response = strict_final_response
        is_valid = True
        parse_errors: List[str] = []
    elif tolerant_ok:
        parse_tier = "tolerant"
        final_response = tolerant_final_response
        is_valid = True
        parse_errors = []
    else:
        parse_tier = "unparsed"
        final_response = tolerant_final_response
        is_valid = False
        parse_errors = unique_keep_order(strict_errors + tolerant_errors)

    evidence_useful = (_find_tag_content_loose(final_response, "evidence_useful") or "").upper()
    decision = (_find_tag_content_loose(final_response, "decision") or "").upper()

    return QuerylessParseResult(
        raw_response=raw_response,
        final_response=final_response,
        has_think_tag=has_think_tag,
        is_valid=is_valid,
        parse_tier=parse_tier,
        parse_errors=parse_errors,
        strict_xml_valid=strict_ok,
        strict_xml_errors=unique_keep_order(strict_errors),
        tolerant_valid=tolerant_ok,
        tolerant_errors=unique_keep_order(tolerant_errors),
        evidence_useful=evidence_useful,
        decision=decision,
    )


def parse_advanced_response(raw_response: str) -> AdvancedParseResult:
    final_response = str(raw_response or "").strip()
    if not final_response:
        return AdvancedParseResult(
            raw_response=raw_response,
            final_response="",
            is_valid=False,
            strict_valid=False,
            parse_mode="invalid",
            parse_errors=["EMPTY_RESPONSE"],
            decision="",
        )

    strict_match = STRICT_ADVANCED_DECISION_RE.match(final_response)
    if strict_match:
        decision = strict_match.group(1).upper()
        return AdvancedParseResult(
            raw_response=raw_response,
            final_response=decision,
            is_valid=True,
            strict_valid=True,
            parse_mode="strict",
            parse_errors=[],
            decision=decision,
        )

    matches = ADVANCED_DECISION_SEARCH_RE.findall(final_response.upper())
    if matches:
        decision = matches[-1].upper()
        return AdvancedParseResult(
            raw_response=raw_response,
            final_response=final_response,
            is_valid=True,
            strict_valid=False,
            parse_mode="tolerant",
            parse_errors=[],
            decision=decision,
        )

    return AdvancedParseResult(
        raw_response=raw_response,
        final_response=final_response,
        is_valid=False,
        strict_valid=False,
        parse_mode="invalid",
        parse_errors=["ADVANCED_LLM_DECISION_PARSE_ERROR"],
        decision="",
    )


def build_unsure_item_xml(
    agent_tag: str,
    error_src: str,
    error_mt: str,
    reason: str,
    *,
    include_reason: bool = True,
) -> str:
    lines = [f"<agent>{agent_tag}</agent>"]
    block = [
        "<unsure>",
        f"<error_src>{error_src}</error_src>",
        f"<error_mt>{error_mt}</error_mt>",
    ]
    if include_reason and reason:
        block.append(f"<reason>{reason}</reason>")
    block.append("</unsure>")
    lines.append("".join(block))
    return "\n".join(lines)
