from __future__ import annotations

import hashlib
import importlib.util
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set


MAS_V2_ROOT = Path(__file__).resolve().parents[4]
MAS_V2_SRC = MAS_V2_ROOT / "src"
if str(MAS_V2_SRC) not in sys.path:
    sys.path.insert(0, str(MAS_V2_SRC))

from build_direct_aggregator_metrics import (  # noqa: E402
    _build_pred_token_labels,
    _sort_and_dedup_spans,
    compute_word_metrics_per_sample,
)
from qe_pipeline.constants import SYSTEM_PROMPT  # noqa: E402
from qe_pipeline.parsers import build_unsure_item_xml, parse_agent_response  # noqa: E402
from qe_pipeline.prompts import load_prompt_template, load_prompt_templates, render_prompt  # noqa: E402
from qe_pipeline.span_validation import validate_primary_agent_mt_spans  # noqa: E402

from .roles import ROLE_BY_AGENT_ID, ROLE_SPECS, RoleSpec


_DIRECT_JUDGER_MODULE = None


def _load_direct_judger_module():
    global _DIRECT_JUDGER_MODULE
    if _DIRECT_JUDGER_MODULE is not None:
        return _DIRECT_JUDGER_MODULE
    path = MAS_V2_SRC / "run_qe_direct_judger.py"
    spec = importlib.util.spec_from_file_location("u_marl_direct_judger", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load direct judger module: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    _DIRECT_JUDGER_MODULE = module
    return module


@dataclass
class ParsedPrimaryOutput:
    agent_id: str
    numeric_agent_id: int
    role_name: str
    raw_response: str
    final_response: str
    parser_valid: bool
    format_valid: bool
    span_align_valid: bool
    V_i: int
    parse_errors: List[str]
    span_grounding_errors: List[Dict[str, str]]
    sure_items: List[Dict[str, Any]]
    unsure_items: List[Dict[str, Any]]
    sure_mt_spans: List[str]
    missing_think_end_any: bool
    missing_think_end_at_trunc: bool
    finish_reason: str
    generated_token_count: int
    parse_error: str

    def to_agent_output(self) -> Dict[str, Any]:
        return {
            "agent_id": self.agent_id,
            "role_name": ROLE_BY_AGENT_ID[self.agent_id].config_role,
            "attempt_count": 1,
            "max_attempt_count": 1,
            "raw_response": self.raw_response,
            "final_response": self.final_response,
            "has_think_tag": not self.missing_think_end_any,
            "is_valid": bool(self.V_i),
            "parse_errors": list(self.parse_errors),
            "span_grounding_errors": list(self.span_grounding_errors),
            "sure_items": list(self.sure_items),
            "unsure_items": list(self.unsure_items),
            "sure_mt_spans": list(self.sure_mt_spans),
            "validated_lines": [],
            "has_unsure": bool(self.unsure_items),
        }

    def asdict(self) -> Dict[str, Any]:
        return asdict(self)


def prompt_hash(prompt: str) -> str:
    return hashlib.sha1((prompt or "").encode("utf-8")).hexdigest()


def load_primary_prompt_templates(prompt_config_path: str) -> Dict[str, str]:
    return load_prompt_templates(
        prompt_config_path,
        roles=[spec.config_role for spec in ROLE_SPECS],
    )


def _first_text(sample: Dict[str, Any], keys: Sequence[str]) -> str:
    for key in keys:
        value = sample.get(key)
        if value is not None and str(value).strip():
            return str(value)
    return ""


def sample_source_text(sample: Dict[str, Any]) -> str:
    return _first_text(sample, ("src", "source", "src_en", "src_zh", "src_de"))


def sample_mt_text(sample: Dict[str, Any]) -> str:
    return _first_text(sample, ("mt", "target", "tgt", "tgt_mr", "tgt_en", "tgt_de"))


def render_primary_prompt(template: str, sample: Dict[str, Any]) -> str:
    src_text = sample_source_text(sample)
    mt_text = sample_mt_text(sample)
    return render_prompt(
        template,
        {
            "src_sentence": src_text,
            "mt_sentence": mt_text,
            "src": src_text,
            "mt": mt_text,
            "validated_findings": "",
            "unsure_items": "",
            "lookup_evidence": "",
            "external_llm_responses": "",
        },
    )


def render_direct_judge_prompt(prompt_template: str, sample: Dict[str, Any], role: RoleSpec, item: Dict[str, Any]) -> str:
    src_text = sample_source_text(sample)
    mt_text = sample_mt_text(sample)
    return render_prompt(
        prompt_template,
        {
            "src_sentence": src_text,
            "mt_sentence": mt_text,
            "unsure_item": build_unsure_item_xml(
                str(role.role_name),
                str(item.get("error_src", "") or ""),
                str(item.get("error_mt", "") or ""),
                str(item.get("reason", "") or ""),
                include_reason=False,
            ),
        },
    )


def parse_direct_judge_response(raw_response: str, thinking: str):
    module = _load_direct_judger_module()
    return module.parse_direct_judge_response(raw_response, thinking)


def normalize_direct_judge_decision(decision: str) -> str:
    text = re.sub(r"\s+", " ", str(decision or "").strip().upper())
    if text in {"KEEP", "RESOLVED_KEEP", "ERROR"}:
        return "RESOLVED_KEEP"
    if text in {"DROP", "RESOLVED_DROP", "NOT AN ERROR", "NOT_AN_ERROR"}:
        return "RESOLVED_DROP"
    return text


def parse_primary_response(
    *,
    sample: Dict[str, Any],
    role: RoleSpec,
    raw_response: str,
    thinking: str,
    parser_profile: str = "default",
    finish_reason: str,
    generated_token_count: int,
) -> ParsedPrimaryOutput:
    parsed = parse_agent_response(
        agent_id=role.agent_id,
        raw_response=raw_response,
        thinking=thinking,
        parser_profile=parser_profile,
    )
    parser_valid = bool(parsed.is_valid)
    span_errors = validate_primary_agent_mt_spans(
        sample,
        {
            "is_valid": True,
            "sure_items": list(parsed.sure_items or []),
            "unsure_items": list(parsed.unsure_items or []),
            "sure_mt_spans": list(parsed.sure_mt_spans or []),
        },
    ) if parser_valid else []
    span_align_valid = len(span_errors) == 0
    parse_errors = list(parsed.parse_errors or [])
    if span_errors:
        parse_errors.extend(str(error.get("parse_error", "") or "") for error in span_errors)
    require_think = str(thinking).strip().lower() in {"1", "true", "yes", "y"}
    missing_any = require_think and "</think>" not in (raw_response or "")
    missing_at_trunc = str(finish_reason or "").lower() == "length" and missing_any
    format_valid = parser_valid and not missing_any
    v_i = int(format_valid and span_align_valid)
    if not span_align_valid:
        sure_items: List[Dict[str, Any]] = []
        unsure_items: List[Dict[str, Any]] = []
        sure_spans: List[str] = []
    else:
        sure_items = list(parsed.sure_items or [])
        unsure_items = list(parsed.unsure_items or [])
        sure_spans = list(parsed.sure_mt_spans or [])
    return ParsedPrimaryOutput(
        agent_id=role.agent_id,
        numeric_agent_id=role.numeric_id,
        role_name=role.role_name,
        raw_response=raw_response or "",
        final_response=str(parsed.final_response or ""),
        parser_valid=parser_valid,
        format_valid=format_valid,
        span_align_valid=span_align_valid,
        V_i=v_i,
        parse_errors=list(dict.fromkeys(str(err) for err in parse_errors if str(err))),
        span_grounding_errors=[dict(error) for error in span_errors],
        sure_items=sure_items,
        unsure_items=unsure_items,
        sure_mt_spans=sure_spans,
        missing_think_end_any=missing_any,
        missing_think_end_at_trunc=missing_at_trunc,
        finish_reason=str(finish_reason or ""),
        generated_token_count=int(generated_token_count or 0),
        parse_error=";".join(str(err) for err in parse_errors if str(err)),
    )


def sample_tokens(sample: Dict[str, Any]) -> List[str]:
    raw = sample.get("mt_tok_list")
    if raw is None:
        raw = sample.get("mt_tok") or []
    if isinstance(raw, str):
        return raw.split()
    if isinstance(raw, list):
        return [str(token) for token in raw]
    return []


def gold_bad_token_indices(sample: Dict[str, Any]) -> Set[int]:
    raw_tags = sample.get("tags_list")
    if raw_tags is None:
        raw_tags = sample.get("tags") or []
    tags = raw_tags.split() if isinstance(raw_tags, str) else list(raw_tags or [])
    return {idx for idx, tag in enumerate(tags) if str(tag).strip().upper() == "BAD"}


def spans_to_token_indices(sample: Dict[str, Any], spans: Sequence[str]) -> Set[int]:
    tokens = sample_tokens(sample)
    mt = sample_mt_text(sample)
    labels = _build_pred_token_labels(mt, tokens, [str(span) for span in spans if str(span or "").strip()])
    return {idx for idx, value in enumerate(labels) if value}


def item_to_token_indices(sample: Dict[str, Any], item: Dict[str, Any]) -> Set[int]:
    for key in ("error_mt", "error", "direct_span", "structural", "local"):
        value = str(item.get(key, "") or "").strip()
        if value:
            return spans_to_token_indices(sample, [value])
    return set()


def aggregate_token_sets(token_sets: Iterable[Set[int]]) -> Set[int]:
    out: Set[int] = set()
    for item in token_sets:
        out.update(item)
    return out


def aggregate_spans(sample: Dict[str, Any], spans: Sequence[str]) -> List[str]:
    return _sort_and_dedup_spans(sample_mt_text(sample), spans)


def word_metrics(sample: Dict[str, Any], is_valid: bool, spans: Sequence[str]) -> Dict[str, Any]:
    return compute_word_metrics_per_sample(sample, bool(is_valid), list(spans))


def system_prompt() -> str:
    return SYSTEM_PROMPT
