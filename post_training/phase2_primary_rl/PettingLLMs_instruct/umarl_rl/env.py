from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence

from .parsing import (
    aggregate_spans,
    build_unsure_item_xml,
    gold_bad_token_indices,
    item_to_token_indices,
    load_primary_prompt_templates,
    normalize_direct_judge_decision,
    parse_direct_judge_response,
    parse_primary_response,
    prompt_hash,
    render_direct_judge_prompt,
    render_primary_prompt,
    sample_mt_text,
    sample_source_text,
    sample_tokens,
    spans_to_token_indices,
)
from .rewards import build_agent_reward_state, compute_rewards_for_candidate_bundle
from .roles import ROLE_BY_AGENT_ID, ROLE_SPECS, RoleSpec, group_key


@dataclass
class GenerationResult:
    text: str
    token_ids: List[int]
    finish_reason: str


class UMARLRolloutEnvironment:
    """Single-turn U-MARL rollout wrapper.

    The class intentionally reuses the V2 prompt, primary parser, direct Judge
    parser, token alignment, and aggregator semantics. It does not model V1
    search/filter/evidence state.
    """

    def __init__(
        self,
        *,
        prompt_config_path: str,
        direct_judger_prompt_path: str,
        thinking: str,
        reward_eps: float = 1e-8,
        duplicate_penalty_weight: float = 0.0,
        missing_think_reward: float = -0.8,
        format_invalid_reward: float = -0.6,
        valid_reward_floor: float = 0.1,
        reward_weights: Optional[Mapping[str, Mapping[str, float]]] = None,
        parser_profile: str = "default",
    ) -> None:
        self.role_to_template = load_primary_prompt_templates(prompt_config_path)
        self.direct_judger_prompt = Path(direct_judger_prompt_path).read_text(encoding="utf-8").strip()
        self.thinking = thinking
        self.reward_eps = float(reward_eps)
        self.duplicate_penalty_weight = float(duplicate_penalty_weight)
        self.missing_think_reward = float(missing_think_reward)
        self.format_invalid_reward = float(format_invalid_reward)
        self.valid_reward_floor = float(valid_reward_floor)
        self.reward_weights = reward_weights
        self.parser_profile = str(parser_profile or "default")

    def build_primary_prompt(self, sample: Dict[str, Any], role: RoleSpec) -> str:
        return render_primary_prompt(self.role_to_template[role.config_role], sample)

    def build_all_primary_prompts(self, sample: Dict[str, Any]) -> Dict[str, str]:
        return {role.agent_id: self.build_primary_prompt(sample, role) for role in ROLE_SPECS}

    def parse_primary_generation(
        self,
        *,
        sample: Dict[str, Any],
        role: RoleSpec,
        generation: GenerationResult,
    ):
        return parse_primary_response(
            sample=sample,
            role=role,
            raw_response=generation.text,
            thinking=self.thinking,
            parser_profile=self.parser_profile,
            finish_reason=generation.finish_reason,
            generated_token_count=len(generation.token_ids),
        )

    def judge_unsure_items(
        self,
        *,
        sample: Dict[str, Any],
        role: RoleSpec,
        unsure_items: Sequence[Dict[str, Any]],
        judge_generate: Callable[[str], GenerationResult],
    ) -> List[Dict[str, Any]]:
        decisions: List[Dict[str, Any]] = []
        if not role.uses_unsure:
            return decisions
        gold_tokens = gold_bad_token_indices(sample)
        for local_idx, item in enumerate(unsure_items):
            prompt = render_direct_judge_prompt(self.direct_judger_prompt, sample, role, item)
            generation = judge_generate(prompt)
            parsed = parse_direct_judge_response(generation.text, self.thinking)
            decision = normalize_direct_judge_decision(getattr(parsed, "decision", ""))
            if not bool(getattr(parsed, "is_valid", False)) or decision not in {"RESOLVED_KEEP", "RESOLVED_DROP"}:
                decision = "RESOLVED_DROP"
            item_tokens = sorted(int(idx) for idx in item_to_token_indices(sample, item))
            decisions.append(
                {
                    "local_item_index": local_idx,
                    "item": dict(item),
                    "item_token_indices": item_tokens,
                    "gold_item_label": bool(set(item_tokens) & gold_tokens),
                    "prompt_hash": prompt_hash(prompt),
                    "raw_response": generation.text,
                    "final_response": str(getattr(parsed, "final_response", "") or ""),
                    "parser_valid": bool(getattr(parsed, "is_valid", False)),
                    "decision": decision,
                    "finish_reason": generation.finish_reason,
                    "generated_token_count": len(generation.token_ids),
                }
            )
        return decisions

    def score_candidate_bundle(
        self,
        *,
        sample: Dict[str, Any],
        parsed_by_agent: Mapping[str, Any],
        judge_decisions_by_agent: Mapping[str, Sequence[Dict[str, Any]]],
    ) -> Dict[str, Dict[str, Any]]:
        states = {
            agent_id: build_agent_reward_state(
                sample=sample,
                parsed_output=parsed,
                judge_decisions=judge_decisions_by_agent.get(agent_id, []),
            )
            for agent_id, parsed in parsed_by_agent.items()
        }
        return compute_rewards_for_candidate_bundle(
            sample=sample,
            states_by_agent=states,
            eps=self.reward_eps,
            duplicate_penalty_weight=self.duplicate_penalty_weight,
            missing_think_reward=self.missing_think_reward,
            format_invalid_reward=self.format_invalid_reward,
            valid_reward_floor=self.valid_reward_floor,
            ignore_missing_think_gate=str(self.thinking).strip().lower() not in {"1", "true", "yes", "y"},
            reward_weights=self.reward_weights,
        )

    def build_rollout_records(
        self,
        *,
        epoch: int,
        step: int,
        sample: Dict[str, Any],
        candidate_id: int,
        parsed_by_agent: Mapping[str, Any],
        generations_by_agent: Mapping[str, GenerationResult],
        prompts_by_agent: Mapping[str, str],
        judge_decisions_by_agent: Mapping[str, Sequence[Dict[str, Any]]],
        reward_by_agent: Mapping[str, Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        records: List[Dict[str, Any]] = []
        example_id = str(sample.get("sample_id", "") or sample.get("id", "") or sample.get("sample_index", ""))
        gold_tokens = sorted(int(idx) for idx in gold_bad_token_indices(sample))
        src = sample_source_text(sample)
        mt = sample_mt_text(sample)
        for role in ROLE_SPECS:
            parsed = parsed_by_agent[role.agent_id]
            generation = generations_by_agent[role.agent_id]
            reward_info = reward_by_agent[role.agent_id]
            sure_items = list(getattr(parsed, "sure_items", []) or [])
            unsure_items = list(getattr(parsed, "unsure_items", []) or [])
            sure_tokens = sorted(
                int(idx)
                for item in sure_items
                for idx in item_to_token_indices(sample, item)
            )
            unsure_tokens = sorted(
                int(idx)
                for item in unsure_items
                for idx in item_to_token_indices(sample, item)
            )
            record_id = f"{example_id}::{role.agent_id}::{candidate_id}"
            records.append(
                {
                    "record_id": record_id,
                    "epoch": int(epoch),
                    "step": int(step),
                    "example_id": example_id,
                    "agent_id": role.numeric_id,
                    "agent_key": role.agent_id,
                    "role_name": role.role_name,
                    "candidate_id": int(candidate_id),
                    "group_key": group_key(example_id, str(role.numeric_id), 0),
                    "src": src,
                    "mt": mt,
                    "gold_bad_tokens": gold_tokens,
                    "prompt_hash": prompt_hash(prompts_by_agent[role.agent_id]),
                    "generated_text": generation.text,
                    "finish_reason": generation.finish_reason,
                    "generated_token_count": len(generation.token_ids),
                    "missing_think_end_at_trunc": bool(parsed.missing_think_end_at_trunc),
                    "missing_think_end_any": bool(parsed.missing_think_end_any),
                    "parser_valid": bool(parsed.parser_valid),
                    "format_valid": bool(parsed.format_valid),
                    "span_align_valid": bool(parsed.span_align_valid),
                    "V_i": int(parsed.V_i),
                    "sure_items": sure_items,
                    "unsure_items": unsure_items,
                    "judge_decisions": list(judge_decisions_by_agent.get(role.agent_id, [])),
                    "E_i_tokens": sorted(int(idx) for idx in reward_info.get("E_i_tokens", [])),
                    "Q_i_tokens": sorted(int(idx) for idx in reward_info.get("Q_i_tokens", sorted(set(sure_tokens + unsure_tokens)))),
                    "P_tokens": sorted(int(idx) for idx in reward_info.get("P_tokens", [])),
                    "reward": float(reward_info["reward"]),
                    "reward_components": dict(reward_info["reward_components"]),
                    "advantage": 0.0,
                    "parse_error": str(parsed.parse_error or ""),
                    "prompt_text": prompts_by_agent[role.agent_id],
                    "response_token_ids": list(generation.token_ids),
                }
            )
        return records

    @staticmethod
    def write_jsonl(path: str | Path, rows: Iterable[Dict[str, Any]]) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")


def compact_rollout_record_for_wandb(record: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(record)
    out.pop("prompt_text", None)
    if len(str(out.get("generated_text", ""))) > 4096:
        out["generated_text"] = str(out["generated_text"])[:4096] + "...<truncated_for_wandb>"
    return out
