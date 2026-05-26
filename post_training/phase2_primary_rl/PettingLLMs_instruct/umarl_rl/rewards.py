from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set

from .parsing import aggregate_token_sets, gold_bad_token_indices, item_to_token_indices, sample_tokens
from .roles import ROLE_BY_AGENT_ID


EPS = 1e-8
DEFAULT_REWARD_WEIGHTS: Dict[str, Dict[str, float]] = {
    "detect": {
        "R_sys": 0.30,
        "R_eff": 0.40,
        "R_cand": 0.0,
        "R_delta": -0.10,
        "R_budget": 0.0,
    },
    "unsure": {
        "R_sys": 0.30,
        "R_eff": 0.20,
        "R_cand": 0.25,
        "R_delta": -0.10,
        "R_budget": -0.05,
    },
}


@dataclass
class BinaryCounts:
    TP: int
    TN: int
    FP: int
    FN: int


@dataclass
class AgentRewardState:
    agent_id: str
    V_i: int
    sure_items: List[Dict[str, Any]]
    unsure_items: List[Dict[str, Any]]
    judge_decisions: List[Dict[str, Any]]
    E_i_tokens: Set[int]
    Q_i_tokens: Set[int]
    parser_valid: bool = True
    format_valid: bool = True
    span_align_valid: bool = True
    missing_think_end_any: bool = False
    missing_think_end_at_trunc: bool = False


def binary_counts(pred: Set[int], gold: Set[int], num_tokens: int) -> BinaryCounts:
    pred = set(pred or set())
    gold = set(gold or set())
    tp = len(pred & gold)
    fp = len(pred - gold)
    fn = len(gold - pred)
    tn = max(int(num_tokens) - tp - fp - fn, 0)
    return BinaryCounts(TP=tp, TN=tn, FP=fp, FN=fn)


def f_beta(pred: Set[int], gold: Set[int], beta: float, eps: float = EPS) -> float:
    pred = set(pred or set())
    gold = set(gold or set())
    if not pred and not gold:
        return 1.0
    if pred and not gold:
        return 0.0
    counts = binary_counts(pred, gold, max(max(pred | gold) + 1 if (pred or gold) else 0, 1))
    beta2 = beta * beta
    denom = (1.0 + beta2) * counts.TP + beta2 * counts.FN + counts.FP + eps
    return float(((1.0 + beta2) * counts.TP) / denom)


def mcc_eps_from_counts(counts: BinaryCounts, eps: float = EPS) -> float:
    denom = math.sqrt(
        (counts.TP + counts.FP + eps)
        * (counts.TP + counts.FN + eps)
        * (counts.TN + counts.FP + eps)
        * (counts.TN + counts.FN + eps)
    )
    if denom <= 0 or not math.isfinite(denom):
        return 0.0
    value = (counts.TP * counts.TN - counts.FP * counts.FN) / denom
    return float(max(-1.0, min(1.0, value)))


def mcc_hat(pred: Set[int], gold: Set[int], num_tokens: int, eps: float = EPS) -> float:
    pred = set(pred or set())
    gold = set(gold or set())
    if not pred and not gold:
        return 1.0
    if not pred and gold:
        return 0.0
    if pred and not gold:
        return 0.0
    raw = mcc_eps_from_counts(binary_counts(pred, gold, num_tokens), eps=eps)
    return float((raw + 1.0) / 2.0)


def r_sys(pred: Set[int], gold: Set[int], num_tokens: int, eps: float = EPS) -> float:
    return float(0.6 * mcc_hat(pred, gold, num_tokens, eps=eps) + 0.4 * f_beta(pred, gold, beta=1.0, eps=eps))


def r_eff(agent_tokens: Set[int], gold: Set[int], num_tokens: int, eps: float = EPS) -> float:
    return r_sys(agent_tokens, gold, num_tokens, eps=eps)


def r_cand(candidate_tokens: Set[int], gold: Set[int], num_tokens: int, eps: float = EPS) -> float:
    return float(0.6 * mcc_hat(candidate_tokens, gold, num_tokens, eps=eps) + 0.4 * f_beta(candidate_tokens, gold, beta=1.0, eps=eps))


def item_precision(item_tokens: Set[int], gold: Set[int], eps: float = EPS) -> float:
    if not item_tokens:
        return 0.0
    return float(len(set(item_tokens) & set(gold)) / (len(set(item_tokens)) + eps))


def r_item_sure(q: float) -> float:
    return float(2.2 * q - 1.2)


def r_item_unsure(q: float, judge_keep: bool) -> float:
    return float(0.6 * q - 0.25 * (1.0 - q) + (0.15 if judge_keep else 0.0) * (2.0 * q - 1.0))


def budget(mt_tokens: Sequence[str]) -> int:
    return max(1, int(math.ceil(len(list(mt_tokens or [])) / 10.0)))


def budget_penalty(unsure_count: int, mt_tokens: Sequence[str], uses_unsure: bool) -> float:
    if not uses_unsure:
        return 0.0
    b = budget(mt_tokens)
    return float(max(0.0, (float(unsure_count) - b) / float(b)))


def cross_agent_overlap_ratio(agent_tokens: Set[int], other_agent_tokens: Set[int], num_tokens: int) -> float:
    denom = max(int(num_tokens), 1)
    return float(len(set(agent_tokens or set()) & set(other_agent_tokens or set())) / denom)


def duplicate_penalty(items: Sequence[Dict[str, Any]], sample: Dict[str, Any]) -> float:
    token_keys: List[tuple[int, ...]] = []
    for item in items or []:
        toks = tuple(sorted(item_to_token_indices(sample, item)))
        if toks:
            token_keys.append(toks)
    if not token_keys:
        return 0.0
    duplicate_count = len(token_keys) - len(set(token_keys))
    return float(duplicate_count / max(1, len(token_keys)))


def build_agent_reward_state(
    *,
    sample: Dict[str, Any],
    parsed_output: Any,
    judge_decisions: Sequence[Dict[str, Any]],
) -> AgentRewardState:
    sure_items = list(getattr(parsed_output, "sure_items", []) or [])
    unsure_items = list(getattr(parsed_output, "unsure_items", []) or [])
    sure_tokens = aggregate_token_sets(item_to_token_indices(sample, item) for item in sure_items)
    unsure_tokens_all = aggregate_token_sets(item_to_token_indices(sample, item) for item in unsure_items)
    kept_unsure_tokens = aggregate_token_sets(
        item_to_token_indices(sample, decision.get("item") or {})
        for decision in judge_decisions
        if str(decision.get("decision", "") or "").upper() == "RESOLVED_KEEP"
    )
    return AgentRewardState(
        agent_id=str(parsed_output.agent_id),
        V_i=int(parsed_output.V_i),
        sure_items=sure_items,
        unsure_items=unsure_items,
        judge_decisions=[dict(decision) for decision in judge_decisions],
        E_i_tokens=set(sure_tokens | kept_unsure_tokens),
        Q_i_tokens=set(sure_tokens | unsure_tokens_all),
        parser_valid=bool(getattr(parsed_output, "parser_valid", False)),
        format_valid=bool(getattr(parsed_output, "format_valid", False)),
        span_align_valid=bool(getattr(parsed_output, "span_align_valid", False)),
        missing_think_end_any=bool(getattr(parsed_output, "missing_think_end_any", False)),
        missing_think_end_at_trunc=bool(getattr(parsed_output, "missing_think_end_at_trunc", False)),
    )


def compute_item_reward(
    *,
    sample: Dict[str, Any],
    state: AgentRewardState,
    gold_tokens: Set[int],
) -> float:
    role = ROLE_BY_AGENT_ID[state.agent_id]
    values: List[float] = []
    for item in state.sure_items:
        q = item_precision(item_to_token_indices(sample, item), gold_tokens)
        values.append(r_item_sure(q))
    if role.uses_unsure:
        decision_by_index = {
            int(decision.get("local_item_index", idx)): str(decision.get("decision", "") or "").upper()
            for idx, decision in enumerate(state.judge_decisions)
        }
        for idx, item in enumerate(state.unsure_items):
            q = item_precision(item_to_token_indices(sample, item), gold_tokens)
            values.append(r_item_unsure(q, decision_by_index.get(idx) == "RESOLVED_KEEP"))
    return float(sum(values) / max(1, len(state.sure_items) + len(state.unsure_items)))


def compute_rewards_for_candidate_bundle(
    *,
    sample: Dict[str, Any],
    states_by_agent: Mapping[str, AgentRewardState],
    eps: float = EPS,
    duplicate_penalty_weight: float = 0.0,
    missing_think_reward: float = -0.8,
    format_invalid_reward: float = -0.6,
    valid_reward_floor: float = 0.1,
    ignore_missing_think_gate: bool = False,
    reward_weights: Optional[Mapping[str, Mapping[str, float]]] = None,
) -> Dict[str, Dict[str, Any]]:
    mt_tokens = sample_tokens(sample)
    num_tokens = len(mt_tokens)
    gold_tokens = gold_bad_token_indices(sample)
    p_tokens = aggregate_token_sets(state.E_i_tokens for state in states_by_agent.values())
    r_sys_full = r_sys(p_tokens, gold_tokens, num_tokens, eps=eps)
    out: Dict[str, Dict[str, Any]] = {}
    weights = {
        group: {key: float(value) for key, value in values.items()}
        for group, values in DEFAULT_REWARD_WEIGHTS.items()
    }
    for group, values in (reward_weights or {}).items():
        group_key = str(group)
        if group_key not in weights:
            weights[group_key] = {}
        for key, value in (values or {}).items():
            weights[group_key][str(key)] = float(value)

    for agent_id, state in states_by_agent.items():
        role = ROLE_BY_AGENT_ID[agent_id]
        without_tokens = aggregate_token_sets(
            other.E_i_tokens for other_agent, other in states_by_agent.items() if other_agent != agent_id
        )
        other_reported_tokens = aggregate_token_sets(
            other.Q_i_tokens for other_agent, other in states_by_agent.items() if other_agent != agent_id
        )
        R_eff = r_eff(state.E_i_tokens, gold_tokens, num_tokens, eps=eps)
        R_cand = r_cand(state.Q_i_tokens, gold_tokens, num_tokens, eps=eps) if role.uses_unsure else 0.0
        R_item = 0.0
        R_budget = budget_penalty(len(state.unsure_items), mt_tokens, role.uses_unsure)
        R_delta = cross_agent_overlap_ratio(state.Q_i_tokens, other_reported_tokens, num_tokens)
        R_dup = duplicate_penalty([*state.sure_items, *state.unsure_items], sample) * duplicate_penalty_weight

        if role.uses_unsure:
            role_weights = weights["unsure"]
            content_reward = (
                role_weights.get("R_sys", 0.0) * r_sys_full
                + role_weights.get("R_eff", 0.0) * R_eff
                + role_weights.get("R_cand", 0.0) * R_cand
                + role_weights.get("R_delta", 0.0) * R_delta
                + role_weights.get("R_budget", 0.0) * R_budget
                - R_dup
            )
        else:
            role_weights = weights["detect"]
            content_reward = (
                role_weights.get("R_sys", 0.0) * r_sys_full
                + role_weights.get("R_eff", 0.0) * R_eff
                + role_weights.get("R_cand", 0.0) * R_cand
                + role_weights.get("R_delta", 0.0) * R_delta
                + role_weights.get("R_budget", 0.0) * R_budget
                - R_dup
            )
        if state.missing_think_end_any and not bool(ignore_missing_think_gate):
            reward = float(missing_think_reward)
            R_format_gate = reward - float(content_reward)
        elif (not state.parser_valid) or (not state.format_valid) or (not state.span_align_valid) or (not state.V_i):
            reward = float(format_invalid_reward)
            R_format_gate = reward - float(content_reward)
        else:
            reward = float(max(float(valid_reward_floor), float(content_reward)))
            R_format_gate = reward - float(content_reward)

        values = {
            "reward": float(reward),
            "reward_components": {
                "R_sys": float(r_sys_full),
                "R_eff": float(R_eff),
                "R_cand": float(R_cand),
                "R_item": float(R_item),
                "R_budget": float(R_budget),
                "R_dup": float(R_dup),
                "R_delta": float(R_delta),
                "R_content": float(content_reward),
                "R_format_gate": float(R_format_gate),
            },
            "E_i_tokens": sorted(int(idx) for idx in state.E_i_tokens),
            "Q_i_tokens": sorted(int(idx) for idx in state.Q_i_tokens),
            "P_tokens": sorted(int(idx) for idx in p_tokens),
            "P_without_i_tokens": sorted(int(idx) for idx in without_tokens),
            "gold_bad_tokens": sorted(int(idx) for idx in gold_tokens),
        }
        for value in [values["reward"], *values["reward_components"].values()]:
            if not math.isfinite(float(value)):
                raise FloatingPointError(f"Non-finite reward value for {agent_id}: {values}")
        out[agent_id] = values
    return out


def compute_group_advantages(records: Sequence[Dict[str, Any]], normalize_by_std: bool = True) -> Dict[str, float]:
    by_key: Dict[str, List[Dict[str, Any]]] = {}
    for record in records:
        by_key.setdefault(str(record["group_key"]), []).append(record)
    advantages: Dict[str, float] = {}
    for group_records in by_key.values():
        rewards = [float(record["reward"]) for record in group_records]
        mean = sum(rewards) / max(1, len(rewards))
        variance = sum((reward - mean) ** 2 for reward in rewards) / max(1, len(rewards))
        std = math.sqrt(max(0.0, variance))
        for record, reward in zip(group_records, rewards):
            if normalize_by_std and std > EPS:
                adv = (reward - mean) / (std + EPS)
            else:
                adv = reward - mean
            if not math.isfinite(adv):
                raise FloatingPointError(f"Non-finite advantage for group {record['group_key']}")
            advantages[str(record["record_id"])] = float(adv)
    return advantages


def validate_group_structure(records: Sequence[Dict[str, Any]], expected_k: int) -> Dict[str, Any]:
    groups: Dict[str, List[Dict[str, Any]]] = {}
    for record in records:
        groups.setdefault(str(record["group_key"]), []).append(record)
    bad_groups: List[Dict[str, Any]] = []
    zero_variance = 0
    for key, group_records in groups.items():
        example_ids = {str(record["example_id"]) for record in group_records}
        agent_ids = {str(record["agent_id"]) for record in group_records}
        rewards = [float(record["reward"]) for record in group_records]
        if len(set(rewards)) <= 1:
            zero_variance += 1
        if len(group_records) != expected_k or len(example_ids) != 1 or len(agent_ids) != 1:
            bad_groups.append(
                {
                    "group_key": key,
                    "size": len(group_records),
                    "example_ids": sorted(example_ids),
                    "agent_ids": sorted(agent_ids),
                }
            )
    return {
        "group_count": len(groups),
        "bad_group_count": len(bad_groups),
        "bad_groups": bad_groups[:20],
        "zero_reward_variance_group_count": zero_variance,
    }
