from __future__ import annotations

import math
import unicodedata

from umarl_rl.env import GenerationResult, UMARLRolloutEnvironment
from umarl_rl.parsing import parse_primary_response, render_direct_judge_prompt, spans_to_token_indices
from umarl_rl.rewards import AgentRewardState, compute_rewards_for_candidate_bundle
from umarl_rl.roles import ROLE_BY_AGENT_ID, ROLE_SPECS


def base_sample():
    return {
        "sample_id": "idx_0",
        "src": "alpha beta gamma",
        "mt": "अ ब क ड",
        "mt_tok_list": ["अ", "ब", "क", "ड"],
        "tags_list": ["OK", "BAD", "OK", "BAD"],
    }


def test_instruct_primary_parsers_accept_no_reason_no_think():
    sample = base_sample()
    responses = {
        "omission": "Missing content: YES\n<miss>beta</miss><structural>ब</structural>",
        "grammatical": "Grammatical error: YES\n<error>ब</error>",
        "factual": "Fact consistency error: YES\n<sure><error_src>beta</error_src><error_mt>ब</error_mt></sure>\n<unsure><error_src>gamma</error_src><error_mt>ड</error_mt></unsure>",
        "term": "Term error: Yes\n<sure><error_src>beta</error_src><error_mt>ब</error_mt></sure>\n<unsure><error_src>gamma</error_src><error_mt>ड</error_mt></unsure>",
        "loanword": "Final judgement:\nLoanword error: Yes\n<sure><error_src>beta</error_src><error_mt>ब</error_mt></sure>\n<unsure><error_src>gamma</error_src><error_mt>ड</error_mt></unsure>",
    }
    for role in ROLE_SPECS:
        parsed = parse_primary_response(
            sample=sample,
            role=role,
            raw_response=responses[role.agent_id],
            thinking="no",
            parser_profile="instruct_no_reason",
            finish_reason="stop",
            generated_token_count=16,
        )
        assert parsed.parser_valid, (role.agent_id, parsed.parse_errors)
        assert parsed.format_valid, role.agent_id
        assert parsed.span_align_valid, (role.agent_id, parsed.span_grounding_errors)
        assert parsed.V_i == 1
        assert parsed.missing_think_end_any is False


def test_direct_judge_prompt_omits_reason():
    prompt = render_direct_judge_prompt(
        "{unsure_item}",
        base_sample(),
        ROLE_BY_AGENT_ID["factual"],
        {"error_src": "gamma", "error_mt": "ड", "reason": "old reason"},
    )
    assert "<agent>" in prompt and "<unsure>" in prompt
    assert "<error_src>gamma</error_src>" in prompt
    assert "<error_mt>ड</error_mt>" in prompt
    assert "<reason>" not in prompt


def test_instruct_reward_gate_invalid_minus_one_valid_floor_zero():
    sample = base_sample()
    invalid = {
        role.agent_id: AgentRewardState(
            agent_id=role.agent_id,
            V_i=0,
            sure_items=[],
            unsure_items=[],
            judge_decisions=[],
            E_i_tokens=set(),
            Q_i_tokens=set(),
            parser_valid=False,
            format_valid=False,
            span_align_valid=False,
            missing_think_end_any=True,
        )
        for role in ROLE_SPECS
    }
    invalid_rewards = compute_rewards_for_candidate_bundle(
        sample=sample,
        states_by_agent=invalid,
        missing_think_reward=-0.8,
        format_invalid_reward=-1.0,
        valid_reward_floor=0.0,
        ignore_missing_think_gate=True,
    )
    assert all(item["reward"] == -1.0 for item in invalid_rewards.values())

    valid = {
        role.agent_id: AgentRewardState(
            agent_id=role.agent_id,
            V_i=1,
            sure_items=[],
            unsure_items=[],
            judge_decisions=[],
            E_i_tokens=set(),
            Q_i_tokens=set(),
            parser_valid=True,
            format_valid=True,
            span_align_valid=True,
            missing_think_end_any=False,
        )
        for role in ROLE_SPECS
    }
    valid_rewards = compute_rewards_for_candidate_bundle(
        sample=sample,
        states_by_agent=valid,
        format_invalid_reward=-1.0,
        valid_reward_floor=0.0,
        ignore_missing_think_gate=True,
    )
    assert all(math.isfinite(item["reward"]) and item["reward"] >= 0.0 for item in valid_rewards.values())


def test_unicode_nfc_span_alignment():
    composed = unicodedata.normalize("NFC", "र\u093cस्ता")
    decomposed = unicodedata.normalize("NFD", composed)
    assert composed != decomposed
    sample = {
        "sample_id": "unicode",
        "src": "fort",
        "mt": f"{composed} चांगला आहे",
        "mt_tok_list": [composed, "चांगला", "आहे"],
        "tags_list": ["BAD", "OK", "OK"],
    }
    assert spans_to_token_indices(sample, [decomposed]) == {0}
