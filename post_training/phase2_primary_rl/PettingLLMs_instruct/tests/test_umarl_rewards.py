from __future__ import annotations

import math

from umarl_rl.rewards import (
    AgentRewardState,
    budget_penalty,
    clipped_delta,
    compute_group_advantages,
    compute_rewards_for_candidate_bundle,
    f_beta,
    mcc_hat,
    r_cand,
    r_eff,
    r_sys,
    validate_group_structure,
)


def sample():
    return {
        "sample_id": "x",
        "src": "a b",
        "mt": "अ ब क ड",
        "mt_tok_list": ["अ", "ब", "क", "ड"],
        "tags_list": ["OK", "BAD", "OK", "BAD"],
    }


def test_f_beta_edges():
    assert f_beta(set(), set(), beta=0.5) == 1.0
    assert f_beta({1}, set(), beta=0.5) == 0.0
    assert f_beta({1, 3}, {1, 3}, beta=0.5) > 0.99


def test_mcc_hat_edges():
    assert mcc_hat(set(), set(), 4) == 1.0
    assert mcc_hat(set(), {1}, 4) == 0.0
    assert mcc_hat({1}, set(), 4) == 0.0
    assert 0.0 <= mcc_hat({1}, {1}, 4) <= 1.0


def test_reward_components_no_nan():
    s = sample()
    states = {
        "omission": AgentRewardState("omission", 1, [], [], [], {1}, {1}),
        "grammatical": AgentRewardState("grammatical", 1, [], [], [], set(), set()),
        "factual": AgentRewardState("factual", 1, [], [{"error_mt": "ड"}], [{"local_item_index": 0, "decision": "RESOLVED_KEEP", "item": {"error_mt": "ड"}}], {3}, {3}),
        "term": AgentRewardState("term", 1, [], [], [], set(), set()),
        "loanword": AgentRewardState("loanword", 1, [], [], [], set(), set()),
    }
    rewards = compute_rewards_for_candidate_bundle(sample=s, states_by_agent=states)
    assert set(rewards) == set(states)
    for item in rewards.values():
        assert math.isfinite(item["reward"])
        for value in item["reward_components"].values():
            assert math.isfinite(value)


def test_named_components():
    gold = {1, 3}
    assert math.isfinite(r_sys({1}, gold, 4))
    assert math.isfinite(r_eff({1}, gold, 4))
    assert math.isfinite(r_cand({1, 2}, gold, 4))
    assert -1.0 <= clipped_delta(0.9, 0.1) <= 1.0
    assert budget_penalty(99, ["a"] * 20, True) > 0.0


def test_agentwise_group_validation_and_advantage():
    records = []
    for agent in [1, 2]:
        for cand, reward in enumerate([0.0, 1.0, 2.0, 3.0]):
            records.append(
                {
                    "record_id": f"x::{agent}::{cand}",
                    "group_key": f"x::{agent}::0",
                    "example_id": "x",
                    "agent_id": agent,
                    "reward": reward,
                }
            )
    report = validate_group_structure(records, expected_k=4)
    assert report["bad_group_count"] == 0
    adv = compute_group_advantages(records)
    assert len(adv) == len(records)
    assert all(math.isfinite(v) for v in adv.values())

