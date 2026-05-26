from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List


@dataclass(frozen=True)
class RoleSpec:
    numeric_id: int
    agent_id: str
    role_name: str
    config_role: str
    adapter_name: str
    uses_unsure: bool


ROLE_SPECS: List[RoleSpec] = [
    RoleSpec(1, "omission", "omission", "Omission Agent", "omission", False),
    RoleSpec(2, "grammatical", "grammar", "Grammatical Error Agent", "grammar", False),
    RoleSpec(3, "factual", "factual", "Factual Error Agent", "factual", True),
    RoleSpec(4, "term", "terminology", "Term Agent", "terminology", True),
    RoleSpec(5, "loanword", "loanword", "Loanword Agent", "loanword", True),
]

ROLE_BY_AGENT_ID: Dict[str, RoleSpec] = {spec.agent_id: spec for spec in ROLE_SPECS}
ROLE_BY_NAME: Dict[str, RoleSpec] = {spec.role_name: spec for spec in ROLE_SPECS}
ROLE_BY_NUMERIC_ID: Dict[int, RoleSpec] = {spec.numeric_id: spec for spec in ROLE_SPECS}


def iter_agent_ids() -> Iterable[str]:
    return (spec.agent_id for spec in ROLE_SPECS)


def iter_role_names() -> Iterable[str]:
    return (spec.role_name for spec in ROLE_SPECS)


def group_key(example_id: str, agent_id: str, turn_id: int = 0) -> str:
    return f"{example_id}::{agent_id}::{int(turn_id)}"

