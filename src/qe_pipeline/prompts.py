from __future__ import annotations

import json
import os
from typing import Dict, Optional, Sequence, Set


def load_prompt_templates(config_path: str, roles: Optional[Sequence[str]] = None) -> Dict[str, str]:
    with open(config_path, "r", encoding="utf-8") as f:
        config_obj = json.load(f)

    if not isinstance(config_obj, list):
        raise ValueError(f"Prompt config must be a JSON list: {config_path}")

    config_dir = os.path.dirname(os.path.abspath(config_path))
    role_to_template: Dict[str, str] = {}
    wanted_roles: Optional[Set[str]] = None
    if roles is not None:
        wanted_roles = {str(role).strip() for role in roles if str(role).strip()}
    for item in config_obj:
        if not isinstance(item, dict):
            continue
        role = str(item.get("role", "")).strip()
        prompt_file = str(item.get("prompt_file", "")).strip()
        if not role or not prompt_file:
            continue
        if wanted_roles is not None and role not in wanted_roles:
            continue
        prompt_path = prompt_file if os.path.isabs(prompt_file) else os.path.join(config_dir, prompt_file)
        with open(prompt_path, "r", encoding="utf-8") as pf:
            role_to_template[role] = pf.read().strip()
    return role_to_template


def load_prompt_template(path: str) -> str:
    with open(path, "r", encoding="utf-8") as f:
        return f.read().strip()


def render_prompt(template: str, replacements: Dict[str, str]) -> str:
    rendered = template
    for key, value in replacements.items():
        rendered = rendered.replace("{" + key + "}", value)
    return rendered
