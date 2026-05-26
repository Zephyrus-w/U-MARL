from __future__ import annotations

from pathlib import Path

SAMPLE_ID_KEYS = ("sample_id", "id", "uid", "index", "idx")

AGENT_SPECS = [
    {
        "agent_id": "omission",
        "role_name": "Omission Agent",
        "config_role": "Omission Agent",
        "agent_tag": "omission",
    },
    {
        "agent_id": "grammatical",
        "role_name": "Grammatical Error Agent",
        "config_role": "Grammatical Error Agent",
        "agent_tag": "grammatical",
    },
    {
        "agent_id": "factual",
        "role_name": "Factual Error Agent",
        "config_role": "Factual Error Agent",
        "agent_tag": "fact",
    },
    {
        "agent_id": "term",
        "role_name": "Term Agent",
        "config_role": "Term Agent",
        "agent_tag": "terminology",
    },
    {
        "agent_id": "loanword",
        "role_name": "Loanword Agent",
        "config_role": "Loanword Agent",
        "agent_tag": "loanword",
    },
]

AGENT_SPEC_BY_ID = {spec["agent_id"]: spec for spec in AGENT_SPECS}
UNSURE_AGENT_IDS = {"factual", "term", "loanword"}
FILTER_ROLE = "Search Result Filter Agent"

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROMPTS_DIR = PROJECT_ROOT / "prompts"

DEFAULT_PROMPT_CONFIG_PATH = str(PROMPTS_DIR / "agent_prompts.jsonl")
DEFAULT_QUERYLESS_PROMPT_PATH = str(PROMPTS_DIR / "direct_judge.txt")
DEFAULT_ADVANCED_PROMPT_PATH = str(PROMPTS_DIR / "query_for_an_advanced_llm.txt")

SYSTEM_PROMPT = (
    "You are a strict machine translation quality evaluation assistant. "
    "Follow user prompt format exactly."
)

MODE_NO_API = "no_api"
MODE_ONLY_API = "only_api"
MODE_INCLUDE_API = "include_api"
VALID_MODES = (MODE_NO_API, MODE_ONLY_API, MODE_INCLUDE_API)
LOCAL_PENDING_STATUSES = {"pending_primary", "pending_search", "pending_judger"}

MAX_PARSE_ATTEMPTS = 3
DEFAULT_ADVANCED_SAVE_EVERY = 1
DEFAULT_ADVANCED_BATCH_ENDPOINT = "/v1/chat/completions"
DEFAULT_ADVANCED_BATCH_COMPLETION_WINDOW = "24h"
DEFAULT_ADVANCED_BATCH_POLL_INTERVAL_SEC = 60
DEFAULT_ADVANCED_BATCH_MAX_WAIT_SEC = 86400
DEFAULT_ADVANCED_BATCH_MAX_REQUESTS = 50000
