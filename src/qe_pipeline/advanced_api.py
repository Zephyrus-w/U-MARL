from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from typing import Any, Dict, Optional

from openai import OpenAI

from .common import str2bool
from .constants import (
    DEFAULT_ADVANCED_BATCH_COMPLETION_WINDOW,
    DEFAULT_ADVANCED_BATCH_ENDPOINT,
    DEFAULT_ADVANCED_BATCH_MAX_REQUESTS,
    DEFAULT_ADVANCED_BATCH_MAX_WAIT_SEC,
    DEFAULT_ADVANCED_BATCH_POLL_INTERVAL_SEC,
)


@dataclass
class AdvancedAPIConfig:
    api_style: str
    base_url: str
    api_key: str
    model_name: str
    system_prompt: str
    reasoning_effort: str
    verbosity: str
    use_batch_api: bool
    batch_endpoint: str
    batch_completion_window: str
    batch_poll_interval_sec: int
    batch_max_wait_sec: int
    batch_max_requests: int

    @property
    def configured(self) -> bool:
        return bool(self.api_style and self.base_url and self.api_key and self.model_name)

    def public_dict(self) -> Dict[str, Any]:
        payload = asdict(self)
        payload["api_key"] = "***" if self.api_key else ""
        payload["configured"] = self.configured
        return payload


def resolve_advanced_api_config(args: Any) -> AdvancedAPIConfig:
    default_api_style = "chat_completions"
    default_base_url = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    default_api_key = ""
    default_model_name = "qwen3.5-plus"
    default_system_prompt = "You are a helpful assistant."
    default_reasoning_effort = "medium"
    default_verbosity = "low"
    default_use_batch_api = True
    default_batch_endpoint = DEFAULT_ADVANCED_BATCH_ENDPOINT
    default_batch_completion_window = DEFAULT_ADVANCED_BATCH_COMPLETION_WINDOW
    default_batch_poll_interval_sec = DEFAULT_ADVANCED_BATCH_POLL_INTERVAL_SEC
    default_batch_max_wait_sec = DEFAULT_ADVANCED_BATCH_MAX_WAIT_SEC
    default_batch_max_requests = DEFAULT_ADVANCED_BATCH_MAX_REQUESTS

    api_style = str(
        getattr(args, "advanced_api_style", "")
        or os.getenv("QE_ADVANCED_API_STYLE", "")
        or default_api_style
    ).strip()
    base_url = str(
        getattr(args, "advanced_base_url", "")
        or os.getenv("QE_ADVANCED_API_BASE_URL", "")
        or default_base_url
    ).strip()
    api_key = str(
        getattr(args, "advanced_api_key", "")
        or os.getenv("QE_ADVANCED_API_KEY", "")
        or default_api_key
    ).strip()
    model_name = str(
        getattr(args, "advanced_model_name", "")
        or os.getenv("QE_ADVANCED_MODEL_NAME", "")
        or default_model_name
    ).strip()
    system_prompt = str(
        getattr(args, "advanced_system_prompt", "")
        or os.getenv("QE_ADVANCED_SYSTEM_PROMPT", "")
        or default_system_prompt
    ).strip()
    reasoning_effort = str(
        getattr(args, "advanced_reasoning_effort", "")
        or os.getenv("QE_ADVANCED_REASONING_EFFORT", "")
        or default_reasoning_effort
    ).strip()
    verbosity = str(
        getattr(args, "advanced_verbosity", "")
        or os.getenv("QE_ADVANCED_VERBOSITY", "")
        or default_verbosity
    ).strip()
    use_batch_api = str2bool(
        getattr(args, "advanced_batch_api", "")
        or os.getenv("QE_ADVANCED_BATCH_API", "")
        or str(default_use_batch_api)
    )
    batch_endpoint = str(
        getattr(args, "advanced_batch_endpoint", "")
        or os.getenv("QE_ADVANCED_BATCH_ENDPOINT", "")
        or default_batch_endpoint
    ).strip()
    batch_completion_window = str(
        getattr(args, "advanced_batch_completion_window", "")
        or os.getenv("QE_ADVANCED_BATCH_COMPLETION_WINDOW", "")
        or default_batch_completion_window
    ).strip()
    try:
        batch_poll_interval_sec = int(
            getattr(args, "advanced_batch_poll_interval_sec", 0)
            or os.getenv("QE_ADVANCED_BATCH_POLL_INTERVAL_SEC", "")
            or default_batch_poll_interval_sec
        )
    except Exception:
        batch_poll_interval_sec = default_batch_poll_interval_sec
    try:
        batch_max_wait_sec = int(
            getattr(args, "advanced_batch_max_wait_sec", 0)
            or os.getenv("QE_ADVANCED_BATCH_MAX_WAIT_SEC", "")
            or default_batch_max_wait_sec
        )
    except Exception:
        batch_max_wait_sec = default_batch_max_wait_sec
    try:
        batch_max_requests = int(
            getattr(args, "advanced_batch_max_requests", 0)
            or os.getenv("QE_ADVANCED_BATCH_MAX_REQUESTS", "")
            or default_batch_max_requests
        )
    except Exception:
        batch_max_requests = default_batch_max_requests

    return AdvancedAPIConfig(
        api_style=api_style,
        base_url=base_url,
        api_key=api_key,
        model_name=model_name,
        system_prompt=system_prompt,
        reasoning_effort=reasoning_effort,
        verbosity=verbosity,
        use_batch_api=use_batch_api,
        batch_endpoint=batch_endpoint,
        batch_completion_window=batch_completion_window,
        batch_poll_interval_sec=max(1, batch_poll_interval_sec),
        batch_max_wait_sec=max(1, batch_max_wait_sec),
        batch_max_requests=max(1, batch_max_requests),
    )


def build_advanced_client(config: AdvancedAPIConfig) -> Optional[OpenAI]:
    if not config.configured:
        return None
    return OpenAI(api_key=config.api_key, base_url=config.base_url)


def normalize_chat_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, dict):
                text = part.get("text")
                if isinstance(text, str):
                    parts.append(text)
        return "".join(parts)
    return str(content or "")


def call_advanced_model(client: OpenAI, config: AdvancedAPIConfig, user_prompt: str) -> str:
    if config.api_style == "responses":
        result = client.responses.create(
            model=config.model_name,
            input=user_prompt,
            reasoning={"effort": config.reasoning_effort or "minimal"},
            text={"verbosity": config.verbosity or "low"},
        )
        return str(getattr(result, "output_text", "") or "")

    if config.api_style == "chat_completions":
        completion = client.chat.completions.create(
            model=config.model_name,
            messages=[
                {"role": "system", "content": config.system_prompt or "You are a helpful assistant."},
                {"role": "user", "content": user_prompt},
            ],
        )
        if not completion.choices:
            return ""
        return normalize_chat_content(completion.choices[0].message.content)

    raise ValueError(
        "Unsupported advanced api_style. "
        "Please set QE_ADVANCED_API_STYLE or --advanced_api_style to "
        "'responses' or 'chat_completions'."
    )
