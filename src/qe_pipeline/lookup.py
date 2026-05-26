from __future__ import annotations

import json
from typing import Any, Dict, Tuple

from search_marathi_dicts import (
    detect_language,
    lookup_english,
    lookup_marathi,
    normalize_english,
    normalize_marathi,
    normalize_text,
    strip_outer_quotes,
)


class LookupCache:
    def __init__(self) -> None:
        self._cache: Dict[Tuple[str, str, bool], Dict[str, Any]] = {}

    def lookup(self, query: str, exact_only: bool) -> Dict[str, Any]:
        cleaned = strip_outer_quotes(normalize_text(query))
        language = detect_language(cleaned)
        normalized = normalize_marathi(cleaned) if language == "mr" else normalize_english(cleaned)
        if not normalized:
            return {"FOUND": False}

        key = (language, normalized, bool(exact_only))
        cached = self._cache.get(key)
        if cached is not None:
            return dict(cached)

        if language == "mr":
            result = lookup_marathi(normalized, exact_only=exact_only)
        else:
            result = lookup_english(normalized, exact_only=exact_only)
        if not isinstance(result, dict):
            result = {"FOUND": False}
        self._cache[key] = dict(result)
        return dict(result)


def build_lookup_detail(cache: LookupCache, query: str) -> Dict[str, Any]:
    cleaned = strip_outer_quotes(normalize_text(query))
    language = detect_language(cleaned)
    normalized = normalize_marathi(cleaned) if language == "mr" else normalize_english(cleaned)

    exact_result = cache.lookup(cleaned, exact_only=True) if normalized else {"FOUND": False}
    exact_hit = bool(exact_result.get("FOUND"))
    final_result = exact_result if exact_hit else (cache.lookup(cleaned, exact_only=False) if normalized else {"FOUND": False})
    hit = bool(final_result.get("FOUND"))

    if exact_hit:
        hit_type = "exact"
    elif hit:
        hit_type = "non_exact"
    else:
        hit_type = "none"

    return {
        "query": cleaned,
        "normalized_query": normalized,
        "language": language,
        "exact_hit": exact_hit,
        "hit": hit,
        "hit_type": hit_type,
        "exact_result": exact_result,
        "result": final_result,
    }


def choose_item_hit_bucket(src_lookup: Dict[str, Any], mt_lookup: Dict[str, Any]) -> str:
    if bool(src_lookup.get("exact_hit")) or bool(mt_lookup.get("exact_hit")):
        return "exact"
    if bool(src_lookup.get("hit")) or bool(mt_lookup.get("hit")):
        return "non_exact"
    return "none"


def format_lookup_evidence(src_lookup: Dict[str, Any], mt_lookup: Dict[str, Any]) -> str:
    blocks = []
    for side_name, info in (("error_src", src_lookup), ("error_mt", mt_lookup)):
        result_payload = info.get("result", {}) or {}
        if isinstance(result_payload, dict):
            result_payload = {k: v for k, v in result_payload.items() if str(k).upper() != "FOUND"}
        blocks.append(
            "\n".join(
                [
                    f"<lookup side=\"{side_name}\">",
                    f"<query>{info.get('query', '')}</query>",
                    f"<language>{info.get('language', '')}</language>",
                    f"<hit>{'YES' if bool(info.get('hit')) else 'NO'}</hit>",
                    f"<hit_type>{info.get('hit_type', 'none')}</hit_type>",
                    f"<result>{json.dumps(result_payload if bool(info.get('hit')) else {'FOUND': False}, ensure_ascii=False, sort_keys=True)}</result>",
                    "</lookup>",
                ]
            )
        )
    return "\n\n".join(blocks)
