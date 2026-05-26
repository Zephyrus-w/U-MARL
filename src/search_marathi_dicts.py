#!/usr/bin/env python3

import argparse
import json
import re
import unicodedata
from pathlib import Path


JSONL_DIR = Path(__file__).resolve().parent.parent / "dicts"

STARDICT_VAZE = JSONL_DIR / "vaze.jsonl"
STARDICT_MOLESWORTH = JSONL_DIR / "molesworth.jsonl"
KAIKKI = JSONL_DIR / "kaikki.normalized.jsonl"
ANUVAAD_NOUNS = JSONL_DIR / "anuvaad.nouns.en-mr.jsonl"
ANUVAAD_LEGAL = JSONL_DIR / "anuvaad.legal_terms.en-mr.jsonl"

SEARCH_ORDER = [
    ("kaikki", KAIKKI),
    ("stardict-vaze", STARDICT_VAZE),
    ("stardict-molesworth", STARDICT_MOLESWORTH),
    ("anuvaad-nouns", ANUVAAD_NOUNS),
    ("anuvaad-legal", ANUVAAD_LEGAL),
]

MAX_EXAMPLE_CHARS = 220
MAX_DEFINITION_WORDS = 30
MAX_EXTENSION_PHRASE_WORDS = 6

DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
LATIN_RE = re.compile(r"[A-Za-z]")
MULTISPACE_RE = re.compile(r"\s+")
OUTER_QUOTES_RE = re.compile(r"^[\"'“”‘’`]+|[\"'“”‘’`]+$")
ARTICLE_RE = re.compile(r"^(?:a|an|the)\s+", re.IGNORECASE)
EN_TOKEN_BOUNDARY_TEMPLATE = r"(?<![A-Za-z0-9]){query}(?![A-Za-z0-9])"
POS_PREFIX_RE = re.compile(
    r"^(?:n|adj|a|ad|adv|v i|v t|vi|vt|v|pron|prep|conj|intj|interj|m|f)\b\.?\s*",
    re.IGNORECASE,
)
LEADING_NUMBER_RE = re.compile(r"^\d+\s*")
LEADING_PARENS_RE = re.compile(r"^\([^)]*\)\s*")
STARDICT_POS_PREFIX_RE = re.compile(
    r"^(?:\([^)]*\)\s*)*(v i|v t|vi|vt|adj|adv|ad|prep|pron|conj|intj|interj|n|a|v)\b\.?\s*",
    re.IGNORECASE,
)
STARDICT_EXAMPLE_RE = re.compile(r"\bEx\.\s*(.+?)(?=(?:\s+\d+\s)|$)")

STARDICT_POS_MAP = {
    "n": "noun",
    "a": "adjective",
    "adj": "adjective",
    "ad": "adverb",
    "adv": "adverb",
    "v": "verb",
    "v i": "verb",
    "vi": "verb",
    "v t": "verb",
    "vt": "verb",
    "pron": "pronoun",
    "prep": "preposition",
    "conj": "conjunction",
    "intj": "interjection",
    "interj": "interjection",
}

KAIKKI_GENDER_TAGS = {"masculine", "feminine", "neuter"}


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text or "")
    text = MULTISPACE_RE.sub(" ", text).strip()
    return text


def strip_outer_quotes(text: str) -> str:
    return OUTER_QUOTES_RE.sub("", text).strip()


def normalize_marathi(text: str) -> str:
    return normalize_text(text)


def normalize_english(text: str) -> str:
    text = normalize_text(text).casefold()
    text = text.strip(" .,:;!?()[]{}<>\"'")
    text = ARTICLE_RE.sub("", text)
    text = MULTISPACE_RE.sub(" ", text).strip()
    return text


def truncate(text: str, limit: int) -> str:
    text = normalize_text(text)
    if len(text) <= limit:
        return text
    return text[: limit - 1].rstrip() + "…"


def word_count(text: str) -> int:
    return len(re.findall(r"\S+", normalize_text(text)))


def definition_allowed(definition: str) -> bool:
    return bool(definition) and word_count(definition) <= MAX_DEFINITION_WORDS


def extension_phrase_allowed(phrase: str) -> bool:
    return bool(phrase) and word_count(phrase) <= MAX_EXTENSION_PHRASE_WORDS


def dedupe_keep_order(items):
    seen = set()
    out = []
    for item in items:
        marker = json.dumps(item, ensure_ascii=False, sort_keys=True) if isinstance(item, (dict, list)) else item
        if marker in seen:
            continue
        seen.add(marker)
        out.append(item)
    return out


def detect_language(query: str) -> str:
    if DEVANAGARI_RE.search(query):
        return "mr"
    if LATIN_RE.search(query):
        return "en"
    return "en"


def iter_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            yield line_number, json.loads(line)


def english_contains_word(candidate: str, query_norm: str) -> bool:
    raw = normalize_text(candidate)
    if not raw:
        return False
    pattern = re.compile(EN_TOKEN_BOUNDARY_TEMPLATE.format(query=re.escape(query_norm)), re.IGNORECASE)
    return bool(pattern.search(raw))


def split_english_variants(text: str):
    cleaned = normalize_text(text)
    if not cleaned:
        return []

    variants = [cleaned]
    comma_parts = [part.strip() for part in re.split(r"[;,/]", cleaned) if part.strip()]
    variants.extend(comma_parts)

    return dedupe_keep_order([variant for variant in variants if LATIN_RE.search(variant)])


def stardict_body(definition: str) -> str:
    definition = normalize_text(definition)
    match = LATIN_RE.search(definition)
    if not match:
        return definition
    return definition[match.start() :]


def extract_stardict_english_phrases(definition: str):
    body = stardict_body(definition)
    segments = re.split(r"[.|;]| \| ", body)
    phrases = []

    for segment in segments:
        segment = normalize_text(segment)
        if not segment:
            continue
        segment = LEADING_NUMBER_RE.sub("", segment)
        segment = POS_PREFIX_RE.sub("", segment)
        segment = LEADING_PARENS_RE.sub("", segment)
        segment = segment.strip(" -,:;.")
        if not LATIN_RE.search(segment):
            continue
        phrases.extend(split_english_variants(segment))

    return dedupe_keep_order(phrases)


def extract_stardict_pos(definition: str):
    body = stardict_body(definition)
    match = STARDICT_POS_PREFIX_RE.match(body)
    if not match:
        return []
    mapped = STARDICT_POS_MAP.get(match.group(1).lower())
    return [mapped] if mapped else []


def extract_stardict_example(definition: str):
    match = STARDICT_EXAMPLE_RE.search(definition)
    if not match:
        return None
    example = normalize_text(match.group(1))
    if not example:
        return None
    return truncate(example, MAX_EXAMPLE_CHARS)


def full_stardict_definition(definition: str) -> str:
    return normalize_text(definition)


def useful_kaikki_forms(forms):
    useful = []
    for form in forms or []:
        value = normalize_text(form.get("form"))
        if not value:
            continue
        tags = set(form.get("tags") or [])
        if "table-tags" in tags or "inflection-template" in tags or "class" in tags:
            continue
        if value.startswith("Oblique Note:") or value.startswith("Locative Note:") or value.startswith("There is no space"):
            continue
        useful.append(form)
    return useful


def extract_kaikki_gender(record: dict):
    tags = []
    for sense in record.get("senses") or []:
        for tag in sense.get("tags") or []:
            if tag in KAIKKI_GENDER_TAGS:
                tags.append(tag)
    return dedupe_keep_order(tags)


def extract_kaikki_example(record: dict):
    for sense in record.get("senses") or []:
        for example in sense.get("examples") or []:
            text = normalize_text(example.get("text"))
            translation = normalize_text(example.get("translation") or example.get("english"))
            if text and translation:
                return truncate(f"{text} | {translation}", MAX_EXAMPLE_CHARS)
            if text:
                return truncate(text, MAX_EXAMPLE_CHARS)
    return None


def full_kaikki_definition(record: dict):
    glosses = dedupe_keep_order(record.get("glosses") or [])
    if glosses:
        return "; ".join(glosses)
    sense_glosses = []
    for sense in record.get("senses") or []:
        sense_glosses.extend(sense.get("glosses") or [])
    sense_glosses = dedupe_keep_order(sense_glosses)
    if sense_glosses:
        return "; ".join(sense_glosses)
    return None


def english_candidates_from_kaikki(record: dict):
    candidates = []
    candidates.extend(record.get("glosses") or [])
    for sense in record.get("senses") or []:
        candidates.extend(sense.get("glosses") or [])
        candidates.extend(sense.get("raw_glosses") or [])

    exploded = []
    for candidate in candidates:
        exploded.extend(split_english_variants(candidate))
    return dedupe_keep_order(exploded)


def match_rank_exact_english(candidate: str, query_norm: str):
    candidate_norm = normalize_english(candidate)
    if not candidate_norm:
        return 99
    if candidate_norm == query_norm:
        return 0
    return 99


def build_found_result(source_name: str, word: str, definition: str, pos=None, tags=None, example=None):
    definition = normalize_text(definition)
    if not definition_allowed(definition):
        return None
    result = {
        "FOUND": True,
        "dict": source_name,
        "word": word,
        "definition": definition,
    }
    if pos:
        result["pos"] = pos
    if tags:
        result["tags"] = tags
    if example:
        result["example"] = truncate(example, MAX_EXAMPLE_CHARS)
    return result


def search_stardict_marathi_exact(source_name: str, path: Path, query_norm: str):
    best = None

    for line_number, record in iter_jsonl(path):
        word_norm = normalize_marathi(record.get("word"))
        aliases = [normalize_marathi(alias) for alias in (record.get("aliases") or [])]
        matched_on_word = word_norm == query_norm
        matched_on_alias = query_norm in aliases
        if not matched_on_word and not matched_on_alias:
            continue

        rank = 0 if matched_on_word else 1
        candidate = {
            "rank": rank,
            "line_number": line_number,
            "result": build_found_result(
                source_name=source_name,
                word=record["word"],
                definition=full_stardict_definition(record.get("definition", "")),
                pos=", ".join(extract_stardict_pos(record.get("definition", ""))) or None,
                example=extract_stardict_example(record.get("definition", "")),
            ),
        }
        if candidate["result"] is None:
            continue
        if best is None or (candidate["rank"], candidate["line_number"]) < (best["rank"], best["line_number"]):
            best = candidate

    return best["result"] if best else None


def search_stardict_english_exact(source_name: str, path: Path, query_norm: str):
    best = None

    for line_number, record in iter_jsonl(path):
        phrases = extract_stardict_english_phrases(record.get("definition", ""))
        ranks = [match_rank_exact_english(phrase, query_norm) for phrase in phrases]
        if not ranks or min(ranks) > 0:
            continue

        best_phrase = min((phrase for phrase in phrases if match_rank_exact_english(phrase, query_norm) == 0), key=len)
        candidate = {
            "rank": (0, len(best_phrase), len(record["word"])),
            "line_number": line_number,
            "result": build_found_result(
                source_name=source_name,
                word=record["word"],
                definition=full_stardict_definition(record.get("definition", "")),
                pos=", ".join(extract_stardict_pos(record.get("definition", ""))) or None,
                example=extract_stardict_example(record.get("definition", "")),
            ),
        }
        if candidate["result"] is None:
            continue
        if best is None or (candidate["rank"], candidate["line_number"]) < (best["rank"], best["line_number"]):
            best = candidate

    return best["result"] if best else None


def search_kaikki_marathi_exact(query_norm: str):
    best = None

    for line_number, record in iter_jsonl(KAIKKI):
        word_norm = normalize_marathi(record.get("word"))
        forms = useful_kaikki_forms(record.get("forms"))
        form_norms = [normalize_marathi(form.get("form")) for form in forms if DEVANAGARI_RE.search(form.get("form", ""))]
        matched_on_word = word_norm == query_norm
        matched_on_form = query_norm in form_norms
        if not matched_on_word and not matched_on_form:
            continue

        rank = 0 if matched_on_word else 1
        candidate = {
            "rank": (rank, line_number),
            "result": build_found_result(
                source_name="kaikki",
                word=record["word"],
                definition=full_kaikki_definition(record) or record["word"],
                pos=record.get("pos"),
                tags=", ".join(extract_kaikki_gender(record)) or None,
                example=extract_kaikki_example(record),
            ),
        }
        if candidate["result"] is None:
            continue
        if best is None or candidate["rank"] < best["rank"]:
            best = candidate

    return best["result"] if best else None


def search_kaikki_english_exact(query_norm: str):
    best = None

    for line_number, record in iter_jsonl(KAIKKI):
        candidates = english_candidates_from_kaikki(record)
        exact = [candidate for candidate in candidates if match_rank_exact_english(candidate, query_norm) == 0]
        if not exact:
            continue

        best_phrase = min(exact, key=len)
        has_example = 0 if extract_kaikki_example(record) else 1
        candidate = {
            "rank": (len(best_phrase), has_example, line_number),
            "result": build_found_result(
                source_name="kaikki",
                word=record["word"],
                definition=full_kaikki_definition(record) or best_phrase,
                pos=record.get("pos"),
                tags=", ".join(extract_kaikki_gender(record)) or None,
                example=extract_kaikki_example(record),
            ),
        }
        if candidate["result"] is None:
            continue
        if best is None or candidate["rank"] < best["rank"]:
            best = candidate

    return best["result"] if best else None


def search_anuvaad_marathi_exact(source_name: str, path: Path, query_norm: str):
    best = None

    for line_number, record in iter_jsonl(path):
        if normalize_marathi(record.get("mr")) != query_norm:
            continue

        candidate = {
            "rank": line_number,
            "result": build_found_result(
                source_name=source_name,
                word=record["mr"],
                definition=record["en"],
            ),
        }
        if candidate["result"] is None:
            continue
        if best is None or candidate["rank"] < best["rank"]:
            best = candidate

    return best["result"] if best else None


def search_anuvaad_english_exact(source_name: str, path: Path, query_norm: str):
    best = None

    for line_number, record in iter_jsonl(path):
        if normalize_english(record.get("en")) != query_norm:
            continue

        candidate = {
            "rank": line_number,
            "result": build_found_result(
                source_name=source_name,
                word=record["mr"],
                definition=record["en"],
            ),
        }
        if candidate["result"] is None:
            continue
        if best is None or candidate["rank"] < best["rank"]:
            best = candidate

    return best["result"] if best else None


def find_marathi_extension_candidates(query_norm: str):
    candidates = []

    for priority, (source_name, path) in enumerate(SEARCH_ORDER):
        if source_name.startswith("stardict"):
            for line_number, record in iter_jsonl(path):
                word = normalize_marathi(record.get("word"))
                if query_norm and query_norm != word and query_norm in word:
                    candidates.append(
                        {
                            "priority": priority,
                            "candidate_len": len(word),
                            "line_number": line_number,
                            "result": build_found_result(
                                source_name=source_name,
                                word=record["word"],
                                definition=full_stardict_definition(record.get("definition", "")),
                                pos=", ".join(extract_stardict_pos(record.get("definition", ""))) or None,
                                example=extract_stardict_example(record.get("definition", "")),
                            ),
                        }
                    )
                    if candidates and candidates[-1]["result"] is None:
                        candidates.pop()
        elif source_name == "kaikki":
            for line_number, record in iter_jsonl(path):
                word = normalize_marathi(record.get("word"))
                if query_norm and query_norm != word and query_norm in word:
                    candidates.append(
                        {
                            "priority": priority,
                            "candidate_len": len(word),
                            "line_number": line_number,
                            "result": build_found_result(
                                source_name=source_name,
                                word=record["word"],
                                definition=full_kaikki_definition(record) or record["word"],
                                pos=record.get("pos"),
                                tags=", ".join(extract_kaikki_gender(record)) or None,
                                example=extract_kaikki_example(record),
                            ),
                        }
                    )
                    if candidates and candidates[-1]["result"] is None:
                        candidates.pop()
        else:
            for line_number, record in iter_jsonl(path):
                word = normalize_marathi(record.get("mr"))
                if query_norm and query_norm != word and query_norm in word:
                    candidates.append(
                        {
                            "priority": priority,
                            "candidate_len": len(word),
                            "line_number": line_number,
                            "result": build_found_result(
                                source_name=source_name,
                                word=record["mr"],
                                definition=record["en"],
                            ),
                        }
                    )
                    if candidates and candidates[-1]["result"] is None:
                        candidates.pop()

    if not candidates:
        return None

    best = min(candidates, key=lambda item: (item["candidate_len"], item["priority"], item["line_number"]))
    return best["result"]


def find_english_extension_candidates(query_norm: str):
    candidates = []

    for priority, (source_name, path) in enumerate(SEARCH_ORDER):
        if source_name.startswith("stardict"):
            for line_number, record in iter_jsonl(path):
                phrases = extract_stardict_english_phrases(record.get("definition", ""))
                for phrase in phrases:
                    phrase_norm = normalize_english(phrase)
                    if not phrase_norm or phrase_norm == query_norm:
                        continue
                    if not extension_phrase_allowed(phrase):
                        continue
                    if phrase_norm != query_norm and english_contains_word(phrase, query_norm):
                        candidates.append(
                            {
                                "priority": priority,
                                "candidate_len": len(phrase_norm),
                                "line_number": line_number,
                                "result": build_found_result(
                                    source_name=source_name,
                                    word=record["word"],
                                    definition=full_stardict_definition(record.get("definition", "")),
                                    pos=", ".join(extract_stardict_pos(record.get("definition", ""))) or None,
                                    example=extract_stardict_example(record.get("definition", "")),
                                ),
                            }
                        )
                        if candidates and candidates[-1]["result"] is None:
                            candidates.pop()
                        break
        elif source_name == "kaikki":
            for line_number, record in iter_jsonl(path):
                phrases = english_candidates_from_kaikki(record)
                for phrase in phrases:
                    phrase_norm = normalize_english(phrase)
                    if not phrase_norm or phrase_norm == query_norm:
                        continue
                    if not extension_phrase_allowed(phrase):
                        continue
                    if english_contains_word(phrase, query_norm):
                        candidates.append(
                            {
                                "priority": priority,
                                "candidate_len": len(phrase_norm),
                                "line_number": line_number,
                                "result": build_found_result(
                                    source_name=source_name,
                                    word=record["word"],
                                    definition=full_kaikki_definition(record) or phrase,
                                    pos=record.get("pos"),
                                    tags=", ".join(extract_kaikki_gender(record)) or None,
                                    example=extract_kaikki_example(record),
                                ),
                            }
                        )
                        if candidates and candidates[-1]["result"] is None:
                            candidates.pop()
                        break
        else:
            for line_number, record in iter_jsonl(path):
                phrase = record.get("en")
                phrase_norm = normalize_english(phrase)
                if not phrase_norm or phrase_norm == query_norm:
                    continue
                if not extension_phrase_allowed(phrase):
                    continue
                if english_contains_word(phrase, query_norm):
                    candidates.append(
                        {
                            "priority": priority,
                            "candidate_len": len(phrase_norm),
                            "line_number": line_number,
                            "result": build_found_result(
                                source_name=source_name,
                                word=record["mr"],
                                definition=record["en"],
                            ),
                        }
                    )
                    if candidates and candidates[-1]["result"] is None:
                        candidates.pop()

    if not candidates:
        return None

    best = min(candidates, key=lambda item: (item["candidate_len"], item["priority"], item["line_number"]))
    return best["result"]


def lookup_marathi(query_norm: str, exact_only: bool = False):
    result = search_kaikki_marathi_exact(query_norm)
    if result:
        return result

    result = search_stardict_marathi_exact("stardict-vaze", STARDICT_VAZE, query_norm)
    if result:
        return result

    result = search_stardict_marathi_exact("stardict-molesworth", STARDICT_MOLESWORTH, query_norm)
    if result:
        return result

    result = search_anuvaad_marathi_exact("anuvaad-nouns", ANUVAAD_NOUNS, query_norm)
    if result:
        return result

    result = search_anuvaad_marathi_exact("anuvaad-legal", ANUVAAD_LEGAL, query_norm)
    if result:
        return result

    if not exact_only:
        result = find_marathi_extension_candidates(query_norm)
        if result:
            return result

    return {"FOUND": False}


def lookup_english(query_norm: str, exact_only: bool = False):
    result = search_kaikki_english_exact(query_norm)
    if result:
        return result

    result = search_stardict_english_exact("stardict-vaze", STARDICT_VAZE, query_norm)
    if result:
        return result

    result = search_stardict_english_exact("stardict-molesworth", STARDICT_MOLESWORTH, query_norm)
    if result:
        return result

    result = search_anuvaad_english_exact("anuvaad-nouns", ANUVAAD_NOUNS, query_norm)
    if result:
        return result

    result = search_anuvaad_english_exact("anuvaad-legal", ANUVAAD_LEGAL, query_norm)
    if result:
        return result

    if not exact_only:
        plural_query = normalize_english(query_norm + "s")
        result = search_anuvaad_english_exact("anuvaad-nouns", ANUVAAD_NOUNS, plural_query)
        if result:
            return result

        result = search_anuvaad_english_exact("anuvaad-legal", ANUVAAD_LEGAL, plural_query)
        if result:
            return result

        result = find_english_extension_candidates(query_norm)
        if result:
            return result

    return {"FOUND": False}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Return a compact JSON dictionary definition for one English or Marathi query."
    )
    parser.add_argument("query", help="One English or Marathi word/phrase.")
    parser.add_argument(
        "--pretty",
        action="store_true",
        help="Pretty-print the JSON result instead of compact JSON.",
    )
    parser.add_argument(
        "--exact",
        action="store_true",
        help="Require exact matching only. Disable plural fallback and extension-word/phrase fallback.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    query = strip_outer_quotes(normalize_text(args.query))
    language = detect_language(query)

    if language == "mr":
        result = lookup_marathi(normalize_marathi(query), exact_only=args.exact)
    else:
        result = lookup_english(normalize_english(query), exact_only=args.exact)

    if args.pretty:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(json.dumps(result, ensure_ascii=False, separators=(",", ":")))


if __name__ == "__main__":
    main()
