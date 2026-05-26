#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List

os.environ.setdefault("WANDB_MODE", "offline")
os.environ.setdefault("VLLM_ALLOW_LONG_MAX_MODEL_LEN", "1")
os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
os.environ.setdefault("VLLM_USE_V1", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

from umarl_rl.parsing import system_prompt


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Standalone vLLM worker for U-MARL frozen Judge rollout.")
    parser.add_argument("--request", required=True)
    parser.add_argument("--output", required=True)
    return parser.parse_args()


def ensure_tokenizer(path: str):
    tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    return tokenizer


def apply_chat_template(tokenizer, user_prompt: str, thinking: str) -> str:
    messages = [
        {"role": "system", "content": system_prompt()},
        {"role": "user", "content": user_prompt},
    ]
    enable_thinking = str(thinking).strip().lower() in {"1", "true", "yes", "y"}
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
    except TypeError:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def encode_prompt_token_ids(tokenizer, user_prompt: str, max_prompt_length: int, thinking: str) -> List[int]:
    formatted = apply_chat_template(tokenizer, user_prompt, thinking)
    encoded = tokenizer(formatted, return_tensors="pt", add_special_tokens=False, truncation=False)
    input_ids = [int(token_id) for token_id in encoded["input_ids"][0].tolist()]
    if len(input_ids) > int(max_prompt_length):
        input_ids = input_ids[-int(max_prompt_length) :]
    return input_ids


def normalize_finish_reason(reason: Any) -> str:
    text = str(reason or "").lower()
    if "length" in text:
        return "length"
    if "stop" in text or "eos" in text:
        return "stop"
    return text or "stop"


def main() -> None:
    args = parse_args()
    request_path = Path(args.request)
    output_path = Path(args.output)
    with request_path.open("r", encoding="utf-8") as f:
        request: Dict[str, Any] = json.load(f)

    model_path = str(request["model_path"])
    prompts: List[str] = list(request["prompts"])
    max_prompt = int(request["max_prompt_length"])
    max_response = int(request["max_response_length"])
    max_model_len = max(int(request["max_model_len"]), max_prompt + max_response)
    thinking = str(request.get("thinking", "yes"))

    tokenizer = ensure_tokenizer(model_path)
    prompt_ids = [encode_prompt_token_ids(tokenizer, prompt, max_prompt, thinking) for prompt in prompts]
    print(
        "[vllm-judge-worker] "
        f"visible_cuda={os.environ.get('CUDA_VISIBLE_DEVICES', '')} prompts={len(prompts)} "
        f"max_num_seqs={int(request['max_num_seqs'])} "
        f"gpu_memory_utilization={float(request['gpu_memory_utilization'])} max_model_len={max_model_len}",
        flush=True,
    )
    llm = LLM(
        model=model_path,
        tokenizer=model_path,
        task="generate",
        trust_remote_code=True,
        tensor_parallel_size=1,
        dtype="bfloat16" if bool(request.get("bf16", True)) else "float16",
        seed=int(request.get("seed", 42)),
        gpu_memory_utilization=float(request["gpu_memory_utilization"]),
        enforce_eager=bool(request.get("enforce_eager", False)),
        max_seq_len_to_capture=max_model_len,
        max_model_len=max_model_len,
        max_num_seqs=int(request["max_num_seqs"]),
        disable_log_stats=True,
    )
    sampling_params = SamplingParams(
        n=1,
        temperature=float(request["temperature"]),
        top_p=float(request["top_p"]),
        max_tokens=max_response,
        skip_special_tokens=True,
    )
    outputs = llm.generate(prompt_token_ids=prompt_ids, sampling_params=sampling_params, use_tqdm=True)
    if len(outputs) != len(prompts):
        raise RuntimeError(f"vLLM returned {len(outputs)} Judge outputs for {len(prompts)} prompts")
    generations: List[Dict[str, Any]] = []
    total_tokens = 0
    for request_output in outputs:
        if not request_output.outputs:
            generations.append({"text": "", "token_ids": [], "finish_reason": "stop"})
            continue
        completion = request_output.outputs[0]
        token_ids = [int(token_id) for token_id in (completion.token_ids or [])]
        total_tokens += len(token_ids)
        generations.append(
            {
                "text": str(completion.text or "").strip(),
                "token_ids": token_ids,
                "finish_reason": normalize_finish_reason(getattr(completion, "finish_reason", "")),
            }
        )
    print(f"[vllm-judge-worker] generated prompts={len(prompts)} total_tokens={total_tokens}", flush=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(output_path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump({"generations": generations}, f, ensure_ascii=False)
    tmp_path.replace(output_path)


if __name__ == "__main__":
    main()
