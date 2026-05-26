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
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from transformers import AutoTokenizer
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from umarl_rl.parsing import system_prompt
from umarl_rl.roles import ROLE_SPECS


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Single-GPU vLLM rollout worker for U-MARL primary agents.")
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
        request = json.load(f)

    model_path = str(request["model_path"])
    adapter_export_dir = Path(str(request["adapter_export_dir"]))
    prompts_by_sample: List[Dict[str, str]] = list(request["prompts_by_sample"])
    requested_role_ids = [str(item) for item in (request.get("role_ids") or []) if str(item)]
    roles = [role for role in ROLE_SPECS if not requested_role_ids or role.agent_id in set(requested_role_ids)]
    if not roles:
        raise ValueError(f"No valid role_ids requested: {requested_role_ids}")
    max_prompt = int(request["max_prompt_length"])
    max_response = int(request["max_response_length"])
    max_model_len = max(int(request["max_model_len"]), max_prompt + max_response)
    max_num_seqs = int(request["max_num_seqs"])
    k = int(request["k"])
    thinking = str(request.get("thinking", "yes"))

    tokenizer = ensure_tokenizer(model_path)
    role_prompt_ids: Dict[str, List[List[int]]] = {}
    for role in roles:
        role_prompt_ids[role.agent_id] = [
            encode_prompt_token_ids(tokenizer, prompts[role.agent_id], max_prompt, thinking)
            for prompts in prompts_by_sample
        ]

    print(
        "[vllm-worker] "
        f"visible_cuda={os.environ.get('CUDA_VISIBLE_DEVICES', '')} "
        f"prompts={len(prompts_by_sample)} k={k} max_num_seqs={max_num_seqs} "
        f"roles={[role.agent_id for role in roles]} "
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
        max_num_seqs=max_num_seqs,
        enable_lora=True,
        max_loras=1,
        max_cpu_loras=max(1, len(roles)),
        max_lora_rank=int(request.get("lora_rank", 16)),
        disable_log_stats=True,
    )
    sampling_params = SamplingParams(
        n=k,
        temperature=float(request["temperature"]),
        top_p=float(request["top_p"]),
        max_tokens=max_response,
        skip_special_tokens=True,
    )

    generations: List[Dict[str, List[Dict[str, Any]]]] = [
        {} for _ in range(len(prompts_by_sample))
    ]
    for role in roles:
        adapter_path = adapter_export_dir / f"{role.role_name}_lora" / role.adapter_name
        lora_request = LoRARequest(
            lora_name=role.adapter_name,
            lora_int_id=int(role.numeric_id),
            lora_path=str(adapter_path),
        )
        print(
            f"[vllm-worker] generating role={role.role_name} prompts={len(prompts_by_sample)} "
            f"effective_sequences={len(prompts_by_sample) * k}",
            flush=True,
        )
        outputs = llm.generate(
            prompt_token_ids=role_prompt_ids[role.agent_id],
            sampling_params=sampling_params,
            lora_request=lora_request,
            use_tqdm=True,
        )
        if len(outputs) != len(prompts_by_sample):
            raise RuntimeError(f"vLLM returned {len(outputs)} outputs for {len(prompts_by_sample)} prompts")
        total_tokens = 0
        for sample_idx, request_output in enumerate(outputs):
            items: List[Dict[str, Any]] = []
            for completion in request_output.outputs:
                token_ids = [int(token_id) for token_id in (completion.token_ids or [])]
                total_tokens += len(token_ids)
                items.append(
                    {
                        "text": str(completion.text or "").strip(),
                        "token_ids": token_ids,
                        "finish_reason": normalize_finish_reason(getattr(completion, "finish_reason", "")),
                    }
                )
            if len(items) != k:
                raise RuntimeError(f"vLLM returned {len(items)} candidates for role={role.role_name}, expected k={k}")
            generations[sample_idx][role.agent_id] = items
        print(f"[vllm-worker] generated role={role.role_name} total_tokens={total_tokens}", flush=True)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(output_path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "generations": generations,
                "sample_indices": [int(idx) for idx in (request.get("sample_indices") or range(len(prompts_by_sample)))],
                "role_ids": [role.agent_id for role in roles],
            },
            f,
            ensure_ascii=False,
        )
    tmp_path.replace(output_path)


if __name__ == "__main__":
    main()
