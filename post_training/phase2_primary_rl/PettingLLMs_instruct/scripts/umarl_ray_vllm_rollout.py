#!/usr/bin/env python3
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence

os.environ.setdefault("WANDB_MODE", "offline")
os.environ.setdefault("VLLM_ALLOW_LONG_MAX_MODEL_LEN", "1")
os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
os.environ.setdefault("VLLM_USE_V1", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from transformers import AutoTokenizer

from umarl_rl.parsing import system_prompt
from umarl_rl.roles import ROLE_SPECS

REPO_ROOT = Path(__file__).resolve().parents[1]


def _ensure_tokenizer(path: str):
    tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    return tokenizer


def _apply_chat_template(tokenizer, user_prompt: str, thinking: str) -> str:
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


def _encode_prompt_token_ids(tokenizer, user_prompt: str, max_prompt_length: int, thinking: str) -> List[int]:
    formatted = _apply_chat_template(tokenizer, user_prompt, thinking)
    encoded = tokenizer(formatted, return_tensors="pt", add_special_tokens=False, truncation=False)
    input_ids = [int(token_id) for token_id in encoded["input_ids"][0].tolist()]
    if len(input_ids) > int(max_prompt_length):
        input_ids = input_ids[-int(max_prompt_length) :]
    return input_ids


def _normalize_finish_reason(reason: Any) -> str:
    text = str(reason or "").lower()
    if "length" in text:
        return "length"
    if "stop" in text or "eos" in text:
        return "stop"
    return text or "stop"


def _primary_worker_subprocess(request: Dict[str, Any]) -> Dict[str, Any]:
    work_dir = Path(str(request.get("worker_io_dir") or Path(str(request["adapter_export_dir"])) / "ray_worker_io"))
    work_dir.mkdir(parents=True, exist_ok=True)
    rank = int(request["rank"])
    request_path = work_dir / f"primary_rank_{rank}.request.json"
    response_path = work_dir / f"primary_rank_{rank}.response.json"
    with request_path.open("w", encoding="utf-8") as f:
        json.dump(dict(request), f, ensure_ascii=False)
    if response_path.exists():
        response_path.unlink()

    base_env = os.environ.copy()
    base_env["WANDB_MODE"] = "offline"
    base_env["VLLM_ALLOW_LONG_MAX_MODEL_LEN"] = "1"
    base_env["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    base_env.setdefault("VLLM_USE_V1", "1")
    base_env["TOKENIZERS_PARALLELISM"] = "false"
    base_env["PYTHONPATH"] = f"{REPO_ROOT}:{REPO_ROOT / 'verl'}:{base_env.get('PYTHONPATH', '')}"
    for key in list(base_env):
        if key.startswith("TORCHELASTIC_") or key.startswith("RAY_") or key in {
            "RANK",
            "WORLD_SIZE",
            "LOCAL_RANK",
            "GROUP_RANK",
            "ROLE_RANK",
            "ROLE_WORLD_SIZE",
            "MASTER_ADDR",
            "MASTER_PORT",
            "VLLM_PORT",
            "VLLM_DP_MASTER_PORT",
        }:
            base_env.pop(key, None)
    base_env["MASTER_ADDR"] = "127.0.0.1"
    cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "umarl_vllm_rollout_worker.py"),
        "--request",
        str(request_path),
        "--output",
        str(response_path),
    ]
    retries = max(1, int(request.get("startup_retries", 3)))
    completed = None
    for attempt in range(1, retries + 1):
        if response_path.exists():
            response_path.unlink()
        child_env = dict(base_env)
        port = 45000 + rank * 100 + (attempt - 1) * 10
        child_env["MASTER_PORT"] = str(port)
        child_env["VLLM_PORT"] = str(port)
        print(
            f"[ray-vllm-primary] rank={rank} spawning subprocess attempt={attempt}/{retries} "
            f"visible_cuda={child_env.get('CUDA_VISIBLE_DEVICES', '')} vllm_port={child_env['VLLM_PORT']}",
            flush=True,
        )
        completed = subprocess.run(cmd, cwd=str(REPO_ROOT), env=child_env, text=True)
        if completed.returncode == 0:
            break
        if attempt < retries:
            delay = 5 * attempt + (rank % 3)
            print(
                f"[ray-vllm-primary] rank={rank} subprocess failed returncode={completed.returncode}; "
                f"retrying after {delay}s",
                flush=True,
            )
            time.sleep(delay)
    if completed is None or completed.returncode != 0:
        raise RuntimeError(
            f"primary vLLM subprocess failed for rank={rank} "
            f"returncode={completed.returncode if completed else 'none'}"
        )
    with response_path.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    generations = list(payload.get("generations") or [])
    sample_indices = [int(idx) for idx in (payload.get("sample_indices") or request.get("sample_indices") or range(len(generations)))]
    role_ids = [str(role_id) for role_id in (payload.get("role_ids") or request.get("role_ids") or [])]
    total_tokens_by_role: Dict[str, int] = {}
    for role in ROLE_SPECS:
        total_tokens_by_role[role.role_name] = int(
            sum(
                len(item.get("token_ids") or [])
                for sample in generations
                for item in (sample.get(role.agent_id) or [])
            )
        )
    return {
        "rank": rank,
        "generations": generations,
        "sample_indices": sample_indices,
        "role_ids": role_ids,
        "total_tokens_by_role": total_tokens_by_role,
    }


def _judge_worker_subprocess(request: Dict[str, Any]) -> Dict[str, Any]:
    work_dir = Path(str(request.get("worker_io_dir") or "/tmp/umarl_judge_worker_io"))
    work_dir.mkdir(parents=True, exist_ok=True)
    shard_id = int(request["shard_id"])
    request_path = work_dir / f"judge_shard_{shard_id}.request.json"
    response_path = work_dir / f"judge_shard_{shard_id}.response.json"
    with request_path.open("w", encoding="utf-8") as f:
        json.dump(dict(request), f, ensure_ascii=False)
    if response_path.exists():
        response_path.unlink()

    base_env = os.environ.copy()
    base_env["WANDB_MODE"] = "offline"
    base_env["VLLM_ALLOW_LONG_MAX_MODEL_LEN"] = "1"
    base_env["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    base_env.setdefault("VLLM_USE_V1", "1")
    base_env["TOKENIZERS_PARALLELISM"] = "false"
    base_env["PYTHONPATH"] = f"{REPO_ROOT}:{REPO_ROOT / 'verl'}:{base_env.get('PYTHONPATH', '')}"
    for key in list(base_env):
        if key.startswith("TORCHELASTIC_") or key.startswith("RAY_") or key in {
            "RANK",
            "WORLD_SIZE",
            "LOCAL_RANK",
            "GROUP_RANK",
            "ROLE_RANK",
            "ROLE_WORLD_SIZE",
            "MASTER_ADDR",
            "MASTER_PORT",
            "VLLM_PORT",
            "VLLM_DP_MASTER_PORT",
        }:
            base_env.pop(key, None)
    base_env["MASTER_ADDR"] = "127.0.0.1"
    cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "umarl_vllm_judge_worker.py"),
        "--request",
        str(request_path),
        "--output",
        str(response_path),
    ]
    retries = max(1, int(request.get("startup_retries", 3)))
    completed = None
    for attempt in range(1, retries + 1):
        if response_path.exists():
            response_path.unlink()
        child_env = dict(base_env)
        port = 47000 + shard_id * 100 + (attempt - 1) * 10
        child_env["MASTER_PORT"] = str(port)
        child_env["VLLM_PORT"] = str(port)
        print(
            f"[ray-vllm-judge] shard={shard_id} spawning subprocess attempt={attempt}/{retries} "
            f"visible_cuda={child_env.get('CUDA_VISIBLE_DEVICES', '')} vllm_port={child_env['VLLM_PORT']}",
            flush=True,
        )
        completed = subprocess.run(cmd, cwd=str(REPO_ROOT), env=child_env, text=True)
        if completed.returncode == 0:
            break
        if attempt < retries:
            delay = 5 * attempt + (shard_id % 3)
            print(
                f"[ray-vllm-judge] shard={shard_id} subprocess failed returncode={completed.returncode}; "
                f"retrying after {delay}s",
                flush=True,
            )
            time.sleep(delay)
    if completed is None or completed.returncode != 0:
        raise RuntimeError(f"Judge vLLM subprocess failed for shard={shard_id} returncode={completed.returncode if completed else 'none'}")
    with response_path.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    return {"shard_id": shard_id, "generations": list(payload.get("generations") or [])}


def _ray_init(num_gpus: int, temp_dir: str) -> Any:
    import ray

    if ray.is_initialized():
        return ray
    env_vars = {
        "WANDB_MODE": "offline",
        "VLLM_ALLOW_LONG_MAX_MODEL_LEN": "1",
        "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
        "VLLM_USE_V1": "1",
        "TOKENIZERS_PARALLELISM": "false",
    }
    ray.init(
        num_gpus=int(num_gpus),
        include_dashboard=False,
        ignore_reinit_error=True,
        _temp_dir=str(temp_dir),
        runtime_env={"env_vars": env_vars},
    )
    return ray


def _primary_worker_impl(request: Dict[str, Any]) -> Dict[str, Any]:
    os.environ.setdefault("WANDB_MODE", "offline")
    os.environ.setdefault("VLLM_ALLOW_LONG_MAX_MODEL_LEN", "1")
    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    os.environ.setdefault("VLLM_USE_V1", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    if bool(request.get("use_subprocess_worker", True)):
        return _primary_worker_subprocess(request)

    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    model_path = str(request["model_path"])
    adapter_export_dir = Path(str(request["adapter_export_dir"]))
    prompts_by_sample: List[Dict[str, str]] = list(request["prompts_by_sample"])
    max_prompt = int(request["max_prompt_length"])
    max_response = int(request["max_response_length"])
    max_model_len = max(int(request["max_model_len"]), max_prompt + max_response)
    max_num_seqs = int(request["max_num_seqs"])
    k = int(request["k"])
    thinking = str(request.get("thinking", "yes"))

    tokenizer = _ensure_tokenizer(model_path)
    role_prompt_ids: Dict[str, List[List[int]]] = {}
    for role in ROLE_SPECS:
        role_prompt_ids[role.agent_id] = [
            _encode_prompt_token_ids(tokenizer, prompts[role.agent_id], max_prompt, thinking)
            for prompts in prompts_by_sample
        ]

    print(
        "[ray-vllm-primary] "
        f"rank={request.get('rank')} visible_cuda={os.environ.get('CUDA_VISIBLE_DEVICES', '')} "
        f"prompts={len(prompts_by_sample)} k={k} max_num_seqs={max_num_seqs} "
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
        max_cpu_loras=len(ROLE_SPECS),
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

    generations: List[Dict[str, List[Dict[str, Any]]]] = [{} for _ in range(len(prompts_by_sample))]
    total_tokens_by_role: Dict[str, int] = {}
    for role in ROLE_SPECS:
        adapter_path = adapter_export_dir / f"{role.role_name}_lora" / role.adapter_name
        lora_request = LoRARequest(
            lora_name=role.adapter_name,
            lora_int_id=int(role.numeric_id),
            lora_path=str(adapter_path),
        )
        print(
            f"[ray-vllm-primary] rank={request.get('rank')} role={role.role_name} "
            f"prompts={len(prompts_by_sample)} effective_sequences={len(prompts_by_sample) * k}",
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
                        "finish_reason": _normalize_finish_reason(getattr(completion, "finish_reason", "")),
                    }
                )
            if len(items) != k:
                raise RuntimeError(f"vLLM returned {len(items)} candidates for role={role.role_name}, expected k={k}")
            generations[sample_idx][role.agent_id] = items
        total_tokens_by_role[role.role_name] = int(total_tokens)
        print(
            f"[ray-vllm-primary] rank={request.get('rank')} generated role={role.role_name} "
            f"total_tokens={total_tokens}",
            flush=True,
        )

    return {
        "rank": int(request["rank"]),
        "generations": generations,
        "total_tokens_by_role": total_tokens_by_role,
    }


def _judge_worker_impl(request: Dict[str, Any]) -> Dict[str, Any]:
    os.environ.setdefault("WANDB_MODE", "offline")
    os.environ.setdefault("VLLM_ALLOW_LONG_MAX_MODEL_LEN", "1")
    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    os.environ.setdefault("VLLM_USE_V1", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    if bool(request.get("use_subprocess_worker", True)):
        return _judge_worker_subprocess(request)

    from vllm import LLM, SamplingParams

    model_path = str(request["model_path"])
    prompts: List[str] = list(request["prompts"])
    max_prompt = int(request["max_prompt_length"])
    max_response = int(request["max_response_length"])
    max_model_len = max(int(request["max_model_len"]), max_prompt + max_response)
    thinking = str(request.get("thinking", "yes"))

    tokenizer = _ensure_tokenizer(model_path)
    prompt_ids = [
        _encode_prompt_token_ids(tokenizer, prompt, max_prompt, thinking)
        for prompt in prompts
    ]
    print(
        "[ray-vllm-judge] "
        f"shard={request.get('shard_id')} visible_cuda={os.environ.get('CUDA_VISIBLE_DEVICES', '')} "
        f"prompts={len(prompts)} max_num_seqs={int(request['max_num_seqs'])} max_model_len={max_model_len}",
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
        raise RuntimeError(f"Judge vLLM returned {len(outputs)} outputs for {len(prompts)} prompts")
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
                "finish_reason": _normalize_finish_reason(getattr(completion, "finish_reason", "")),
            }
        )
    print(
        f"[ray-vllm-judge] shard={request.get('shard_id')} generated prompts={len(prompts)} "
        f"total_tokens={total_tokens}",
        flush=True,
    )
    return {"shard_id": int(request["shard_id"]), "generations": generations}


def run_primary_rollout_shards_ray(
    *,
    requests: Sequence[Dict[str, Any]],
    num_gpus: int,
    ray_temp_dir: str,
) -> List[Dict[str, Any]]:
    ray = _ray_init(num_gpus=num_gpus, temp_dir=ray_temp_dir)
    remote_fn = ray.remote(num_gpus=1, max_calls=1)(_primary_worker_impl)
    futures = [remote_fn.remote(dict(request)) for request in requests]
    return list(ray.get(futures))


def run_judge_rollout_shards_ray(
    *,
    requests: Sequence[Dict[str, Any]],
    num_gpus: int,
    ray_temp_dir: str,
) -> List[Dict[str, Any]]:
    if not requests:
        return []
    ray = _ray_init(num_gpus=num_gpus, temp_dir=ray_temp_dir)
    remote_fn = ray.remote(num_gpus=1, max_calls=1)(_judge_worker_impl)
    futures = [remote_fn.remote(dict(request)) for request in requests]
    return list(ray.get(futures))


def shutdown_ray() -> None:
    try:
        import ray

        if ray.is_initialized():
            ray.shutdown()
    except Exception as exc:
        print(f"[ray-vllm] shutdown warning: {exc}", flush=True)
