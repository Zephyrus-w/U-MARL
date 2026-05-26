#!/usr/bin/env python3
from __future__ import annotations

import argparse
import datetime
import gc
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

os.environ["WANDB_MODE"] = "offline"
os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

import torch
import torch.distributed as dist
import torch.nn.functional as F
import yaml
from torch.nn.parallel import DistributedDataParallel as DDP
from transformers import AutoModelForCausalLM, AutoTokenizer

try:
    import wandb
except Exception:
    wandb = None

from peft import LoraConfig, PeftModel, get_peft_model

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from umarl_rl.env import GenerationResult, UMARLRolloutEnvironment
from umarl_rl.parsing import (
    gold_bad_token_indices,
    item_to_token_indices,
    normalize_direct_judge_decision,
    parse_direct_judge_response,
    prompt_hash,
    render_direct_judge_prompt,
    system_prompt,
)
from umarl_rl.rewards import compute_group_advantages, validate_group_structure
from umarl_rl.roles import ROLE_SPECS, RoleSpec, group_key
from umarl_rl.roles import ROLE_BY_AGENT_ID
from scripts.umarl_ray_vllm_rollout import (
    run_judge_rollout_shards_ray,
    run_primary_rollout_shards_ray,
    shutdown_ray,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="U-MARL no-tree agent-wise AT-GRPO LoRA trainer.")
    parser.add_argument("--config", type=str, default=str(REPO_ROOT / "configs" / "umarl_atgrpo_lora.yaml"))
    parser.add_argument("--run-mode", choices=["smoke", "full"], required=True)
    parser.add_argument("--resume-from", type=str, default="")
    parser.add_argument("--reuse-rollout-dir", type=str, default="")
    parser.add_argument("--reuse-rollout-epoch", type=int, default=1)
    parser.add_argument("--reuse-rollout-step", type=int, default=1)
    parser.add_argument("--skip-global-steps", type=int, default=0)
    parser.add_argument("--local-rank", type=int, default=-1)
    return parser.parse_args()


def load_config(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError(f"Config must be a YAML mapping: {path}")
    return cfg


def setup_distributed(local_rank_arg: int, backend: str) -> Tuple[int, int, int, torch.device]:
    timeout_seconds = int(os.environ.get("TORCH_DIST_TIMEOUT_SECONDS", "21600"))
    timeout = datetime.timedelta(seconds=timeout_seconds)
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", local_rank_arg if local_rank_arg >= 0 else 0))
        torch.cuda.set_device(local_rank)
        backend = str(backend or "gloo").lower()
        if backend == "nccl":
            try:
                dist.init_process_group(
                    backend="nccl",
                    device_id=torch.device(f"cuda:{local_rank}"),
                    timeout=timeout,
                )
            except TypeError:
                dist.init_process_group(backend="nccl", timeout=timeout)
        else:
            dist.init_process_group(backend=backend, timeout=timeout)
    else:
        rank = 0
        world_size = 1
        local_rank = 0 if torch.cuda.is_available() else -1
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    return rank, world_size, local_rank, device


def cleanup_distributed() -> None:
    if dist.is_available() and dist.is_initialized():
        try:
            dist.destroy_process_group()
        except Exception as exc:
            print(f"[cleanup] failed to destroy process group cleanly: {exc}", flush=True)


def is_rank0(rank: int) -> bool:
    return rank == 0


def log_rank0(rank: int, message: str) -> None:
    if is_rank0(rank):
        print(message, flush=True)


def set_seed(seed: int, rank: int) -> None:
    value = int(seed) + int(rank)
    random.seed(value)
    torch.manual_seed(value)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(value)


def load_json_dataset(path: str) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"Dataset must be a JSON list: {path}")
    return [dict(item) for item in data if isinstance(item, dict)]


def get_nested(cfg: Dict[str, Any], path: str, default: Any = None) -> Any:
    cur: Any = cfg
    for key in path.split("."):
        if not isinstance(cur, dict) or key not in cur:
            return default
        cur = cur[key]
    return cur


def get_primary_model_path(cfg: Dict[str, Any], role: RoleSpec) -> str:
    paths = (cfg.get("models") or {}).get("primary_model_paths") or {}
    if isinstance(paths, dict):
        for key in (role.agent_id, role.role_name, role.config_role):
            value = str(paths.get(key, "") or "").strip()
            if value:
                return value
    return str(cfg["models"]["primary_base_model_path"])


def get_role_gpu_allocation(cfg: Dict[str, Any], total_gpus: int) -> Dict[str, int]:
    raw = get_nested(cfg, "training.role_gpu_allocation", {}) or {}
    allocation: Dict[str, int] = {}
    for role in ROLE_SPECS:
        value = int((raw.get(role.agent_id) if isinstance(raw, dict) else 0) or 0)
        allocation[role.agent_id] = max(0, value)
    if sum(allocation.values()) <= 0:
        for role in ROLE_SPECS:
            allocation[role.agent_id] = 1
    current = sum(allocation.values())
    if current > int(total_gpus):
        raise ValueError(f"role_gpu_allocation={allocation} requires {current} GPUs, available={total_gpus}")
    return allocation


def build_role_rank_plan(cfg: Dict[str, Any], world_size: int) -> Dict[str, List[int]]:
    allocation = get_role_gpu_allocation(cfg, world_size)
    rank = 0
    plan: Dict[str, List[int]] = {}
    for role in ROLE_SPECS:
        count = int(allocation.get(role.agent_id, 0))
        plan[role.agent_id] = list(range(rank, min(rank + count, int(world_size))))
        rank += count
    if rank != int(world_size):
        raise ValueError(f"role_gpu_allocation sum must equal world_size={world_size}; got {allocation} sum={rank}")
    return plan


def rank_to_role_id(plan: Dict[str, List[int]], rank: int) -> str:
    for role_id, ranks in plan.items():
        if int(rank) in {int(item) for item in ranks}:
            return role_id
    raise ValueError(f"Rank {rank} is not assigned to any role in plan={plan}")


def role_sample_indices_for_rank(cfg: Dict[str, Any], rank: int, batch_size: int) -> List[int]:
    runtime = cfg.get("runtime") or {}
    plan = runtime.get("role_rank_plan") or {}
    role_id = str((runtime.get("rank_to_role") or {}).get(str(rank)) or "")
    if not role_id:
        role_id = rank_to_role_id({str(k): list(v) for k, v in plan.items()}, rank)
    role_ranks = [int(item) for item in (plan.get(role_id) or [])]
    if int(rank) not in role_ranks:
        raise ValueError(f"Rank {rank} is not in role ranks for {role_id}: {role_ranks}")
    role_pos = role_ranks.index(int(rank))
    return split_indices(list(range(int(batch_size))), len(role_ranks))[role_pos]


def create_role_process_groups(plan: Dict[str, List[int]]) -> Dict[str, Any]:
    groups: Dict[str, Any] = {}
    if not (dist.is_available() and dist.is_initialized()):
        return groups
    for role in ROLE_SPECS:
        groups[role.agent_id] = dist.new_group(ranks=[int(rank) for rank in plan[role.agent_id]])
    return groups


def split_indices(indices: Sequence[int], shard_count: int) -> List[List[int]]:
    shard_count = max(1, int(shard_count))
    shards: List[List[int]] = [[] for _ in range(shard_count)]
    for pos, idx in enumerate(indices):
        shards[pos % shard_count].append(int(idx))
    return shards


def ensure_tokenizer(path: str):
    tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    return tokenizer


def load_causal_lm(path: str, device: torch.device, cfg: Dict[str, Any], *, train: bool):
    kwargs = {
        "torch_dtype": torch.bfloat16 if bool(get_nested(cfg, "training.bf16", True)) else torch.float16,
        "trust_remote_code": True,
        "low_cpu_mem_usage": True,
    }
    if bool(get_nested(cfg, "training.flash_attention", True)):
        kwargs["attn_implementation"] = "flash_attention_2"
    try:
        model = AutoModelForCausalLM.from_pretrained(path, **kwargs)
    except Exception as exc:
        kwargs.pop("attn_implementation", None)
        print(f"[model-load] flash_attention_2 unavailable for {path}: {exc}", flush=True)
        model = AutoModelForCausalLM.from_pretrained(path, **kwargs)
    model.to(device)
    if train and bool(get_nested(cfg, "training.gradient_checkpointing", True)):
        model.gradient_checkpointing_enable()
        model.config.use_cache = False
    else:
        model.config.use_cache = True
    return model


def build_lora_config(cfg: Dict[str, Any]) -> LoraConfig:
    lora = cfg["lora"]
    return LoraConfig(
        r=int(lora.get("r", 16)),
        lora_alpha=int(lora.get("lora_alpha", 32)),
        lora_dropout=float(lora.get("lora_dropout", 0.05)),
        target_modules=list(lora.get("target_modules") or ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]),
        bias="none",
        task_type="CAUSAL_LM",
    )


def unwrap_model(model):
    return model.module if isinstance(model, DDP) else model


def active_adapter_params(model, adapter_name: str) -> List[torch.nn.Parameter]:
    marker = f".{adapter_name}."
    return [
        param
        for name, param in unwrap_model(model).named_parameters()
        if param.requires_grad and marker in name
    ]


def sync_and_clip_trainable_grads(
    model,
    world_size: int,
    adapter_name: str,
    grad_clip: float,
    process_group: Any = None,
) -> float:
    """Average only LoRA gradients across data-parallel ranks.

    Wrapping the full 6B PEFT model in DDP is unnecessarily expensive here
    because the frozen base dominates parameter enumeration and broadcast.
    The training surface is the role LoRA adapters, so explicit gradient
    all-reduce keeps the intended data-parallel update without DDP setup cost.
    """
    if world_size <= 1 or not (dist.is_available() and dist.is_initialized()):
        params = active_adapter_params(model, adapter_name)
        grads = [param.grad for param in params if param.grad is not None]
        if not grads:
            return 0.0
        total_sq = torch.zeros((), dtype=torch.float32, device=grads[0].device)
        for grad in grads:
            total_sq += grad.detach().float().pow(2).sum()
        total_norm = torch.sqrt(total_sq)
        if grad_clip > 0 and torch.isfinite(total_norm) and total_norm > grad_clip:
            scale = float(grad_clip) / (total_norm + 1e-6)
            for grad in grads:
                grad.mul_(scale)
        return float(total_norm.detach().cpu())
    grads_by_dtype: Dict[torch.dtype, List[torch.Tensor]] = defaultdict(list)
    params_by_dtype: Dict[torch.dtype, List[torch.nn.Parameter]] = defaultdict(list)
    marker = f".{adapter_name}."
    for name, param in unwrap_model(model).named_parameters():
        if param.requires_grad and marker in name and param.grad is not None:
            grads_by_dtype[param.grad.dtype].append(param.grad)
            params_by_dtype[param.grad.dtype].append(param)
    if not grads_by_dtype:
        return 0.0
    flat_by_dtype: Dict[torch.dtype, torch.Tensor] = {}
    total_sq = None
    for dtype, grads in grads_by_dtype.items():
        flat = torch.cat([grad.contiguous().view(-1) for grad in grads])
        if dist.get_backend() == "gloo":
            flat_sync = flat.detach().float().cpu()
            dist.all_reduce(flat_sync, op=dist.ReduceOp.SUM, group=process_group)
            flat = (flat_sync / float(world_size)).to(device=flat.device, dtype=flat.dtype)
        else:
            dist.all_reduce(flat, op=dist.ReduceOp.SUM, group=process_group)
            flat.div_(float(world_size))
        flat_by_dtype[dtype] = flat
        sq = flat.float().pow(2).sum()
        total_sq = sq if total_sq is None else total_sq + sq
    total_norm = torch.sqrt(total_sq if total_sq is not None else torch.zeros((), device=next(iter(flat_by_dtype.values())).device))
    scale = 1.0
    if grad_clip > 0 and torch.isfinite(total_norm) and total_norm > grad_clip:
        scale = float(grad_clip) / float(total_norm.detach().cpu() + 1e-6)
    for dtype, grads in grads_by_dtype.items():
        flat = flat_by_dtype[dtype]
        if scale != 1.0:
            flat = flat * scale
        offset = 0
        for grad in grads:
            length = grad.numel()
            grad.copy_(flat[offset : offset + length].view_as(grad))
            offset += length
    return float(total_norm.detach().cpu())


def set_active_adapter(model, adapter_name: str) -> None:
    base = unwrap_model(model)
    if hasattr(base, "set_adapter"):
        base.set_adapter(adapter_name)


def build_primary_policy(base_model, cfg: Dict[str, Any], resume_from: str, rank: int):
    lora_config = build_lora_config(cfg)
    resume_path = Path(resume_from) if resume_from else None
    first_role = ROLE_SPECS[0]
    if resume_path:
        first_adapter_dir = resolve_resume_adapter_dir(resume_path, first_role)
        if not first_adapter_dir.exists():
            raise FileNotFoundError(f"Missing resume adapter: {first_adapter_dir}")
        model = PeftModel.from_pretrained(
            base_model,
            str(first_adapter_dir),
            adapter_name=first_role.adapter_name,
            is_trainable=True,
        )
        for role in ROLE_SPECS[1:]:
            adapter_dir = resolve_resume_adapter_dir(resume_path, role)
            if not adapter_dir.exists():
                raise FileNotFoundError(f"Missing resume adapter: {adapter_dir}")
            model.load_adapter(str(adapter_dir), adapter_name=role.adapter_name, is_trainable=True)
    else:
        model = get_peft_model(base_model, lora_config, adapter_name=first_role.adapter_name)
        for role in ROLE_SPECS[1:]:
            model.add_adapter(role.adapter_name, lora_config)

    for name, param in model.named_parameters():
        param.requires_grad = "lora_" in name

    if is_rank0(rank):
        for role in ROLE_SPECS:
            count = sum(
                param.numel()
                for name, param in model.named_parameters()
                if param.requires_grad and f".{role.adapter_name}." in name
            )
            print(f"[lora] role={role.role_name} adapter={role.adapter_name} trainable_params={count}", flush=True)
    return model


def build_single_role_policy(base_model, cfg: Dict[str, Any], role: RoleSpec, resume_from: str, rank: int):
    lora_config = build_lora_config(cfg)
    resume_path = Path(resume_from) if resume_from else None
    if resume_path:
        adapter_dir = resolve_resume_adapter_dir(resume_path, role)
        if not adapter_dir.exists():
            raise FileNotFoundError(f"Missing resume adapter for role={role.role_name}: {adapter_dir}")
        model = PeftModel.from_pretrained(
            base_model,
            str(adapter_dir),
            adapter_name=role.adapter_name,
            is_trainable=True,
        )
    else:
        model = get_peft_model(base_model, lora_config, adapter_name=role.adapter_name)

    for name, param in model.named_parameters():
        param.requires_grad = "lora_" in name and f".{role.adapter_name}." in name
    if is_rank0(rank):
        count = sum(param.numel() for param in model.parameters() if param.requires_grad)
        print(
            f"[lora] role={role.role_name} adapter={role.adapter_name} "
            f"base={get_primary_model_path(cfg, role)} trainable_params={count}",
            flush=True,
        )
    return model


def build_role_policy_bundle(
    *,
    cfg: Dict[str, Any],
    resume_from: str,
    rank: int,
    device: torch.device,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    models: Dict[str, Any] = {}
    tokenizers: Dict[str, Any] = {}
    for role in ROLE_SPECS:
        model_path = get_primary_model_path(cfg, role)
        tokenizers[role.agent_id] = ensure_tokenizer(model_path)
        log_rank0(rank, f"[model] loading base for role={role.role_name}: {model_path}")
        base = load_causal_lm(model_path, device, cfg, train=True)
        models[role.agent_id] = build_single_role_policy(base, cfg, role, resume_from, rank)
    return models, tokenizers


def build_assigned_role_policy(
    *,
    cfg: Dict[str, Any],
    role: RoleSpec,
    resume_from: str,
    rank: int,
    device: torch.device,
) -> Tuple[Any, Any]:
    model_path = get_primary_model_path(cfg, role)
    tokenizer = ensure_tokenizer(model_path)
    log_rank0(rank, f"[model] loading assigned role base role={role.role_name}: {model_path}")
    base = load_causal_lm(model_path, device, cfg, train=True)
    model = build_single_role_policy(base, cfg, role, resume_from, rank)
    return model, tokenizer


def resolve_resume_adapter_dir(resume_path: Path, role: RoleSpec) -> Path:
    adapter_dir = resume_path / f"{role.role_name}_lora"
    nested_dir = adapter_dir / role.adapter_name
    if (nested_dir / "adapter_config.json").exists():
        return nested_dir
    return adapter_dir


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


def encode_prompt(tokenizer, user_prompt: str, max_prompt_length: int, thinking: str, device: torch.device):
    ids, truncated = encode_prompt_token_ids(tokenizer, user_prompt, max_prompt_length, thinking)
    input_ids = torch.tensor([ids], dtype=torch.long)
    attention_mask = torch.ones_like(input_ids)
    return input_ids.to(device), attention_mask.to(device), truncated


def encode_prompt_token_ids(tokenizer, user_prompt: str, max_prompt_length: int, thinking: str) -> Tuple[List[int], bool]:
    formatted = apply_chat_template(tokenizer, user_prompt, thinking)
    encoded = tokenizer(formatted, return_tensors="pt", add_special_tokens=False, truncation=False)
    input_ids = encoded["input_ids"][0].tolist()
    truncated = False
    if len(input_ids) > max_prompt_length:
        input_ids = input_ids[-max_prompt_length:]
        truncated = True
    return [int(token_id) for token_id in input_ids], truncated


@torch.no_grad()
def generate_one_prompt(
    *,
    model,
    tokenizer,
    user_prompt: str,
    device: torch.device,
    thinking: str,
    max_prompt_length: int,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    num_return_sequences: int,
) -> List[GenerationResult]:
    base = unwrap_model(model)
    base.eval()
    input_ids, attention_mask, _ = encode_prompt(tokenizer, user_prompt, max_prompt_length, thinking, device)
    do_sample = float(temperature) > 0.0
    generate_kwargs = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "max_new_tokens": int(max_new_tokens),
        "do_sample": do_sample,
        "top_p": float(top_p),
        "num_return_sequences": int(num_return_sequences),
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
        "use_cache": True,
    }
    if do_sample:
        generate_kwargs["temperature"] = float(temperature)
    outputs = base.generate(**generate_kwargs)
    if isinstance(outputs, torch.Tensor):
        sequences = outputs
    else:
        sequences = outputs.sequences
    prompt_len = input_ids.shape[1]
    results: List[GenerationResult] = []
    for seq in sequences:
        response_ids = seq[prompt_len:].detach().cpu().tolist()
        if tokenizer.eos_token_id in response_ids:
            eos_pos = response_ids.index(tokenizer.eos_token_id)
            kept_ids = response_ids[:eos_pos]
            finish = "stop"
        else:
            kept_ids = response_ids
            finish = "length" if len(response_ids) >= int(max_new_tokens) else "stop"
        text = tokenizer.decode(kept_ids, skip_special_tokens=True).strip()
        results.append(GenerationResult(text=text, token_ids=[int(x) for x in kept_ids], finish_reason=finish))
    return results


def distributed_barrier() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.barrier()


def move_model_to_device(model, device: torch.device | str, *, label: str, rank: int) -> None:
    target = torch.device(device)
    unwrap_model(model).to(target)
    if target.type == "cpu" and torch.cuda.is_available():
        torch.cuda.empty_cache()
    if rank == 0:
        print(f"[device] moved {label} to {target}", flush=True)


def move_optimizer_state_to_device(optimizer, device: torch.device | str) -> None:
    target = torch.device(device)
    for state in optimizer.state.values():
        for key, value in list(state.items()):
            if torch.is_tensor(value):
                state[key] = value.to(target)
    if target.type == "cpu" and torch.cuda.is_available():
        torch.cuda.empty_cache()


def move_role_models_to_device(models: Dict[str, Any], device: torch.device | str, *, label: str, rank: int) -> None:
    for role in ROLE_SPECS:
        model = models.get(role.agent_id)
        if model is not None:
            move_model_to_device(model, device, label=f"{label}.{role.role_name}", rank=rank)


def move_role_optimizer_states_to_device(optimizers: Dict[str, Any], device: torch.device | str) -> None:
    for optimizer in optimizers.values():
        move_optimizer_state_to_device(optimizer, device)


def export_adapters_for_vllm(model, tokenizer, output_dir: Path, epoch: int, step: int, rank: int) -> Path:
    export_dir = output_dir / "vllm_adapters" / f"epoch_{epoch}" / f"step_{step}"
    if isinstance(model, dict):
        role_models: Dict[str, Any] = model
        role_tokenizers: Dict[str, Any] = tokenizer if isinstance(tokenizer, dict) else {}
        if rank == 0:
            if export_dir.exists():
                shutil.rmtree(export_dir)
            export_dir.mkdir(parents=True, exist_ok=True)
            first_tokenizer = next(iter(role_tokenizers.values()), None)
            if first_tokenizer is not None:
                first_tokenizer.save_pretrained(str(export_dir / "tokenizer"))
            for role in ROLE_SPECS:
                base = unwrap_model(role_models[role.agent_id])
                base.set_adapter(role.adapter_name)
                target = export_dir / f"{role.role_name}_lora"
                target.mkdir(parents=True, exist_ok=True)
                base.save_pretrained(str(target), selected_adapters=[role.adapter_name], safe_serialization=True)
                if role.agent_id in role_tokenizers:
                    role_tokenizers[role.agent_id].save_pretrained(str(export_dir / "tokenizers" / role.agent_id))
            print(f"[vllm] exported role-specific LoRA adapters: {export_dir}", flush=True)
        distributed_barrier()
        return export_dir
    role_sharded = False
    assigned_role: Optional[RoleSpec] = None
    # Role-sharded mode stores the runtime assignment on the model wrapper path
    # through a lightweight attribute set in run_training.
    if hasattr(model, "_umarl_assigned_role_id"):
        role_sharded = True
        assigned_role = ROLE_BY_AGENT_ID[str(getattr(model, "_umarl_assigned_role_id"))]
    if role_sharded and assigned_role is not None:
        role_ranks = list(getattr(model, "_umarl_assigned_role_ranks", [rank]))
        is_role_writer = int(rank) == int(role_ranks[0])
        if rank == 0:
            if export_dir.exists():
                shutil.rmtree(export_dir)
            export_dir.mkdir(parents=True, exist_ok=True)
            tokenizer.save_pretrained(str(export_dir / "tokenizer"))
        distributed_barrier()
        if is_role_writer:
            base = unwrap_model(model)
            base.set_adapter(assigned_role.adapter_name)
            target = export_dir / f"{assigned_role.role_name}_lora"
            target.mkdir(parents=True, exist_ok=True)
            base.save_pretrained(str(target), selected_adapters=[assigned_role.adapter_name], safe_serialization=True)
            tokenizer.save_pretrained(str(export_dir / "tokenizers" / assigned_role.agent_id))
            print(
                f"[vllm] exported role adapter role={assigned_role.role_name} rank={rank}: {target}",
                flush=True,
            )
        distributed_barrier()
        if rank == 0:
            print(f"[vllm] exported role-sharded LoRA adapters: {export_dir}", flush=True)
        return export_dir
    if rank == 0:
        if export_dir.exists():
            shutil.rmtree(export_dir)
        export_dir.mkdir(parents=True, exist_ok=True)
        tokenizer.save_pretrained(str(export_dir / "tokenizer"))
        base = unwrap_model(model)
        for role in ROLE_SPECS:
            base.set_adapter(role.adapter_name)
            target = export_dir / f"{role.role_name}_lora"
            target.mkdir(parents=True, exist_ok=True)
            base.save_pretrained(str(target), selected_adapters=[role.adapter_name], safe_serialization=True)
        print(f"[vllm] exported current LoRA adapters: {export_dir}", flush=True)
    distributed_barrier()
    return export_dir


def destroy_vllm_engine(llm: Any) -> None:
    try:
        if hasattr(llm, "llm_engine") and hasattr(llm.llm_engine, "shutdown"):
            llm.llm_engine.shutdown()
    except Exception as exc:
        print(f"[vllm] shutdown warning: {exc}", flush=True)
    try:
        del llm
    except Exception:
        pass
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def normalize_finish_reason(reason: Any) -> str:
    text = str(reason or "").lower()
    if "length" in text:
        return "length"
    if "stop" in text or "eos" in text:
        return "stop"
    return text or "stop"


def generate_primary_rollouts_vllm(
    *,
    tokenizer,
    prompts_by_sample: Sequence[Dict[str, str]],
    adapter_export_dir: Path,
    cfg: Dict[str, Any],
    rank: int,
    local_rank: int,
) -> Dict[int, Dict[str, List[GenerationResult]]]:
    if not prompts_by_sample:
        return {}
    max_prompt = int(get_nested(cfg, "training.max_prompt_length", 2048))
    max_resp = int(get_nested(cfg, "training.max_response_length", 16384))
    max_model_len = int(get_nested(cfg, "training.vllm_max_model_len", get_nested(cfg, "training.max_model_len", max_prompt + max_resp)))
    if max_model_len < max_prompt + max_resp:
        max_model_len = max_prompt + max_resp
        if rank == 0:
            print(f"[vllm] raised max_model_len to prompt+response={max_model_len}", flush=True)
    requested_batch = int(get_nested(cfg, "training.rollout_batch_size", 128))
    fallback_batch = int(get_nested(cfg, "training.rollout_fallback_batch_size", 64))
    max_num_seq_candidates = [requested_batch]
    if fallback_batch > 0 and fallback_batch != requested_batch:
        max_num_seq_candidates.append(fallback_batch)
    k = int(get_nested(cfg, "training.k", 4))
    gpu_util = float(get_nested(cfg, "training.vllm_gpu_memory_utilization", 0.9))

    worker_script = REPO_ROOT / "scripts" / "umarl_vllm_rollout_worker.py"
    if not worker_script.exists():
        raise FileNotFoundError(f"Missing vLLM rollout worker script: {worker_script}")
    work_dir = adapter_export_dir / "worker_io"
    work_dir.mkdir(parents=True, exist_ok=True)
    visible = [item.strip() for item in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if item.strip()]
    physical_gpu = visible[local_rank] if visible and local_rank >= 0 and local_rank < len(visible) else str(local_rank)
    last_error: Optional[str] = None
    for max_num_seqs in max_num_seq_candidates:
        request_path = work_dir / f"rank_{rank}.maxseq_{max_num_seqs}.request.json"
        response_path = work_dir / f"rank_{rank}.maxseq_{max_num_seqs}.response.json"
        request_payload = {
            "model_path": str(cfg["models"]["primary_base_model_path"]),
            "adapter_export_dir": str(adapter_export_dir),
            "prompts_by_sample": list(prompts_by_sample),
            "max_prompt_length": max_prompt,
            "max_response_length": max_resp,
            "max_model_len": max_model_len,
            "max_num_seqs": int(max_num_seqs),
            "k": k,
            "temperature": float(get_nested(cfg, "training.sampling_temperature", 1.0)),
            "top_p": float(get_nested(cfg, "training.top_p", 1.0)),
            "thinking": str(get_nested(cfg, "training.thinking", "yes")),
            "lora_rank": int(get_nested(cfg, "lora.r", 16)),
            "gpu_memory_utilization": gpu_util,
            "enforce_eager": bool(get_nested(cfg, "training.vllm_enforce_eager", False)),
            "bf16": bool(get_nested(cfg, "training.bf16", True)),
            "seed": int(get_nested(cfg, "training.seed", 42)) + int(rank),
        }
        with request_path.open("w", encoding="utf-8") as f:
            json.dump(request_payload, f, ensure_ascii=False)
        if response_path.exists():
            response_path.unlink()
        child_env = os.environ.copy()
        child_env["CUDA_VISIBLE_DEVICES"] = physical_gpu
        child_env["WANDB_MODE"] = "offline"
        child_env["VLLM_ALLOW_LONG_MAX_MODEL_LEN"] = "1"
        child_env["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
        child_env["TOKENIZERS_PARALLELISM"] = "false"
        child_env["PYTHONPATH"] = f"{REPO_ROOT}:{REPO_ROOT / 'verl'}:{child_env.get('PYTHONPATH', '')}"
        for key in list(child_env):
            if key.startswith("TORCHELASTIC_") or key in {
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
                child_env.pop(key, None)
        child_env["MASTER_ADDR"] = "127.0.0.1"
        port = 41000 + int(rank) * 100 + int(max_num_seqs) % 97
        child_env["MASTER_PORT"] = str(port)
        child_env["VLLM_PORT"] = str(port)
        cmd = [
            sys.executable,
            str(worker_script),
            "--request",
            str(request_path),
            "--output",
            str(response_path),
        ]
        try:
            if rank == 0:
                print(
                    f"[vllm] launching primary rollout worker max_num_seqs={max_num_seqs} "
                    f"gpu_memory_utilization={gpu_util} max_model_len={max_model_len} "
                    f"max_prompt={max_prompt} max_response={max_resp}",
                    flush=True,
                )
            completed = subprocess.run(cmd, cwd=str(REPO_ROOT), env=child_env, text=True)
            if completed.returncode != 0:
                raise RuntimeError(f"vLLM worker failed with returncode={completed.returncode}")
            with response_path.open("r", encoding="utf-8") as f:
                payload = json.load(f)
            raw_generations = payload.get("generations")
            if not isinstance(raw_generations, list) or len(raw_generations) != len(prompts_by_sample):
                raise RuntimeError(f"Invalid vLLM worker response shape in {response_path}")
            generations: Dict[int, Dict[str, List[GenerationResult]]] = {}
            for sample_idx, role_map in enumerate(raw_generations):
                generations[sample_idx] = {}
                for role in ROLE_SPECS:
                    raw_items = role_map.get(role.agent_id, [])
                    if len(raw_items) != k:
                        raise RuntimeError(
                            f"vLLM worker returned {len(raw_items)} candidates for role={role.role_name}, expected k={k}"
                        )
                    generations[sample_idx][role.agent_id] = [
                        GenerationResult(
                            text=str(item.get("text", "") or ""),
                            token_ids=[int(token_id) for token_id in (item.get("token_ids") or [])],
                            finish_reason=normalize_finish_reason(item.get("finish_reason")),
                        )
                        for item in raw_items
                    ]
            if rank == 0:
                for role in ROLE_SPECS:
                    total_tokens = sum(
                        len(gen.token_ids)
                        for sample_idx in range(len(prompts_by_sample))
                        for gen in generations[sample_idx][role.agent_id]
                    )
                    print(f"[vllm] generated role={role.role_name} total_tokens={total_tokens}", flush=True)
            return generations
        except Exception as exc:
            last_error = f"{type(exc).__name__}: {exc}"
            if max_num_seqs == max_num_seq_candidates[-1]:
                break
            if rank == 0:
                print(
                    f"[vllm] primary rollout failed with max_num_seqs={max_num_seqs}: {last_error}. "
                    f"Retrying with max_num_seqs={max_num_seq_candidates[-1]}.",
                    flush=True,
                )
    raise RuntimeError(f"vLLM primary rollout failed after fallback attempts: {last_error}")


def load_rollout_shard_records(
    *,
    output_dir: Path,
    epoch: int,
    step: int,
    rank: int,
    expected_count: int,
    expected_k: int,
) -> List[Dict[str, Any]]:
    shard_path = output_dir / "rollouts" / f"epoch_{epoch}" / f"step_{step}.rank_{rank}.jsonl"
    if not shard_path.exists():
        raise FileNotFoundError(f"Missing rollout shard for rank={rank}: {shard_path}")
    records: List[Dict[str, Any]] = []
    with shard_path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON in rollout shard {shard_path}:{line_no}: {exc}") from exc
    if len(records) != expected_count:
        raise ValueError(
            f"Rollout shard {shard_path} has {len(records)} records; expected {expected_count}."
        )
    for record in records:
        if "prompt_text" not in record or "response_token_ids" not in record:
            raise ValueError(f"Rollout shard record missing prompt_text/response_token_ids: {record.get('record_id')}")
        if not math.isfinite(float(record.get("reward", 0.0))):
            raise FloatingPointError(f"Rollout shard has non-finite reward: {record.get('record_id')}")
    group_report = validate_group_structure(records, expected_k=expected_k)
    if int(group_report["bad_group_count"]) != 0:
        raise ValueError(f"Rollout shard has invalid AT-GRPO groups: {group_report}")
    return records


def _write_raw_rollout_shard(output_dir: Path, epoch: int, step: int, rank: int, records: Sequence[Dict[str, Any]]) -> None:
    rollout_dir = output_dir / "rollouts" / f"epoch_{epoch}"
    rollout_dir.mkdir(parents=True, exist_ok=True)
    shard_path = rollout_dir / f"step_{step}.rank_{rank}.jsonl"
    with shard_path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def run_ray_vllm_rollout_and_write_shards(
    *,
    env: UMARLRolloutEnvironment,
    batch_samples: List[Dict[str, Any]],
    cfg: Dict[str, Any],
    adapter_export_dir: Path,
    output_dir: Path,
    epoch: int,
    step: int,
    world_size: int,
) -> None:
    max_prompt = int(get_nested(cfg, "training.max_prompt_length", 2048))
    max_resp = int(get_nested(cfg, "training.max_response_length", 16384))
    max_model_len = int(get_nested(cfg, "training.vllm_max_model_len", get_nested(cfg, "training.max_model_len", max_prompt + max_resp)))
    if max_model_len < max_prompt + max_resp:
        max_model_len = max_prompt + max_resp
    requested_batch = int(get_nested(cfg, "training.rollout_batch_size", 128))
    k = int(get_nested(cfg, "training.k", 4))
    thinking = str(get_nested(cfg, "training.thinking", "yes"))
    ray_tmp = str(get_nested(cfg, "training.ray_temp_dir", str(output_dir / "ray_tmp")))
    ray_num_gpus = int(get_nested(cfg, "training.ray_num_gpus", world_size))
    Path(ray_tmp).mkdir(parents=True, exist_ok=True)

    prompts_by_sample_all = [env.build_all_primary_prompts(sample) for sample in batch_samples]
    role_allocation = get_role_gpu_allocation(cfg, ray_num_gpus)
    primary_requests: List[Dict[str, Any]] = []
    shard_samples_by_rank: Dict[int, List[Dict[str, Any]]] = {}
    shard_prompts_by_rank: Dict[int, List[Dict[str, str]]] = {}
    for shard_rank in range(world_size):
        shard_samples = shard_batch(batch_samples, shard_rank, world_size)
        shard_indices = [idx for idx in range(len(batch_samples)) if idx % world_size == shard_rank]
        shard_prompts = [prompts_by_sample_all[idx] for idx in shard_indices]
        shard_samples_by_rank[shard_rank] = shard_samples
        shard_prompts_by_rank[shard_rank] = shard_prompts

    request_rank = 0
    all_indices = list(range(len(batch_samples)))
    for role in ROLE_SPECS:
        role_worker_count = role_allocation.get(role.agent_id, 0)
        if role_worker_count <= 0:
            continue
        for role_shard_id, sample_indices in enumerate(split_indices(all_indices, role_worker_count)):
            if not sample_indices:
                continue
            primary_requests.append(
                {
                    "rank": request_rank,
                    "role_name": role.role_name,
                    "role_ids": [role.agent_id],
                    "sample_indices": sample_indices,
                    "model_path": get_primary_model_path(cfg, role),
                    "adapter_export_dir": str(adapter_export_dir),
                    "worker_io_dir": str(adapter_export_dir / "ray_worker_io"),
                    "use_subprocess_worker": True,
                    "prompts_by_sample": [prompts_by_sample_all[idx] for idx in sample_indices],
                    "max_prompt_length": max_prompt,
                    "max_response_length": max_resp,
                    "max_model_len": max_model_len,
                    "max_num_seqs": requested_batch,
                    "k": k,
                    "temperature": float(get_nested(cfg, "training.sampling_temperature", 1.0)),
                    "top_p": float(get_nested(cfg, "training.top_p", 1.0)),
                    "thinking": thinking,
                    "lora_rank": int(get_nested(cfg, "lora.r", 16)),
                    "gpu_memory_utilization": float(get_nested(cfg, "training.vllm_gpu_memory_utilization", 0.9)),
                    "enforce_eager": bool(get_nested(cfg, "training.vllm_enforce_eager", False)),
                    "bf16": bool(get_nested(cfg, "training.bf16", True)),
                    "seed": int(get_nested(cfg, "training.seed", 42)) + int(request_rank),
                }
            )
            request_rank += 1

    print(
        f"[ray-rollout] launching role-sharded primary Ray+vLLM requests={len(primary_requests)} "
        f"ray_num_gpus={ray_num_gpus} max_num_seqs={requested_batch} role_allocation={role_allocation}",
        flush=True,
    )
    primary_results = run_primary_rollout_shards_ray(
        requests=primary_requests,
        num_gpus=ray_num_gpus,
        ray_temp_dir=ray_tmp,
    )
    primary_generations_by_sample: Dict[int, Dict[str, List[GenerationResult]]] = {
        idx: {} for idx in range(len(batch_samples))
    }
    for result in primary_results:
        rank_id = int(result["rank"])
        sample_indices = [int(idx) for idx in (result.get("sample_indices") or [])]
        role_ids = [str(role_id) for role_id in (result.get("role_ids") or [])]
        raw_generations = list(result.get("generations") or [])
        if len(raw_generations) != len(sample_indices):
            raise RuntimeError(
                f"Ray primary request rank={rank_id} returned {len(raw_generations)} samples; "
                f"expected {len(sample_indices)}"
            )
        for local_idx, sample_idx in enumerate(sample_indices):
            for role_id in role_ids:
                raw_items = raw_generations[local_idx].get(role_id, [])
                if len(raw_items) != k:
                    raise RuntimeError(
                        f"Ray primary request rank={rank_id} sample_idx={sample_idx} role={role_id} "
                        f"returned {len(raw_items)} candidates; expected {k}"
                    )
                primary_generations_by_sample[sample_idx][role_id] = [
                    GenerationResult(
                        text=str(item.get("text", "") or ""),
                        token_ids=[int(token_id) for token_id in (item.get("token_ids") or [])],
                        finish_reason=normalize_finish_reason(item.get("finish_reason")),
                    )
                    for item in raw_items
                ]
        token_stats = result.get("total_tokens_by_role", {})
        print(
            f"[ray-rollout] primary request rank={rank_id} roles={role_ids} "
            f"samples={len(sample_indices)} token_stats={token_stats}",
            flush=True,
        )
    for sample_idx in range(len(batch_samples)):
        missing_roles = [role.agent_id for role in ROLE_SPECS if role.agent_id not in primary_generations_by_sample[sample_idx]]
        if missing_roles:
            raise RuntimeError(f"Ray primary rollout sample_idx={sample_idx} missing roles: {missing_roles}")

    parsed_cache_by_sample_idx: Dict[int, Dict[str, Any]] = {}
    judge_jobs: List[Dict[str, Any]] = []
    for sample_idx, sample in enumerate(batch_samples):
        generations_by_agent: Dict[str, List[GenerationResult]] = {}
        parsed_by_agent: Dict[str, List[Any]] = {}
        for role in ROLE_SPECS:
            gens = list(primary_generations_by_sample[sample_idx][role.agent_id])
            generations_by_agent[role.agent_id] = gens
            parsed_by_agent[role.agent_id] = [
                env.parse_primary_generation(sample=sample, role=role, generation=gen)
                for gen in gens
            ]
            if role.uses_unsure:
                for candidate_id, parsed in enumerate(parsed_by_agent[role.agent_id]):
                    for local_item_index, item in enumerate(list(getattr(parsed, "unsure_items", []) or [])):
                        prompt = render_direct_judge_prompt(env.direct_judger_prompt, sample, role, item)
                        judge_jobs.append(
                            {
                                "sample_idx": sample_idx,
                                "role_agent_id": role.agent_id,
                                "role_name": role.role_name,
                                "candidate_id": candidate_id,
                                "local_item_index": local_item_index,
                                "item": dict(item),
                                "prompt": prompt,
                                "prompt_hash": prompt_hash(prompt),
                            }
                        )
        parsed_cache_by_sample_idx[sample_idx] = {
            "sample": sample,
            "prompts_by_agent": prompts_by_sample_all[sample_idx],
            "generations_by_agent": generations_by_agent,
            "parsed_by_agent": parsed_by_agent,
        }

    judge_decisions: Dict[Tuple[int, str, int], List[Dict[str, Any]]] = defaultdict(list)
    if judge_jobs:
        judge_workers = min(
            ray_num_gpus,
            int(get_nested(cfg, "training.judge_vllm_num_workers", ray_num_gpus)),
            len(judge_jobs),
        )
        judge_workers = max(1, judge_workers)
        judge_prompt_shards: List[List[Dict[str, Any]]] = [[] for _ in range(judge_workers)]
        for idx, job in enumerate(judge_jobs):
            judge_prompt_shards[idx % judge_workers].append(job)
        judge_max_resp = int(get_nested(cfg, "training.judge_max_response_length", 256))
        judge_max_prompt = int(get_nested(cfg, "training.judge_max_prompt_length", max_prompt))
        judge_max_model_len = int(get_nested(cfg, "training.judge_vllm_max_model_len", judge_max_prompt + judge_max_resp))
        judge_requests = []
        for shard_id, jobs in enumerate(judge_prompt_shards):
            if not jobs:
                continue
            judge_requests.append(
                {
                    "shard_id": shard_id,
                    "model_path": str(cfg["models"]["judge_model_path"]),
                    "worker_io_dir": str(output_dir / "judge_worker_io" / f"epoch_{epoch}" / f"step_{step}"),
                    "use_subprocess_worker": True,
                    "prompts": [str(job["prompt"]) for job in jobs],
                    "max_prompt_length": judge_max_prompt,
                    "max_response_length": judge_max_resp,
                    "max_model_len": judge_max_model_len,
                    "max_num_seqs": int(get_nested(cfg, "training.judge_vllm_max_num_seqs", 256)),
                    "temperature": float(get_nested(cfg, "training.greedy_temperature", 0.0)),
                    "top_p": 1.0,
                    "thinking": thinking,
                    "gpu_memory_utilization": float(get_nested(cfg, "training.judge_vllm_gpu_memory_utilization", get_nested(cfg, "training.vllm_gpu_memory_utilization", 0.9))),
                    "enforce_eager": bool(get_nested(cfg, "training.judge_vllm_enforce_eager", get_nested(cfg, "training.vllm_enforce_eager", False))),
                    "bf16": bool(get_nested(cfg, "training.bf16", True)),
                    "seed": int(get_nested(cfg, "training.seed", 42)) + 1000 + shard_id,
                    "startup_retries": int(get_nested(cfg, "training.judge_vllm_startup_retries", 3)),
                }
            )
        print(
            f"[ray-rollout] launching Judge Ray+vLLM prompts={len(judge_jobs)} shards={len(judge_requests)}",
            flush=True,
        )
        judge_results = run_judge_rollout_shards_ray(
            requests=judge_requests,
            num_gpus=ray_num_gpus,
            ray_temp_dir=ray_tmp,
        )
        judge_by_shard = {int(result["shard_id"]): result for result in judge_results}
        for shard_id, jobs in enumerate(judge_prompt_shards):
            if not jobs:
                continue
            if shard_id not in judge_by_shard:
                raise RuntimeError(f"Ray Judge rollout missing shard_id={shard_id}")
            generations = list(judge_by_shard[shard_id].get("generations", []))
            if len(generations) != len(jobs):
                raise RuntimeError(
                    f"Ray Judge shard={shard_id} returned {len(generations)} generations; expected {len(jobs)}"
                )
            for job, generation in zip(jobs, generations):
                parsed = parse_direct_judge_response(str(generation.get("text", "") or ""), thinking)
                decision = normalize_direct_judge_decision(getattr(parsed, "decision", ""))
                if not bool(getattr(parsed, "is_valid", False)) or decision not in {"RESOLVED_KEEP", "RESOLVED_DROP"}:
                    decision = "RESOLVED_DROP"
                item_tokens = sorted(
                    int(idx)
                    for idx in item_to_token_indices(batch_samples[int(job["sample_idx"])], dict(job["item"]))
                )
                gold_tokens = gold_bad_token_indices(batch_samples[int(job["sample_idx"])])
                key = (
                    int(job["sample_idx"]),
                    str(job["role_agent_id"]),
                    int(job["candidate_id"]),
                )
                judge_decisions[key].append(
                    {
                        "local_item_index": int(job["local_item_index"]),
                        "item": dict(job["item"]),
                        "item_token_indices": item_tokens,
                        "gold_item_label": bool(set(item_tokens) & gold_tokens),
                        "prompt_hash": str(job["prompt_hash"]),
                        "raw_response": str(generation.get("text", "") or ""),
                        "final_response": str(getattr(parsed, "final_response", "") or ""),
                        "parser_valid": bool(getattr(parsed, "is_valid", False)),
                        "decision": decision,
                        "finish_reason": normalize_finish_reason(generation.get("finish_reason")),
                        "generated_token_count": len(generation.get("token_ids") or []),
                    }
                )
        for key in list(judge_decisions):
            judge_decisions[key].sort(key=lambda item: int(item.get("local_item_index", 0)))

    role_sharded = bool(get_nested(cfg, "runtime.role_sharded_policy", False))
    rank_to_role = {int(k): str(v) for k, v in (get_nested(cfg, "runtime.rank_to_role", {}) or {}).items()}
    for shard_rank in range(world_size):
        shard_records: List[Dict[str, Any]] = []
        if role_sharded:
            assigned_role = ROLE_BY_AGENT_ID[rank_to_role[int(shard_rank)]]
            sample_indices = role_sample_indices_for_rank(cfg, shard_rank, len(batch_samples))
        else:
            assigned_role = None
            sample_indices = [idx for idx in range(len(batch_samples)) if idx % world_size == shard_rank]
        for sample_idx in sample_indices:
            sample = batch_samples[sample_idx]
            cached = parsed_cache_by_sample_idx[sample_idx]
            parsed_by_agent_all = cached["parsed_by_agent"]
            generations_by_agent_all = cached["generations_by_agent"]
            prompts_by_agent = cached["prompts_by_agent"]
            for candidate_id in range(k):
                parsed_bundle = {role.agent_id: parsed_by_agent_all[role.agent_id][candidate_id] for role in ROLE_SPECS}
                generation_bundle = {role.agent_id: generations_by_agent_all[role.agent_id][candidate_id] for role in ROLE_SPECS}
                judge_bundle = {
                    role.agent_id: judge_decisions.get((sample_idx, role.agent_id, candidate_id), [])
                    for role in ROLE_SPECS
                }
                rewards = env.score_candidate_bundle(
                    sample=sample,
                    parsed_by_agent=parsed_bundle,
                    judge_decisions_by_agent=judge_bundle,
                )
                built_records = env.build_rollout_records(
                    epoch=epoch,
                    step=step,
                    sample=sample,
                    candidate_id=candidate_id,
                    parsed_by_agent=parsed_bundle,
                    generations_by_agent=generation_bundle,
                    prompts_by_agent=prompts_by_agent,
                    judge_decisions_by_agent=judge_bundle,
                    reward_by_agent=rewards,
                )
                if assigned_role is not None:
                    built_records = [record for record in built_records if record["agent_key"] == assigned_role.agent_id]
                shard_records.extend(built_records)
        expected = len(sample_indices) * (1 if role_sharded else len(ROLE_SPECS)) * k
        if len(shard_records) != expected:
            raise RuntimeError(f"Ray rollout built {len(shard_records)} records for rank={shard_rank}; expected {expected}")
        _write_raw_rollout_shard(output_dir, epoch, step, shard_rank, shard_records)
        print(f"[ray-rollout] wrote raw shard rank={shard_rank} records={len(shard_records)}", flush=True)
    shutdown_ray()


def make_lm_batch(
    *,
    tokenizer,
    records: Sequence[Dict[str, Any]],
    max_prompt_length: int,
    max_response_length: int,
    thinking: str,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    input_rows: List[torch.Tensor] = []
    label_rows: List[torch.Tensor] = []
    response_masks: List[torch.Tensor] = []
    prompt_lens: List[int] = []
    for record in records:
        prompt_ids, _, _ = encode_prompt(tokenizer, str(record["prompt_text"]), max_prompt_length, thinking, device=torch.device("cpu"))
        prompt = prompt_ids[0].cpu().long()
        response_ids = [int(x) for x in (record.get("response_token_ids") or [])[:max_response_length]]
        if not response_ids:
            response_ids = [tokenizer.eos_token_id]
        response = torch.tensor(response_ids, dtype=torch.long)
        full = torch.cat([prompt, response], dim=0)
        labels = full.clone()
        labels[: len(prompt)] = -100
        response_mask = torch.zeros_like(full, dtype=torch.bool)
        response_mask[len(prompt) :] = True
        input_rows.append(full)
        label_rows.append(labels)
        response_masks.append(response_mask)
        prompt_lens.append(len(prompt))

    max_len = max(int(row.numel()) for row in input_rows)
    input_batch = torch.full((len(input_rows), max_len), tokenizer.pad_token_id, dtype=torch.long)
    label_batch = torch.full((len(input_rows), max_len), -100, dtype=torch.long)
    attn_batch = torch.zeros((len(input_rows), max_len), dtype=torch.long)
    mask_batch = torch.zeros((len(input_rows), max_len), dtype=torch.bool)
    for idx, (inp, labels, mask) in enumerate(zip(input_rows, label_rows, response_masks)):
        length = inp.numel()
        input_batch[idx, :length] = inp
        label_batch[idx, :length] = labels
        attn_batch[idx, :length] = 1
        mask_batch[idx, :length] = mask
    return input_batch.to(device), attn_batch.to(device), label_batch.to(device), mask_batch.to(device)


def sequence_log_probs(model, input_ids, attention_mask, labels) -> Tuple[torch.Tensor, torch.Tensor]:
    outputs = model(input_ids=input_ids, attention_mask=attention_mask)
    logits = outputs.logits[:, :-1, :]
    shifted_labels = labels[:, 1:]
    valid = shifted_labels.ne(-100)
    token_count = valid.float().sum(dim=-1).clamp_min(1.0)
    if not bool(valid.any()):
        return torch.zeros(input_ids.shape[0], dtype=torch.float32, device=input_ids.device), token_count
    # Avoid materializing a [response_tokens, vocab] fp32 tensor for long Qwen
    # generations. Cross entropy keeps the same objective but is much less
    # memory hungry than gathering selected logits and calling log_softmax.
    flat_loss = F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]),
        shifted_labels.reshape(-1),
        ignore_index=-100,
        reduction="none",
    )
    token_logp = -flat_loss.view_as(shifted_labels)
    token_logp = token_logp.masked_fill(~valid, 0.0)
    seq_logp = token_logp.float().sum(dim=-1)
    return seq_logp, token_count


def compute_old_logps(model, tokenizer, records, cfg, device, thinking: str, micro_batch_size: int) -> Dict[str, Tuple[float, float]]:
    out: Dict[str, Tuple[float, float]] = {}
    max_prompt = int(get_nested(cfg, "training.max_prompt_length", 8192))
    max_resp = int(
        get_nested(
            cfg,
            "training.old_logprob_max_response_length",
            get_nested(cfg, "training.update_max_response_length", get_nested(cfg, "training.max_response_length", 8192)),
        )
    )
    base = unwrap_model(model)
    base.eval()
    with torch.no_grad():
        for start in range(0, len(records), micro_batch_size):
            batch_records = records[start : start + micro_batch_size]
            input_ids, attention_mask, labels, _ = make_lm_batch(
                tokenizer=tokenizer,
                records=batch_records,
                max_prompt_length=max_prompt,
                max_response_length=max_resp,
                thinking=thinking,
                device=device,
            )
            seq_logp, token_count = sequence_log_probs(model, input_ids, attention_mask, labels)
            for record, logp, count in zip(batch_records, seq_logp, token_count):
                out[str(record["record_id"])] = (float(logp.detach().cpu()), float(count.detach().cpu()))
    return out


def ppo_update_role(
    *,
    model,
    optimizer,
    tokenizer,
    role: RoleSpec,
    records: List[Dict[str, Any]],
    old_logps: Dict[str, Tuple[float, float]],
    cfg: Dict[str, Any],
    device: torch.device,
    thinking: str,
    world_size: int,
    rank: int,
    process_group: Any = None,
) -> Dict[str, float]:
    if not records:
        return {"loss": 0.0, "grad_norm": 0.0}
    set_active_adapter(model, role.adapter_name)
    model.train()
    optimizer.zero_grad(set_to_none=True)
    max_prompt = int(get_nested(cfg, "training.max_prompt_length", 8192))
    max_resp = int(get_nested(cfg, "training.update_max_response_length", get_nested(cfg, "training.max_response_length", 8192)))
    micro = int(get_nested(cfg, "training.micro_batch_size", 1))
    clip_ratio = float(get_nested(cfg, "training.clip_ratio", 0.2))
    loss_values: List[float] = []
    for start in range(0, len(records), micro):
        batch_records = records[start : start + micro]
        if rank == 0:
            print(f"[update] role={role.role_name} micro={start // max(1, micro) + 1}/{math.ceil(len(records) / max(1, micro))}", flush=True)
        input_ids, attention_mask, labels, _ = make_lm_batch(
            tokenizer=tokenizer,
            records=batch_records,
            max_prompt_length=max_prompt,
            max_response_length=max_resp,
            thinking=thinking,
            device=device,
        )
        seq_logp, token_count = sequence_log_probs(model, input_ids, attention_mask, labels)
        old_mean_logps = []
        advantages = []
        for record, count in zip(batch_records, token_count):
            old_sum, old_count = old_logps[str(record["record_id"])]
            old_mean_logps.append(old_sum / max(1.0, old_count))
            advantages.append(float(record.get("advantage", 0.0)))
        old_mean = torch.tensor(old_mean_logps, dtype=torch.float32, device=device)
        adv = torch.tensor(advantages, dtype=torch.float32, device=device)
        cur_mean = seq_logp.float() / token_count.float().clamp_min(1.0)
        log_ratio = (cur_mean - old_mean).clamp(-20.0, 20.0)
        ratio = torch.exp(log_ratio)
        unclipped = ratio * adv
        clipped = torch.clamp(ratio, 1.0 - clip_ratio, 1.0 + clip_ratio) * adv
        loss = -torch.minimum(unclipped, clipped).mean()
        if torch.isfinite(loss):
            loss.backward()
            loss_values.append(float(loss.detach().cpu()))
        else:
            raise FloatingPointError(f"Non-finite loss for role={role.role_name}")
    grad_clip = float(get_nested(cfg, "training.grad_clip", 1.0))
    if rank == 0:
        print(f"[update] role={role.role_name} sync_grads", flush=True)
    grad_norm_value = sync_and_clip_trainable_grads(
        model,
        world_size,
        role.adapter_name,
        grad_clip,
        process_group=process_group,
    )
    if rank == 0:
        print(f"[update] role={role.role_name} optimizer_step grad_norm={grad_norm_value:.6f}", flush=True)
    optimizer.step()
    return {
        "loss": float(sum(loss_values) / max(1, len(loss_values))),
        "grad_norm": float(grad_norm_value),
    }


def shard_batch(batch: Sequence[Dict[str, Any]], rank: int, world_size: int) -> List[Dict[str, Any]]:
    return [item for idx, item in enumerate(batch) if idx % world_size == rank]


def all_reduce_float_dict(values: Dict[str, float], device: torch.device, op: str = "sum") -> Dict[str, float]:
    if not (dist.is_available() and dist.is_initialized()):
        return values
    keys = sorted(values)
    backend = dist.get_backend()
    reduce_device = torch.device("cpu") if backend == "gloo" else device
    tensor = torch.tensor([float(values[key]) for key in keys], dtype=torch.float64, device=reduce_device)
    dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    return {key: float(tensor[idx].cpu()) for idx, key in enumerate(keys)}


def mcc_from_confusion(tp: float, tn: float, fp: float, fn: float) -> float:
    denom = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    if denom <= 0.0 or not math.isfinite(denom):
        return 0.0
    return float(max(-1.0, min(1.0, (tp * tn - fp * fn) / denom)))


def f1_from_confusion(tp: float, fp: float, fn: float) -> float:
    denom = (2.0 * tp) + fp + fn
    if denom <= 0.0 or not math.isfinite(denom):
        return 0.0
    return float((2.0 * tp) / denom)


def add_judge_confusion(summary: Dict[str, float], records: Sequence[Dict[str, Any]]) -> None:
    item_tp = item_tn = item_fp = item_fn = 0.0
    token_tp = token_tn = token_fp = token_fn = 0.0
    parser_invalid = 0.0
    generated_tokens = 0.0
    for record in records:
        gold_tokens = set(int(idx) for idx in (record.get("gold_bad_tokens") or []))
        token_pred: Dict[int, bool] = {}
        token_gold: Dict[int, bool] = {}
        for decision in record.get("judge_decisions") or []:
            pred_keep = str(decision.get("decision", "") or "").upper() == "RESOLVED_KEEP"
            if not bool(decision.get("parser_valid", False)):
                parser_invalid += 1.0
            generated_tokens += float(int(decision.get("generated_token_count", 0) or 0))
            item_tokens = set(int(idx) for idx in (decision.get("item_token_indices") or []))
            gold_item = bool(decision.get("gold_item_label", bool(item_tokens & gold_tokens)))
            if pred_keep and gold_item:
                item_tp += 1.0
            elif pred_keep and not gold_item:
                item_fp += 1.0
            elif (not pred_keep) and gold_item:
                item_fn += 1.0
            else:
                item_tn += 1.0
            for idx in item_tokens:
                token_pred[idx] = bool(token_pred.get(idx, False) or pred_keep)
                token_gold[idx] = idx in gold_tokens
        for idx, pred_keep in token_pred.items():
            gold_token = bool(token_gold.get(idx, False))
            if pred_keep and gold_token:
                token_tp += 1.0
            elif pred_keep and not gold_token:
                token_fp += 1.0
            elif (not pred_keep) and gold_token:
                token_fn += 1.0
            else:
                token_tn += 1.0
    summary["judge_item_tp"] = item_tp
    summary["judge_item_tn"] = item_tn
    summary["judge_item_fp"] = item_fp
    summary["judge_item_fn"] = item_fn
    summary["judge_token_tp"] = token_tp
    summary["judge_token_tn"] = token_tn
    summary["judge_token_fp"] = token_fp
    summary["judge_token_fn"] = token_fn
    summary["judge_parser_invalid_count"] = parser_invalid
    summary["judge_generated_tokens_sum"] = generated_tokens
    summary["judge_item_count"] = item_tp + item_tn + item_fp + item_fn
    summary["judge_token_count"] = token_tp + token_tn + token_fp + token_fn


def summarize_records(records: Sequence[Dict[str, Any]], expected_k: int) -> Dict[str, float]:
    summary: Dict[str, float] = defaultdict(float)
    n = float(max(1, len(records)))
    rewards = [float(r["reward"]) for r in records]
    mean = sum(rewards) / n
    std = math.sqrt(sum((r - mean) ** 2 for r in rewards) / n)
    summary["count"] = float(len(records))
    summary["reward_sum"] = float(sum(rewards))
    summary["reward_sq_sum"] = float(sum(r * r for r in rewards))
    summary["parser_invalid_count"] = float(sum(1 for r in records if not r["parser_valid"]))
    summary["format_invalid_count"] = float(sum(1 for r in records if not r["format_valid"]))
    summary["span_align_invalid_count"] = float(sum(1 for r in records if not r["span_align_valid"]))
    summary["missing_think_end_at_trunc_count"] = float(sum(1 for r in records if r["missing_think_end_at_trunc"]))
    summary["missing_think_end_any_count"] = float(sum(1 for r in records if r["missing_think_end_any"]))
    summary["unsure_count_sum"] = float(sum(len(r.get("unsure_items") or []) for r in records))
    summary["sure_count_sum"] = float(sum(len(r.get("sure_items") or []) for r in records))
    summary["pred_bad_count_sum"] = float(sum(len(r.get("P_tokens") or []) for r in records))
    summary["generated_tokens_sum"] = float(sum(int(r.get("generated_token_count", 0)) for r in records))
    add_judge_confusion(summary, records)
    for comp in ["R_sys", "R_eff", "R_cand", "R_item", "R_budget", "R_dup", "R_delta"]:
        summary[f"{comp}_sum"] = float(sum(float((r.get("reward_components") or {}).get(comp, 0.0)) for r in records))
    group_report = validate_group_structure(records, expected_k=expected_k)
    summary["bad_group_count"] = float(group_report["bad_group_count"])
    summary["zero_reward_variance_group_count"] = float(group_report["zero_reward_variance_group_count"])
    for role in ROLE_SPECS:
        role_records = [r for r in records if str(r.get("role_name")) == role.role_name]
        prefix = f"role_{role.role_name}"
        summary[f"{prefix}_count"] = float(len(role_records))
        summary[f"{prefix}_reward_sum"] = 0.0
        summary[f"{prefix}_reward_sq_sum"] = 0.0
        summary[f"{prefix}_valid_sum"] = 0.0
        summary[f"{prefix}_parser_invalid_count"] = 0.0
        summary[f"{prefix}_format_invalid_count"] = 0.0
        summary[f"{prefix}_span_align_invalid_count"] = 0.0
        summary[f"{prefix}_missing_think_end_at_trunc_count"] = 0.0
        summary[f"{prefix}_missing_think_end_any_count"] = 0.0
        summary[f"{prefix}_unsure_count_sum"] = 0.0
        summary[f"{prefix}_sure_count_sum"] = 0.0
        summary[f"{prefix}_pred_bad_count_sum"] = 0.0
        summary[f"{prefix}_generated_tokens_sum"] = 0.0
        for comp in ["R_sys", "R_eff", "R_cand", "R_item", "R_budget", "R_dup", "R_delta"]:
            summary[f"{prefix}_{comp}_sum"] = 0.0
        if role_records:
            summary[f"{prefix}_reward_sum"] = float(sum(float(r["reward"]) for r in role_records))
            summary[f"{prefix}_reward_sq_sum"] = float(sum(float(r["reward"]) ** 2 for r in role_records))
            summary[f"{prefix}_valid_sum"] = float(sum(int(r["V_i"]) for r in role_records))
            summary[f"{prefix}_parser_invalid_count"] = float(sum(1 for r in role_records if not r["parser_valid"]))
            summary[f"{prefix}_format_invalid_count"] = float(sum(1 for r in role_records if not r["format_valid"]))
            summary[f"{prefix}_span_align_invalid_count"] = float(sum(1 for r in role_records if not r["span_align_valid"]))
            summary[f"{prefix}_missing_think_end_at_trunc_count"] = float(sum(1 for r in role_records if r["missing_think_end_at_trunc"]))
            summary[f"{prefix}_missing_think_end_any_count"] = float(sum(1 for r in role_records if r["missing_think_end_any"]))
            summary[f"{prefix}_unsure_count_sum"] = float(sum(len(r.get("unsure_items") or []) for r in role_records))
            summary[f"{prefix}_sure_count_sum"] = float(sum(len(r.get("sure_items") or []) for r in role_records))
            summary[f"{prefix}_pred_bad_count_sum"] = float(sum(len(r.get("P_tokens") or []) for r in role_records))
            summary[f"{prefix}_generated_tokens_sum"] = float(sum(int(r.get("generated_token_count", 0)) for r in role_records))
            for comp in ["R_sys", "R_eff", "R_cand", "R_item", "R_budget", "R_dup", "R_delta"]:
                summary[f"{prefix}_{comp}_sum"] = float(
                    sum(float((r.get("reward_components") or {}).get(comp, 0.0)) for r in role_records)
                )
    return dict(summary)


def build_wandb_metrics(summary: Dict[str, float], update_metrics: Dict[str, float], lr: float) -> Dict[str, float]:
    count = max(1.0, summary.get("count", 0.0))
    reward_mean = summary.get("reward_sum", 0.0) / count
    reward_var = max(0.0, summary.get("reward_sq_sum", 0.0) / count - reward_mean * reward_mean)
    metrics = {
        "train/mean_reward": reward_mean,
        "train/reward_std": math.sqrt(reward_var),
        "train/zero_reward_variance_group_count": summary.get("zero_reward_variance_group_count", 0.0),
        "train/parser_invalid_count": summary.get("parser_invalid_count", 0.0),
        "train/format_invalid_count": summary.get("format_invalid_count", 0.0),
        "train/span_align_invalid_count": summary.get("span_align_invalid_count", 0.0),
        "train/avg_unsure_count_per_response": summary.get("unsure_count_sum", 0.0) / count,
        "train/avg_sure_count_per_response": summary.get("sure_count_sum", 0.0) / count,
        "train/avg_predicted_bad_token_count": summary.get("pred_bad_count_sum", 0.0) / count,
        "train/avg_generated_tokens": summary.get("generated_tokens_sum", 0.0) / count,
        "train/lr": lr,
        "train/loss": update_metrics.get("loss", 0.0),
        "train/grad_norm": update_metrics.get("grad_norm", 0.0),
        "judge/unsure_item_mcc": mcc_from_confusion(
            summary.get("judge_item_tp", 0.0),
            summary.get("judge_item_tn", 0.0),
            summary.get("judge_item_fp", 0.0),
            summary.get("judge_item_fn", 0.0),
        ),
        "judge/unsure_item_f1": f1_from_confusion(
            summary.get("judge_item_tp", 0.0),
            summary.get("judge_item_fp", 0.0),
            summary.get("judge_item_fn", 0.0),
        ),
        "judge/unsure_token_mcc": mcc_from_confusion(
            summary.get("judge_token_tp", 0.0),
            summary.get("judge_token_tn", 0.0),
            summary.get("judge_token_fp", 0.0),
            summary.get("judge_token_fn", 0.0),
        ),
        "judge/unsure_token_f1": f1_from_confusion(
            summary.get("judge_token_tp", 0.0),
            summary.get("judge_token_fp", 0.0),
            summary.get("judge_token_fn", 0.0),
        ),
        "judge/unsure_item_count": summary.get("judge_item_count", 0.0),
        "judge/unsure_token_count": summary.get("judge_token_count", 0.0),
        "judge/parser_invalid_count": summary.get("judge_parser_invalid_count", 0.0),
        "judge/avg_generated_tokens": summary.get("judge_generated_tokens_sum", 0.0)
        / max(1.0, summary.get("judge_item_count", 0.0)),
    }
    for comp in ["R_sys", "R_eff", "R_cand", "R_item", "R_budget", "R_dup", "R_delta"]:
        metrics[f"train/mean_{comp}"] = summary.get(f"{comp}_sum", 0.0) / count
    for role in ROLE_SPECS:
        prefix = f"role_{role.role_name}"
        role_count = max(1.0, summary.get(f"{prefix}_count", 0.0))
        role_mean = summary.get(f"{prefix}_reward_sum", 0.0) / role_count
        role_var = max(0.0, summary.get(f"{prefix}_reward_sq_sum", 0.0) / role_count - role_mean * role_mean)
        metrics[f"agent/{role.role_name}/mean_reward"] = role_mean
        metrics[f"agent/{role.role_name}/reward_std"] = math.sqrt(role_var)
        metrics[f"agent/{role.role_name}/V_valid_rate"] = summary.get(f"{prefix}_valid_sum", 0.0) / role_count
        metrics[f"agent/{role.role_name}/parser_invalid_count"] = summary.get(f"{prefix}_parser_invalid_count", 0.0)
        metrics[f"agent/{role.role_name}/format_invalid_count"] = summary.get(f"{prefix}_format_invalid_count", 0.0)
        metrics[f"agent/{role.role_name}/span_align_invalid_count"] = summary.get(f"{prefix}_span_align_invalid_count", 0.0)
        metrics[f"agent/{role.role_name}/avg_unsure_count"] = summary.get(f"{prefix}_unsure_count_sum", 0.0) / role_count
        metrics[f"agent/{role.role_name}/avg_sure_count"] = summary.get(f"{prefix}_sure_count_sum", 0.0) / role_count
        metrics[f"agent/{role.role_name}/avg_predicted_bad_token_count"] = summary.get(f"{prefix}_pred_bad_count_sum", 0.0) / role_count
        metrics[f"agent/{role.role_name}/avg_generated_tokens"] = summary.get(f"{prefix}_generated_tokens_sum", 0.0) / role_count
        for comp in ["R_sys", "R_eff", "R_cand", "R_item", "R_budget", "R_dup", "R_delta"]:
            metrics[f"agent/{role.role_name}/{comp}_mean"] = summary.get(f"{prefix}_{comp}_sum", 0.0) / role_count
    return metrics


def write_rollout_logs(records: List[Dict[str, Any]], output_dir: Path, epoch: int, step: int, rank: int, world_size: int) -> None:
    rollout_dir = output_dir / "rollouts" / f"epoch_{epoch}"
    rollout_dir.mkdir(parents=True, exist_ok=True)
    rank_path = rollout_dir / f"step_{step}.rank_{rank}.jsonl"
    with rank_path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    if dist.is_available() and dist.is_initialized():
        dist.barrier()
    if rank == 0:
        final_path = rollout_dir / f"step_{step}.jsonl"
        with final_path.open("w", encoding="utf-8") as out:
            for r in range(world_size):
                part = rollout_dir / f"step_{step}.rank_{r}.jsonl"
                deadline = time.time() + 600.0
                while not part.exists() and time.time() < deadline:
                    time.sleep(0.25)
                if not part.exists():
                    raise TimeoutError(f"Timed out waiting for rollout shard: {part}")
                with part.open("r", encoding="utf-8") as f:
                    shutil.copyfileobj(f, out)
        print(f"[rollout] wrote merged rollout log: {final_path}", flush=True)
    if dist.is_available() and dist.is_initialized():
        dist.barrier()


def write_metrics_log(metrics: Dict[str, float], output_dir: Path, epoch: int, step: int, rank: int) -> None:
    if rank != 0:
        return
    metrics_dir = output_dir / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    row = {"epoch": epoch, "step": step, **{key: float(value) for key, value in metrics.items()}}
    with (metrics_dir / "metrics.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def sample_example_id(sample: Dict[str, Any], fallback_idx: int = 0) -> str:
    return str(sample.get("sample_id", "") or sample.get("id", "") or sample.get("sample_index", fallback_idx))


def resolve_reuse_rollout_shard(reuse_dir: Path, source_epoch: int, source_step: int, rank: int) -> Path:
    candidates = [
        reuse_dir / f"step_{source_step}.rank_{rank}.jsonl",
        reuse_dir / f"epoch_{source_epoch}" / f"step_{source_step}.rank_{rank}.jsonl",
        reuse_dir / "rollouts" / f"epoch_{source_epoch}" / f"step_{source_step}.rank_{rank}.jsonl",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        "Missing reusable rollout shard. Tried: "
        + ", ".join(str(candidate) for candidate in candidates)
    )


def load_reused_rollout_records(
    *,
    reuse_dir: Path,
    source_epoch: int,
    source_step: int,
    target_epoch: int,
    target_step: int,
    rank: int,
    expected_count: int,
    expected_k: int,
) -> List[Dict[str, Any]]:
    shard_path = resolve_reuse_rollout_shard(reuse_dir, source_epoch, source_step, rank)
    records: List[Dict[str, Any]] = []
    with shard_path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON in reused rollout shard {shard_path}:{line_no}: {exc}") from exc
            record["epoch"] = target_epoch
            record["step"] = target_step
            record["reused_from_rollout"] = str(shard_path)
            records.append(record)

    if len(records) != expected_count:
        raise ValueError(
            f"Reusable rollout shard {shard_path} has {len(records)} records; expected {expected_count}. "
            "Refusing to update on a partial or mismatched rollout."
        )
    for record in records:
        if "prompt_text" not in record or "response_token_ids" not in record:
            raise ValueError(f"Reusable rollout record missing prompt_text/response_token_ids: {record.get('record_id')}")
        if not math.isfinite(float(record.get("reward", 0.0))):
            raise FloatingPointError(f"Reusable rollout has non-finite reward: {record.get('record_id')}")
    group_report = validate_group_structure(records, expected_k=expected_k)
    if int(group_report["bad_group_count"]) != 0:
        raise ValueError(f"Reusable rollout has invalid AT-GRPO groups: {group_report}")
    return records


def refresh_reused_rollout_records(
    *,
    env: UMARLRolloutEnvironment,
    records: List[Dict[str, Any]],
    local_samples: List[Dict[str, Any]],
    epoch: int,
    step: int,
    expected_k: int,
) -> List[Dict[str, Any]]:
    """Reuse expensive generations/Judge decisions but recompute current rewards.

    Rollout jsonl stores generated text, parser fields, items, and Judge outputs.
    After changing reward gates, old reward/advantage values must not be trusted.
    """
    sample_by_id = {sample_example_id(sample, idx): sample for idx, sample in enumerate(local_samples)}
    role_by_key = {role.agent_id: role for role in ROLE_SPECS}
    role_by_numeric = {role.numeric_id: role for role in ROLE_SPECS}
    by_example_candidate: Dict[Tuple[str, int], Dict[str, Dict[str, Any]]] = defaultdict(dict)

    for record in records:
        example_id = str(record.get("example_id", ""))
        if example_id not in sample_by_id:
            raise ValueError(f"Reusable rollout example_id does not match current batch shard: {example_id}")
        candidate_id = int(record.get("candidate_id", -1))
        agent_key = str(record.get("agent_key", "") or "")
        if not agent_key:
            agent_key = role_by_numeric[int(record["agent_id"])].agent_id
            record["agent_key"] = agent_key
        if agent_key not in role_by_key:
            raise ValueError(f"Reusable rollout has unknown agent_key={agent_key!r}: {record.get('record_id')}")
        by_example_candidate[(example_id, candidate_id)][agent_key] = record

    expected_bundle_count = len(local_samples) * expected_k
    if len(by_example_candidate) != expected_bundle_count:
        raise ValueError(
            f"Reusable rollout has {len(by_example_candidate)} example/candidate bundles; "
            f"expected {expected_bundle_count}."
        )

    for (example_id, candidate_id), role_records in by_example_candidate.items():
        missing_roles = [role.agent_id for role in ROLE_SPECS if role.agent_id not in role_records]
        if missing_roles:
            raise ValueError(f"Reusable rollout missing roles for {example_id} candidate={candidate_id}: {missing_roles}")
        sample = sample_by_id[example_id]
        parsed_by_agent: Dict[str, Any] = {}
        judge_by_agent: Dict[str, List[Dict[str, Any]]] = {}
        for role in ROLE_SPECS:
            record = role_records[role.agent_id]
            parser_valid = bool(record.get("parser_valid", False))
            missing_any = bool(record.get("missing_think_end_any", False))
            format_valid = bool(record.get("format_valid", parser_valid and not missing_any))
            span_align_valid = bool(record.get("span_align_valid", False))
            v_i = int(parser_valid and format_valid and span_align_valid)
            parsed_by_agent[role.agent_id] = SimpleNamespace(
                agent_id=role.agent_id,
                V_i=v_i,
                sure_items=list(record.get("sure_items", []) or []),
                unsure_items=list(record.get("unsure_items", []) or []),
                parser_valid=parser_valid,
                format_valid=format_valid,
                span_align_valid=span_align_valid,
                missing_think_end_any=missing_any,
                missing_think_end_at_trunc=bool(record.get("missing_think_end_at_trunc", False)),
            )
            judge_by_agent[role.agent_id] = list(record.get("judge_decisions", []) or [])
            record["epoch"] = int(epoch)
            record["step"] = int(step)
            record["parser_valid"] = parser_valid
            record["format_valid"] = format_valid
            record["span_align_valid"] = span_align_valid
            record["V_i"] = v_i
            record["group_key"] = group_key(example_id, str(role.numeric_id), 0)
            record["record_id"] = f"{example_id}::{role.agent_id}::{candidate_id}"

        rewards = env.score_candidate_bundle(
            sample=sample,
            parsed_by_agent=parsed_by_agent,
            judge_decisions_by_agent=judge_by_agent,
        )
        for role in ROLE_SPECS:
            record = role_records[role.agent_id]
            reward_info = rewards[role.agent_id]
            record["reward"] = float(reward_info["reward"])
            record["reward_components"] = dict(reward_info["reward_components"])
            record["E_i_tokens"] = sorted(int(idx) for idx in reward_info.get("E_i_tokens", []))
            record["Q_i_tokens"] = sorted(int(idx) for idx in reward_info.get("Q_i_tokens", []))
            record["P_tokens"] = sorted(int(idx) for idx in reward_info.get("P_tokens", []))
            record["gold_bad_tokens"] = sorted(int(idx) for idx in reward_info.get("gold_bad_tokens", []))
            record["recomputed_reward_after_reuse"] = True

    group_report = validate_group_structure(records, expected_k=expected_k)
    if int(group_report["bad_group_count"]) != 0:
        raise ValueError(f"Recomputed reusable rollout has invalid AT-GRPO groups: {group_report}")
    return records


def save_adapters(model, tokenizer, output_dir: Path, epoch: int, rank: int, optimizer=None, cfg: Optional[Dict[str, Any]] = None) -> None:
    ckpt_dir = output_dir / "checkpoints" / f"epoch_{epoch}"
    role_sharded = bool(hasattr(model, "_umarl_assigned_role_id"))
    if rank == 0:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
    distributed_barrier()
    if role_sharded:
        assigned_role = ROLE_BY_AGENT_ID[str(getattr(model, "_umarl_assigned_role_id"))]
        role_ranks = [int(item) for item in getattr(model, "_umarl_assigned_role_ranks", [rank])]
        is_role_writer = int(rank) == int(role_ranks[0])
        if rank == 0:
            tokenizer.save_pretrained(str(ckpt_dir / "tokenizer"))
        if is_role_writer:
            base = unwrap_model(model)
            base.set_adapter(assigned_role.adapter_name)
            target = ckpt_dir / f"{assigned_role.role_name}_lora"
            target.mkdir(parents=True, exist_ok=True)
            base.save_pretrained(str(target), selected_adapters=[assigned_role.adapter_name], safe_serialization=True)
            tokenizer.save_pretrained(str(ckpt_dir / "tokenizers" / assigned_role.agent_id))
        distributed_barrier()
        if rank == 0:
            with (ckpt_dir / "trainer_state.json").open("w", encoding="utf-8") as f:
                json.dump(
                    {
                        "epoch": epoch,
                        "roles": [role.role_name for role in ROLE_SPECS],
                        "optimizer_state_saved": False,
                        "role_sharded_policy": True,
                    },
                    f,
                    indent=2,
                )
            print(f"[checkpoint] saved role-sharded epoch={epoch} to {ckpt_dir}", flush=True)
        return
    if rank != 0:
        return
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    if isinstance(model, dict):
        role_models: Dict[str, Any] = model
        role_tokenizers: Dict[str, Any] = tokenizer if isinstance(tokenizer, dict) else {}
        first_tokenizer = next(iter(role_tokenizers.values()), None)
        if first_tokenizer is not None:
            first_tokenizer.save_pretrained(str(ckpt_dir / "tokenizer"))
        for role in ROLE_SPECS:
            base = unwrap_model(role_models[role.agent_id])
            base.set_adapter(role.adapter_name)
            target = ckpt_dir / f"{role.role_name}_lora"
            target.mkdir(parents=True, exist_ok=True)
            base.save_pretrained(str(target), selected_adapters=[role.adapter_name], safe_serialization=True)
            if role.agent_id in role_tokenizers:
                role_tokenizers[role.agent_id].save_pretrained(str(ckpt_dir / "tokenizers" / role.agent_id))
    else:
        base = unwrap_model(model)
        tokenizer.save_pretrained(str(ckpt_dir / "tokenizer"))
        for role in ROLE_SPECS:
            base.set_adapter(role.adapter_name)
            target = ckpt_dir / f"{role.role_name}_lora"
            target.mkdir(parents=True, exist_ok=True)
            base.save_pretrained(str(target), selected_adapters=[role.adapter_name], safe_serialization=True)
    save_optimizer_state = bool(get_nested(cfg or {}, "checkpoint.save_optimizer_state", False))
    if optimizer is not None and save_optimizer_state:
        if isinstance(optimizer, dict):
            opt_dir = ckpt_dir / "optimizers"
            opt_dir.mkdir(parents=True, exist_ok=True)
            for role in ROLE_SPECS:
                if role.agent_id in optimizer:
                    torch.save(optimizer[role.agent_id].state_dict(), opt_dir / f"{role.agent_id}.pt")
        else:
            torch.save(optimizer.state_dict(), ckpt_dir / "optimizer.pt")
    elif optimizer is not None:
        print("[checkpoint] skipped optimizer.pt because checkpoint.save_optimizer_state=false", flush=True)
    with (ckpt_dir / "trainer_state.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                "epoch": epoch,
                "roles": [role.role_name for role in ROLE_SPECS],
                "optimizer_state_saved": bool(optimizer is not None and save_optimizer_state),
            },
            f,
            indent=2,
        )
    print(f"[checkpoint] saved epoch={epoch} to {ckpt_dir}", flush=True)


def save_rank_rng_state(ckpt_dir: Path, rank: int) -> None:
    state_dir = ckpt_dir / "rank_states"
    state_dir.mkdir(parents=True, exist_ok=True)
    state = {
        "python_random_state": random.getstate(),
        "torch_rng_state": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda_rng_state_all"] = torch.cuda.get_rng_state_all()
    torch.save(state, state_dir / f"rank_{rank}.pt")


def maybe_load_rank_rng_state(resume_from: str, rank: int) -> None:
    if not resume_from:
        return
    state_path = Path(resume_from) / "rank_states" / f"rank_{rank}.pt"
    if not state_path.exists():
        log_rank0(rank, f"[resume] rank RNG state not found: {state_path}")
        return
    state = torch.load(state_path, map_location="cpu", weights_only=False)
    if "python_random_state" in state:
        random.setstate(state["python_random_state"])
    if "torch_rng_state" in state:
        torch.set_rng_state(state["torch_rng_state"])
    if torch.cuda.is_available() and "cuda_rng_state_all" in state:
        torch.cuda.set_rng_state_all(state["cuda_rng_state_all"])
    log_rank0(rank, f"[resume] loaded rank RNG states from {Path(resume_from) / 'rank_states'}")


def cleanup_old_step_optimizer_states(output_dir: Path, keep_step: int, rank: int, keep_count: int = 1) -> None:
    if rank != 0:
        return
    keep_count = max(1, int(keep_count))
    checkpoint_root = output_dir / "checkpoints"
    step_dirs: List[Tuple[int, Path]] = []
    for path in checkpoint_root.glob("step_*"):
        if not path.is_dir():
            continue
        try:
            step_num = int(path.name.split("_", 1)[1])
        except Exception:
            continue
        step_dirs.append((step_num, path))
    protected = {step for step, _ in sorted(step_dirs, reverse=True)[:keep_count]}
    protected.add(int(keep_step))
    for step_num, path in step_dirs:
        if step_num in protected:
            continue
        opt_dir = path / "optimizers"
        opt_file = path / "optimizer.pt"
        if opt_dir.exists():
            shutil.rmtree(opt_dir)
            print(f"[checkpoint] removed old optimizer state: {opt_dir}", flush=True)
        if opt_file.exists():
            opt_file.unlink()
            print(f"[checkpoint] removed old optimizer state: {opt_file}", flush=True)


def update_latest_step_pointer(output_dir: Path, ckpt_dir: Path, epoch: int, step: int, rank: int) -> None:
    if rank != 0:
        return
    pointer = output_dir / "checkpoints" / "latest_step.json"
    tmp = pointer.with_suffix(".json.tmp")
    payload = {
        "checkpoint_path": str(ckpt_dir),
        "epoch": int(epoch),
        "step": int(step),
        "global_step": int(step),
        "skip_global_steps": int(step),
    }
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp, pointer)
    print(f"[checkpoint] latest_step -> {ckpt_dir}", flush=True)


def save_step_recovery_checkpoint(
    model,
    tokenizer,
    optimizer,
    output_dir: Path,
    epoch: int,
    step: int,
    rank: int,
    cfg: Dict[str, Any],
) -> None:
    if not bool(get_nested(cfg, "checkpoint.save_step_recovery", False)):
        return
    ckpt_dir = output_dir / "checkpoints" / f"step_{int(step):06d}"
    role_sharded = bool(hasattr(model, "_umarl_assigned_role_id"))
    if rank == 0:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
    distributed_barrier()

    save_rank_rng_state(ckpt_dir, rank)
    if role_sharded:
        assigned_role = ROLE_BY_AGENT_ID[str(getattr(model, "_umarl_assigned_role_id"))]
        role_ranks = [int(item) for item in getattr(model, "_umarl_assigned_role_ranks", [rank])]
        is_role_writer = int(rank) == int(role_ranks[0])
        if is_role_writer:
            base = unwrap_model(model)
            base.set_adapter(assigned_role.adapter_name)
            target = ckpt_dir / f"{assigned_role.role_name}_lora"
            target.mkdir(parents=True, exist_ok=True)
            base.save_pretrained(str(target), selected_adapters=[assigned_role.adapter_name], safe_serialization=True)
            tokenizer.save_pretrained(str(ckpt_dir / "tokenizers" / assigned_role.agent_id))
            opt_dir = ckpt_dir / "optimizers"
            opt_dir.mkdir(parents=True, exist_ok=True)
            torch.save(optimizer.state_dict(), opt_dir / f"{assigned_role.agent_id}.pt")
        distributed_barrier()
        if rank == 0:
            tokenizer.save_pretrained(str(ckpt_dir / "tokenizer"))
            with (ckpt_dir / "trainer_state.json").open("w", encoding="utf-8") as f:
                json.dump(
                    {
                        "epoch": int(epoch),
                        "step": int(step),
                        "global_step": int(step),
                        "skip_global_steps": int(step),
                        "roles": [role.role_name for role in ROLE_SPECS],
                        "optimizer_state_saved": True,
                        "role_sharded_policy": True,
                    },
                    f,
                    indent=2,
                )
            print(f"[checkpoint] saved step recovery checkpoint step={step} to {ckpt_dir}", flush=True)
            keep_count = int(get_nested(cfg, "checkpoint.keep_optimizer_checkpoints", 1))
            cleanup_old_step_optimizer_states(output_dir, int(step), rank, keep_count=keep_count)
            update_latest_step_pointer(output_dir, ckpt_dir, epoch, step, rank)
        distributed_barrier()
        return

    if rank != 0:
        distributed_barrier()
        return
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    if isinstance(model, dict):
        role_models: Dict[str, Any] = model
        role_tokenizers: Dict[str, Any] = tokenizer if isinstance(tokenizer, dict) else {}
        first_tokenizer = next(iter(role_tokenizers.values()), None)
        if first_tokenizer is not None:
            first_tokenizer.save_pretrained(str(ckpt_dir / "tokenizer"))
        opt_dir = ckpt_dir / "optimizers"
        opt_dir.mkdir(parents=True, exist_ok=True)
        for role in ROLE_SPECS:
            base = unwrap_model(role_models[role.agent_id])
            base.set_adapter(role.adapter_name)
            target = ckpt_dir / f"{role.role_name}_lora"
            target.mkdir(parents=True, exist_ok=True)
            base.save_pretrained(str(target), selected_adapters=[role.adapter_name], safe_serialization=True)
            if role.agent_id in role_tokenizers:
                role_tokenizers[role.agent_id].save_pretrained(str(ckpt_dir / "tokenizers" / role.agent_id))
            if isinstance(optimizer, dict) and role.agent_id in optimizer:
                torch.save(optimizer[role.agent_id].state_dict(), opt_dir / f"{role.agent_id}.pt")
    else:
        base = unwrap_model(model)
        tokenizer.save_pretrained(str(ckpt_dir / "tokenizer"))
        opt_dir = ckpt_dir / "optimizers"
        opt_dir.mkdir(parents=True, exist_ok=True)
        for role in ROLE_SPECS:
            base.set_adapter(role.adapter_name)
            target = ckpt_dir / f"{role.role_name}_lora"
            target.mkdir(parents=True, exist_ok=True)
            base.save_pretrained(str(target), selected_adapters=[role.adapter_name], safe_serialization=True)
        torch.save(optimizer.state_dict(), ckpt_dir / "optimizer.pt")
    with (ckpt_dir / "trainer_state.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                "epoch": int(epoch),
                "step": int(step),
                "global_step": int(step),
                "skip_global_steps": int(step),
                "roles": [role.role_name for role in ROLE_SPECS],
                "optimizer_state_saved": True,
            },
            f,
            indent=2,
        )
    print(f"[checkpoint] saved step recovery checkpoint step={step} to {ckpt_dir}", flush=True)
    keep_count = int(get_nested(cfg, "checkpoint.keep_optimizer_checkpoints", 1))
    cleanup_old_step_optimizer_states(output_dir, int(step), rank, keep_count=keep_count)
    update_latest_step_pointer(output_dir, ckpt_dir, epoch, step, rank)
    distributed_barrier()


def load_resume_state(resume_from: str) -> Dict[str, Any]:
    if not resume_from:
        return {}
    state_path = Path(resume_from) / "trainer_state.json"
    if not state_path.exists():
        return {}
    with state_path.open("r", encoding="utf-8") as f:
        state = json.load(f)
    return state if isinstance(state, dict) else {}


def maybe_load_optimizer(optimizer, resume_from: str, device: torch.device, rank: int, assigned_role: Optional[RoleSpec] = None) -> None:
    if not resume_from:
        return
    if isinstance(optimizer, dict):
        opt_dir = Path(resume_from) / "optimizers"
        loaded = 0
        for role in ROLE_SPECS:
            opt_path = opt_dir / f"{role.agent_id}.pt"
            if opt_path.exists() and role.agent_id in optimizer:
                optimizer[role.agent_id].load_state_dict(torch.load(opt_path, map_location=device))
                loaded += 1
        log_rank0(rank, f"[resume] loaded role optimizer states: {loaded}/{len(ROLE_SPECS)} from {opt_dir}")
        return
    if assigned_role is not None:
        opt_path = Path(resume_from) / "optimizers" / f"{assigned_role.agent_id}.pt"
        if opt_path.exists():
            optimizer.load_state_dict(torch.load(opt_path, map_location=device))
            log_rank0(rank, f"[resume] loaded optimizer state for role={assigned_role.role_name}: {opt_path}")
        else:
            log_rank0(rank, f"[resume] optimizer state not found for role={assigned_role.role_name}; resuming LoRA weights only: {opt_path}")
        return
    opt_path = Path(resume_from) / "optimizer.pt"
    if opt_path.exists():
        optimizer.load_state_dict(torch.load(opt_path, map_location=device))
        log_rank0(rank, f"[resume] loaded optimizer state: {opt_path}")
    else:
        log_rank0(rank, f"[resume] optimizer state not found; resuming LoRA weights only: {opt_path}")


def run_epoch_step(
    *,
    env: UMARLRolloutEnvironment,
    policy_model,
    judge_model,
    tokenizer,
    judge_tokenizer,
    optimizer,
    batch_samples: List[Dict[str, Any]],
    cfg: Dict[str, Any],
    epoch: int,
    step: int,
    rank: int,
    world_size: int,
    device: torch.device,
    local_rank: int,
    run,
    role_process_group: Any = None,
) -> Dict[str, float]:
    role_sharded = bool(get_nested(cfg, "runtime.role_sharded_policy", False))
    assigned_role_id = str(get_nested(cfg, "runtime.assigned_role_agent_id", "") or "")
    assigned_role = ROLE_BY_AGENT_ID[assigned_role_id] if assigned_role_id else None
    if role_sharded:
        local_sample_indices = role_sample_indices_for_rank(cfg, rank, len(batch_samples))
        local_samples = [batch_samples[idx] for idx in local_sample_indices]
    else:
        local_samples = shard_batch(batch_samples, rank, world_size)
    k = int(get_nested(cfg, "training.k", 4))
    thinking = str(get_nested(cfg, "training.thinking", "yes"))
    max_prompt = int(get_nested(cfg, "training.max_prompt_length", 8192))
    max_resp = int(get_nested(cfg, "training.max_response_length", 8192))
    update_max_resp = int(get_nested(cfg, "training.update_max_response_length", max_resp))
    primary_temp = float(get_nested(cfg, "training.sampling_temperature", 1.0))
    primary_top_p = float(get_nested(cfg, "training.top_p", 1.0))
    judge_temp = float(get_nested(cfg, "training.greedy_temperature", 0.0))
    rollout_backend = str(get_nested(cfg, "training.rollout_backend", "transformers")).strip().lower()
    records: List[Dict[str, Any]] = []
    reuse_rollout_dir = str(get_nested(cfg, "training.reuse_rollout_dir", "") or "").strip()
    reuse_source_epoch = int(get_nested(cfg, "training.reuse_rollout_epoch", 1))
    reuse_source_step = int(get_nested(cfg, "training.reuse_rollout_step", 1))
    reuse_this_step = bool(
        reuse_rollout_dir
        and str(get_nested(cfg, "runtime.run_mode", "")) == "full"
        and epoch == reuse_source_epoch
        and step == reuse_source_step
    )
    log_rank0(
        rank,
        f"[rollout] epoch={epoch} step={step} local_samples={len(local_samples)} "
        f"k={k} max_prompt={max_prompt} max_response={max_resp} "
        f"update_max_response={update_max_resp} backend={rollout_backend}",
    )
    if reuse_this_step:
        expected_count = len(local_samples) * len(ROLE_SPECS) * k
        records = load_reused_rollout_records(
            reuse_dir=Path(reuse_rollout_dir),
            source_epoch=reuse_source_epoch,
            source_step=reuse_source_step,
            target_epoch=epoch,
            target_step=step,
            rank=rank,
            expected_count=expected_count,
            expected_k=k,
        )
        records = refresh_reused_rollout_records(
            env=env,
            records=records,
            local_samples=local_samples,
            epoch=epoch,
            step=step,
            expected_k=k,
        )
        log_rank0(
            rank,
            f"[rollout-reuse] loaded rank shards from {reuse_rollout_dir} "
            f"epoch={reuse_source_epoch} step={reuse_source_step}; "
            f"skipping primary rollout/Judge and recomputing reward/advantage",
        )
    prompts_by_sample = [] if reuse_this_step else [env.build_all_primary_prompts(sample) for sample in local_samples]
    primary_generations_by_sample: Optional[Dict[int, Dict[str, List[GenerationResult]]]] = None
    if reuse_this_step:
        pass
    elif rollout_backend == "vllm":
        output_dir = Path(cfg["output"]["output_dir"])
        adapter_export_dir = export_adapters_for_vllm(policy_model, tokenizer, output_dir, epoch, step, rank)
        if isinstance(policy_model, dict):
            move_role_models_to_device(policy_model, "cpu", label="primary_policy_for_vllm_rollout", rank=rank)
        else:
            move_model_to_device(policy_model, "cpu", label="primary_policy_for_vllm_rollout", rank=rank)
        if judge_model is not None:
            move_model_to_device(judge_model, "cpu", label="frozen_judge_during_primary_vllm_rollout", rank=rank)
        if isinstance(optimizer, dict):
            move_role_optimizer_states_to_device(optimizer, "cpu")
        else:
            move_optimizer_state_to_device(optimizer, "cpu")
        distributed_barrier()
        primary_generations_by_sample = generate_primary_rollouts_vllm(
            tokenizer=tokenizer,
            prompts_by_sample=prompts_by_sample,
            adapter_export_dir=adapter_export_dir,
            cfg=cfg,
            rank=rank,
            local_rank=local_rank,
        )
        distributed_barrier()
        if judge_model is not None:
            move_model_to_device(judge_model, device, label="frozen_judge_for_unsure_scoring", rank=rank)
    elif rollout_backend == "ray_vllm":
        output_dir = Path(cfg["output"]["output_dir"])
        adapter_export_dir = export_adapters_for_vllm(policy_model, tokenizer, output_dir, epoch, step, rank)
        if isinstance(policy_model, dict):
            move_role_models_to_device(policy_model, "cpu", label="primary_policy_for_ray_vllm_rollout", rank=rank)
        else:
            move_model_to_device(policy_model, "cpu", label="primary_policy_for_ray_vllm_rollout", rank=rank)
        if judge_model is not None:
            move_model_to_device(judge_model, "cpu", label="frozen_judge_unused_for_ray_vllm_rollout", rank=rank)
        if isinstance(optimizer, dict):
            move_role_optimizer_states_to_device(optimizer, "cpu")
        else:
            move_optimizer_state_to_device(optimizer, "cpu")
        distributed_barrier()
        if rank == 0:
            run_ray_vllm_rollout_and_write_shards(
                env=env,
                batch_samples=batch_samples,
                cfg=cfg,
                adapter_export_dir=adapter_export_dir,
                output_dir=output_dir,
                epoch=epoch,
                step=step,
                world_size=world_size,
            )
        distributed_barrier()
        expected_count = len(local_samples) * (1 if role_sharded else len(ROLE_SPECS)) * k
        records = load_rollout_shard_records(
            output_dir=output_dir,
            epoch=epoch,
            step=step,
            rank=rank,
            expected_count=expected_count,
            expected_k=k,
        )
    elif rollout_backend != "transformers":
        raise ValueError(
            f"Unsupported rollout_backend={rollout_backend!r}; expected 'ray_vllm', 'vllm', or 'transformers'"
        )

    if not reuse_this_step and not records:
        for local_idx, sample in enumerate(local_samples):
            if rank == 0:
                example_id = str(sample.get("sample_id", "") or sample.get("id", "") or sample.get("sample_index", local_idx))
                print(f"[rollout] rank0 sample {local_idx + 1}/{len(local_samples)} example_id={example_id}", flush=True)
            prompts_by_agent = prompts_by_sample[local_idx]
            generations_by_agent: Dict[str, List[GenerationResult]] = {}
            parsed_by_agent: Dict[str, List[Any]] = {}
            judge_decisions: Dict[Tuple[str, int], List[Dict[str, Any]]] = {}
            for role in ROLE_SPECS:
                if primary_generations_by_sample is not None:
                    gens = primary_generations_by_sample[local_idx][role.agent_id]
                else:
                    if rank == 0:
                        print(f"[rollout] rank0 generating role={role.role_name}", flush=True)
                    role_model = policy_model[role.agent_id] if isinstance(policy_model, dict) else policy_model
                    role_tokenizer = tokenizer[role.agent_id] if isinstance(tokenizer, dict) else tokenizer
                    set_active_adapter(role_model, role.adapter_name)
                    gens = generate_one_prompt(
                        model=role_model,
                        tokenizer=role_tokenizer,
                        user_prompt=prompts_by_agent[role.agent_id],
                        device=device,
                        thinking=thinking,
                        max_prompt_length=max_prompt,
                        max_new_tokens=max_resp,
                        temperature=primary_temp,
                        top_p=primary_top_p,
                        num_return_sequences=k,
                    )
                generations_by_agent[role.agent_id] = gens
                parsed_by_agent[role.agent_id] = [
                    env.parse_primary_generation(sample=sample, role=role, generation=gen)
                    for gen in gens
                ]
                if rank == 0 and primary_generations_by_sample is None:
                    generated = sum(len(gen.token_ids) for gen in gens)
                    print(f"[rollout] rank0 generated role={role.role_name} total_tokens={generated}", flush=True)

            def judge_generate(prompt: str) -> GenerationResult:
                if judge_model is None or judge_tokenizer is None:
                    raise RuntimeError("Transformers Judge is not loaded; use rollout_backend=ray_vllm for Ray+vLLM Judge.")
                gens = generate_one_prompt(
                    model=judge_model,
                    tokenizer=judge_tokenizer,
                    user_prompt=prompt,
                    device=device,
                    thinking=thinking,
                    max_prompt_length=max_prompt,
                    max_new_tokens=min(256, max_resp),
                    temperature=judge_temp,
                    top_p=1.0,
                    num_return_sequences=1,
                )
                return gens[0]

            with torch.no_grad():
                for role in ROLE_SPECS:
                    if not role.uses_unsure:
                        continue
                    for candidate_id in range(k):
                        parsed = parsed_by_agent[role.agent_id][candidate_id]
                        judge_decisions[(role.agent_id, candidate_id)] = env.judge_unsure_items(
                            sample=sample,
                            role=role,
                            unsure_items=parsed.unsure_items,
                            judge_generate=judge_generate,
                        )

            for candidate_id in range(k):
                parsed_bundle = {role.agent_id: parsed_by_agent[role.agent_id][candidate_id] for role in ROLE_SPECS}
                generation_bundle = {role.agent_id: generations_by_agent[role.agent_id][candidate_id] for role in ROLE_SPECS}
                judge_bundle = {
                    role.agent_id: judge_decisions.get((role.agent_id, candidate_id), [])
                    for role in ROLE_SPECS
                }
                rewards = env.score_candidate_bundle(
                    sample=sample,
                    parsed_by_agent=parsed_bundle,
                    judge_decisions_by_agent=judge_bundle,
                )
                records.extend(
                    env.build_rollout_records(
                        epoch=epoch,
                        step=step,
                        sample=sample,
                        candidate_id=candidate_id,
                        parsed_by_agent=parsed_bundle,
                        generations_by_agent=generation_bundle,
                        prompts_by_agent=prompts_by_agent,
                        judge_decisions_by_agent=judge_bundle,
                        reward_by_agent=rewards,
                    )
                )

    advantages = compute_group_advantages(records, normalize_by_std=bool(get_nested(cfg, "training.norm_adv_by_std", True)))
    for record in records:
        record["advantage"] = float(advantages[str(record["record_id"])])
        if not math.isfinite(record["reward"]) or not math.isfinite(record["advantage"]):
            raise FloatingPointError(f"Non-finite reward/advantage: {record['record_id']}")

    output_dir = Path(cfg["output"]["output_dir"])
    write_rollout_logs(records, output_dir, epoch, step, rank, world_size)

    if rollout_backend in {"vllm", "ray_vllm"}:
        if isinstance(policy_model, dict):
            move_role_models_to_device(policy_model, device, label="primary_policy_for_logprob_update", rank=rank)
        else:
            move_model_to_device(policy_model, device, label="primary_policy_for_logprob_update", rank=rank)
        if isinstance(optimizer, dict):
            move_role_optimizer_states_to_device(optimizer, device)
        else:
            move_optimizer_state_to_device(optimizer, device)
        distributed_barrier()

    per_role_update_metrics: List[Dict[str, float]] = []
    for role in ROLE_SPECS:
        if role_sharded and assigned_role is not None and role.agent_id != assigned_role.agent_id:
            continue
        role_records = [record for record in records if record["role_name"] == role.role_name]
        role_model = policy_model[role.agent_id] if isinstance(policy_model, dict) else policy_model
        role_tokenizer = tokenizer[role.agent_id] if isinstance(tokenizer, dict) else tokenizer
        role_optimizer = optimizer[role.agent_id] if isinstance(optimizer, dict) else optimizer
        set_active_adapter(role_model, role.adapter_name)
        if rank == 0:
            print(f"[update] role={role.role_name} records_per_rank={len(role_records)} old_logps", flush=True)
        old_logps = compute_old_logps(
            role_model,
            role_tokenizer,
            role_records,
            cfg,
            device,
            thinking,
            micro_batch_size=int(get_nested(cfg, "training.old_logprob_micro_batch_size", 1)),
        )
        if rank == 0:
            print(f"[update] role={role.role_name} ppo_update", flush=True)
        per_role_update_metrics.append(
            ppo_update_role(
                model=role_model,
                optimizer=role_optimizer,
                tokenizer=role_tokenizer,
                role=role,
                records=role_records,
                old_logps=old_logps,
                cfg=cfg,
                device=device,
                thinking=thinking,
                world_size=len(get_nested(cfg, f"runtime.role_rank_plan.{role.agent_id}", []) or [rank]) if role_sharded else world_size,
                rank=rank,
                process_group=role_process_group if role_sharded else None,
            )
        )
        if rank == 0:
            print(f"[update] role={role.role_name} done", flush=True)
    update_metrics = {
        "loss": sum(item.get("loss", 0.0) for item in per_role_update_metrics) / max(1, len(per_role_update_metrics)),
        "grad_norm": max(item.get("grad_norm", 0.0) for item in per_role_update_metrics) if per_role_update_metrics else 0.0,
    }
    reduced_update = all_reduce_float_dict(update_metrics, device)
    if world_size > 1:
        reduced_update = {key: value / world_size for key, value in reduced_update.items()}

    summary = summarize_records(records, expected_k=k)
    reduced_summary = all_reduce_float_dict(summary, device)
    first_optimizer = next(iter(optimizer.values())) if isinstance(optimizer, dict) else optimizer
    metrics = build_wandb_metrics(reduced_summary, reduced_update, first_optimizer.param_groups[0]["lr"])
    write_metrics_log(metrics, output_dir, epoch, step, rank)
    if rank == 0:
        print(
            f"[step] epoch={epoch} step={step} records={int(reduced_summary.get('count', 0))} "
            f"reward={metrics['train/mean_reward']:.4f} loss={metrics['train/loss']:.6f} "
            f"bad_groups={int(reduced_summary.get('bad_group_count', 0))}",
            flush=True,
        )
        if run is not None:
            run.log(metrics, step=step)
            run.summary.update(metrics)
            print(f"[wandb] logged step={step} metric_keys={len(metrics)}", flush=True)
    return metrics


def print_wandb_sync(run, output_dir: Path, rank: int, label: str) -> None:
    if rank != 0:
        return
    if run is not None:
        offline_dir = Path(run.dir).parent
    else:
        offline_dir = output_dir / "wandb"
    print("=" * 80, flush=True)
    print(f"[wandb:{label}] offline run dir: {offline_dir}", flush=True)
    print('export WANDB_API_KEY="<FILL_ME_WANDB_KEY>"', flush=True)
    print(f"wandb sync {offline_dir}", flush=True)
    print("=" * 80, flush=True)


def build_fractional_checkpoint_plan(cfg: Dict[str, Any], total_steps: int) -> Dict[int, int]:
    count = int(get_nested(cfg, "checkpoint.fractional_epoch_checkpoints", 0) or 0)
    if count <= 0 or total_steps <= 0:
        return {}
    plan: Dict[int, int] = {}
    previous_step = 0
    for index in range(1, count + 1):
        step = int(math.ceil(float(total_steps) * float(index) / float(count)))
        step = max(1, min(int(total_steps), step))
        if step <= previous_step:
            step = min(int(total_steps), previous_step + 1)
        previous_step = step
        plan[step] = index
    return plan


def run_training(args: argparse.Namespace) -> None:
    cfg = load_config(args.config)
    cfg.setdefault("runtime", {})["run_mode"] = args.run_mode
    if args.reuse_rollout_dir:
        cfg.setdefault("training", {})["reuse_rollout_dir"] = args.reuse_rollout_dir
        cfg["training"]["reuse_rollout_epoch"] = int(args.reuse_rollout_epoch)
        cfg["training"]["reuse_rollout_step"] = int(args.reuse_rollout_step)
    rank, world_size, local_rank, device = setup_distributed(
        args.local_rank,
        backend=str(get_nested(cfg, "training.torch_distributed_backend", "gloo")),
    )
    try:
        set_seed(int(get_nested(cfg, "training.seed", 42)), rank)
        output_dir = Path(cfg["output"]["output_dir"])
        if args.run_mode == "smoke":
            output_dir = output_dir / "smoke"
            cfg["output"]["output_dir"] = str(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "logs").mkdir(parents=True, exist_ok=True)
        log_rank0(rank, f"[distributed] rank={rank} world_size={world_size} local_rank={local_rank} device={device}")

        data = load_json_dataset(cfg["data"]["train_path"])
        if args.run_mode == "smoke":
            sample_count = int(get_nested(cfg, "smoke.sample_count", 16))
            if world_size > 1 and sample_count < world_size:
                log_rank0(rank, f"[smoke] sample_count={sample_count} raised to world_size={world_size} to avoid empty-rank updates")
                sample_count = world_size
            data = data[:sample_count]
            epochs = 1
            max_steps = int(get_nested(cfg, "smoke.update_steps", 1))
            global_batch = min(int(get_nested(cfg, "smoke.global_batch_size", 16)), len(data))
            if "k" in cfg.get("smoke", {}):
                cfg["training"]["k"] = int(cfg["smoke"]["k"])
            if "max_prompt_length" in cfg.get("smoke", {}):
                cfg["training"]["max_prompt_length"] = int(cfg["smoke"]["max_prompt_length"])
            if "max_response_length" in cfg.get("smoke", {}):
                cfg["training"]["max_response_length"] = int(cfg["smoke"]["max_response_length"])
            if "gradient_checkpointing" in cfg.get("smoke", {}):
                cfg["training"]["gradient_checkpointing"] = bool(cfg["smoke"]["gradient_checkpointing"])
        else:
            epochs = int(get_nested(cfg, "training.epochs", 6))
            max_steps = None
            global_batch = int(get_nested(cfg, "training.global_batch_size", 128))
            if global_batch != 128:
                log_rank0(rank, f"[warning] actual global_batch_size={global_batch}, requested default is 128")
        steps_per_epoch = int(math.ceil(float(len(data)) / float(global_batch))) if global_batch > 0 else 0
        total_planned_steps = int(steps_per_epoch * int(epochs))
        fractional_checkpoint_plan = {} if args.run_mode == "smoke" else build_fractional_checkpoint_plan(cfg, total_planned_steps)
        save_epoch_end_checkpoints = bool(get_nested(cfg, "checkpoint.save_epoch_end_checkpoints", True))
        if fractional_checkpoint_plan:
            log_rank0(
                rank,
                f"[checkpoint] fractional checkpoint plan={fractional_checkpoint_plan} "
                f"total_steps={total_planned_steps} save_epoch_end_checkpoints={save_epoch_end_checkpoints}",
            )

        rollout_backend = str(get_nested(cfg, "training.rollout_backend", "transformers")).strip().lower()
        judge_backend = str(get_nested(cfg, "training.judge_backend", "transformers")).strip().lower()
        use_role_bases = bool((cfg.get("models") or {}).get("primary_model_paths"))
        role_sharded_policy = bool(use_role_bases and rollout_backend == "ray_vllm")
        role_process_groups: Dict[str, Any] = {}
        assigned_role: Optional[RoleSpec] = None
        if role_sharded_policy:
            role_rank_plan = build_role_rank_plan(cfg, world_size)
            rank_to_role = {int(r): role_id for role_id, ranks in role_rank_plan.items() for r in ranks}
            assigned_role = ROLE_BY_AGENT_ID[rank_to_role[int(rank)]]
            cfg.setdefault("runtime", {})["role_sharded_policy"] = True
            cfg["runtime"]["role_rank_plan"] = {role_id: [int(r) for r in ranks] for role_id, ranks in role_rank_plan.items()}
            cfg["runtime"]["rank_to_role"] = {str(r): role_id for r, role_id in rank_to_role.items()}
            cfg["runtime"]["assigned_role_agent_id"] = assigned_role.agent_id
            role_process_groups = create_role_process_groups(role_rank_plan)
            log_rank0(rank, f"[distributed] role_rank_plan={cfg['runtime']['role_rank_plan']}")
        tokenizer = None
        judge_tokenizer = None if judge_backend == "ray_vllm" else ensure_tokenizer(cfg["models"]["judge_model_path"])

        if role_sharded_policy and assigned_role is not None:
            stagger = float(get_nested(cfg, "training.model_load_stagger_seconds", 0.0) or 0.0)
            if stagger > 0:
                delay = stagger * float(local_rank)
                log_rank0(rank, f"[model] staggered loading enabled: {stagger}s per local rank")
                time.sleep(delay)
            log_rank0(rank, "[model] loading rank-assigned SFT primary base")
            policy, tokenizer = build_assigned_role_policy(
                cfg=cfg,
                role=assigned_role,
                resume_from=args.resume_from,
                rank=rank,
                device=device,
            )
            setattr(policy, "_umarl_assigned_role_id", assigned_role.agent_id)
            setattr(policy, "_umarl_assigned_role_ranks", cfg["runtime"]["role_rank_plan"][assigned_role.agent_id])
        elif use_role_bases:
            log_rank0(rank, "[model] loading role-specific SFT primary bases")
            policy, tokenizer = build_role_policy_bundle(
                cfg=cfg,
                resume_from=args.resume_from,
                rank=rank,
                device=device,
            )
        else:
            tokenizer = ensure_tokenizer(cfg["models"]["primary_base_model_path"])
            log_rank0(rank, "[model] loading primary base")
            base = load_causal_lm(cfg["models"]["primary_base_model_path"], device, cfg, train=True)
            log_rank0(rank, "[model] attaching role LoRA adapters")
            policy = build_primary_policy(base, cfg, args.resume_from, rank)
        log_rank0(rank, "[model] using manual LoRA gradient all-reduce for data parallel training")

        if judge_backend == "ray_vllm":
            if rollout_backend != "ray_vllm":
                raise ValueError("training.judge_backend=ray_vllm requires training.rollout_backend=ray_vllm")
            judge_model = None
            log_rank0(rank, "[judge] using Ray+vLLM frozen Judge; no transformers Judge model loaded")
        else:
            log_rank0(rank, "[judge] loading frozen Judge model")
            judge_model = load_causal_lm(cfg["models"]["judge_model_path"], device, cfg, train=False)
            judge_model.eval()
            for param in judge_model.parameters():
                param.requires_grad_(False)
            if any(param.requires_grad for param in judge_model.parameters()):
                raise RuntimeError("Judge model unexpectedly has trainable parameters.")
            log_rank0(rank, "[judge] eval mode, no_grad, trainable_params=0")

        if role_sharded_policy:
            optimizer = torch.optim.AdamW(
                [param for param in unwrap_model(policy).parameters() if param.requires_grad],
                lr=float(get_nested(cfg, "training.actor_lr", 1e-6)),
                weight_decay=float(get_nested(cfg, "training.weight_decay", 0.01)),
            )
        elif isinstance(policy, dict):
            optimizer = {
                role.agent_id: torch.optim.AdamW(
                    [param for param in unwrap_model(policy[role.agent_id]).parameters() if param.requires_grad],
                    lr=float(get_nested(cfg, "training.actor_lr", 1e-6)),
                    weight_decay=float(get_nested(cfg, "training.weight_decay", 0.01)),
                )
                for role in ROLE_SPECS
            }
        else:
            optimizer = torch.optim.AdamW(
                [param for param in unwrap_model(policy).parameters() if param.requires_grad],
                lr=float(get_nested(cfg, "training.actor_lr", 1e-6)),
                weight_decay=float(get_nested(cfg, "training.weight_decay", 0.01)),
            )
        maybe_load_optimizer(optimizer, args.resume_from, device, rank, assigned_role=assigned_role)
        maybe_load_rank_rng_state(args.resume_from, rank)

        env = UMARLRolloutEnvironment(
            prompt_config_path=cfg["data"]["prompt_config_path"],
            direct_judger_prompt_path=cfg["data"]["direct_judger_prompt_path"],
            thinking=str(get_nested(cfg, "training.thinking", "yes")),
            reward_eps=float(get_nested(cfg, "reward.eps", 1e-8)),
            duplicate_penalty_weight=float(get_nested(cfg, "reward.duplicate_penalty_weight", 0.0)),
            missing_think_reward=float(get_nested(cfg, "reward.missing_think_reward", -0.8)),
            format_invalid_reward=float(get_nested(cfg, "reward.format_invalid_reward", -0.6)),
            valid_reward_floor=float(get_nested(cfg, "reward.valid_reward_floor", 0.1)),
            reward_weights=get_nested(cfg, "reward.weights", None),
            parser_profile=str(get_nested(cfg, "training.parser_profile", "default")),
        )

        run = None
        if rank == 0 and wandb is not None:
            base_run_name = str(get_nested(cfg, "wandb.run_name", "u_marl_atgrpo"))
            if bool(get_nested(cfg, "wandb.append_run_mode_suffix", True)):
                wandb_run_name = f"{base_run_name}_{args.run_mode}"
            else:
                wandb_run_name = base_run_name
            run = wandb.init(
                project=str(get_nested(cfg, "wandb.project", "u-marl-atgrpo")),
                name=wandb_run_name,
                dir=str(output_dir / "wandb"),
                mode="offline",
                config=cfg,
            )
        print_wandb_sync(run, output_dir, rank, "start")

        resume_state = load_resume_state(args.resume_from)
        skip_global_steps = int(args.skip_global_steps)
        if args.resume_from and skip_global_steps <= 0:
            skip_global_steps = int(resume_state.get("skip_global_steps", resume_state.get("global_step", resume_state.get("step", 0))) or 0)
            if skip_global_steps > 0:
                log_rank0(rank, f"[resume] inferred skip_global_steps={skip_global_steps} from {Path(args.resume_from) / 'trainer_state.json'}")

        global_step = 0
        for epoch in range(1, epochs + 1):
            rng = random.Random(int(get_nested(cfg, "training.seed", 42)) + epoch)
            order = list(range(len(data)))
            rng.shuffle(order)
            shuffled = [data[idx] for idx in order]
            for start in range(0, len(shuffled), global_batch):
                if max_steps is not None and global_step >= max_steps:
                    break
                global_step += 1
                batch = shuffled[start : start + global_batch]
                if not batch:
                    continue
                if global_step <= skip_global_steps:
                    if rank == 0:
                        print(f"[resume] skipping already completed global_step={global_step}", flush=True)
                    continue
                run_epoch_step(
                    env=env,
                    policy_model=policy,
                    judge_model=judge_model,
                    tokenizer=tokenizer,
                    judge_tokenizer=judge_tokenizer,
                    optimizer=optimizer,
                    batch_samples=batch,
                    cfg=cfg,
                    epoch=epoch,
                    step=global_step,
                    rank=rank,
                    world_size=world_size,
                    device=device,
                    local_rank=local_rank,
                    run=run,
                    role_process_group=role_process_groups.get(assigned_role.agent_id) if assigned_role is not None else None,
                )
                save_step_recovery_checkpoint(
                    policy,
                    tokenizer,
                    optimizer,
                    output_dir,
                    epoch,
                    global_step,
                    rank,
                    cfg,
                )
                fractional_epoch = fractional_checkpoint_plan.get(int(global_step))
                if fractional_epoch is not None:
                    log_rank0(rank, f"[checkpoint] saving fractional checkpoint epoch_{fractional_epoch} at global_step={global_step}")
                    save_adapters(policy, tokenizer, output_dir, fractional_epoch, rank, optimizer=optimizer, cfg=cfg)
            if args.run_mode == "smoke":
                save_adapters(policy, tokenizer, output_dir, "smoke_debug", rank, optimizer=optimizer, cfg=cfg)
                break
            if save_epoch_end_checkpoints:
                save_adapters(policy, tokenizer, output_dir, epoch, rank, optimizer=optimizer, cfg=cfg)
            elif fractional_checkpoint_plan:
                log_rank0(rank, f"[checkpoint] skipped epoch-end checkpoint epoch={epoch}; fractional checkpoints are enabled")
            if max_steps is not None and global_step >= max_steps:
                break

        if run is not None:
            run.finish()
        print_wandb_sync(run, output_dir, rank, "end")
        if args.run_mode == "smoke":
            log_rank0(rank, "SMOKE TEST SUCCESS")
    finally:
        cleanup_distributed()


def main() -> None:
    args = parse_args()
    run_training(args)


if __name__ == "__main__":
    main()
