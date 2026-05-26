#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any, Dict

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

try:
    import yaml
except Exception:  # pragma: no cover - optional dependency in some envs
    yaml = None


SYSTEM_ROOT = Path("${REPO_ROOT}")

ROLE_CONFIGS: Dict[str, Dict[str, str]] = {
    "omission": {
        "base": str(SYSTEM_ROOT / "post_training/sft_for_instruct/models/instruct_oms_format/checkpoint-52"),
        "lora_dir": "omission_lora",
        "adapter": "omission",
        "output": "omission",
    },
    "grammatical": {
        "base": str(SYSTEM_ROOT / "post_training/sft_for_instruct/models/instruct_grammar_format/checkpoint-19"),
        "lora_dir": "grammar_lora",
        "adapter": "grammar",
        "output": "grammatical",
    },
    "factual": {
        "base": str(SYSTEM_ROOT / "post_training/sft_for_instruct/models/instruct_fact_format/checkpoint-19"),
        "lora_dir": "factual_lora",
        "adapter": "factual",
        "output": "factual",
    },
    "term": {
        "base": str(SYSTEM_ROOT / "post_training/sft_for_instruct/models/instruct_term_format/checkpoint-32"),
        "lora_dir": "terminology_lora",
        "adapter": "terminology",
        "output": "term",
    },
    "loanword": {
        "base": str(SYSTEM_ROOT / "post_training/sft_for_instruct/models/instruct_loanword_format/checkpoint-19"),
        "lora_dir": "loanword_lora",
        "adapter": "loanword",
        "output": "loanword",
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Merge one U-MARL phase2 epoch's role LoRA adapters into full HF models.")
    parser.add_argument("--epoch_checkpoint", required=True, help="Path to checkpoints/epoch_N.")
    parser.add_argument("--output_dir", required=True, help="Directory where merged role models will be written.")
    parser.add_argument("--roles", default=",".join(ROLE_CONFIGS), help="Comma-separated role ids to merge.")
    parser.add_argument("--max_shard_size", default="4GB")
    parser.add_argument(
        "--config_yaml",
        default="",
        help="Optional phase2 train config. If present, models.primary_model_paths overrides hard-coded base paths.",
    )
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def require_path(path: Path, description: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Missing {description}: {path}")


def load_base_overrides(config_yaml: str) -> Dict[str, str]:
    if not config_yaml:
        return {}
    config_path = Path(config_yaml).resolve()
    require_path(config_path, "phase2 config yaml")
    if yaml is not None:
        with config_path.open("r", encoding="utf-8") as f:
            payload: Dict[str, Any] = yaml.safe_load(f) or {}
        paths = ((payload.get("models") or {}).get("primary_model_paths") or {})
    else:
        paths = {}
        in_primary_paths = False
        for raw_line in config_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.rstrip()
            if line.startswith("  primary_model_paths:"):
                in_primary_paths = True
                continue
            if in_primary_paths and line.startswith("  ") and not line.startswith("    "):
                break
            if in_primary_paths and line.startswith("    ") and ":" in line:
                key, value = line.strip().split(":", 1)
                paths[key.strip()] = value.strip().strip("'\"")
    return {str(key): str(value) for key, value in paths.items() if value}


def merge_one(
    role_id: str,
    epoch_checkpoint: Path,
    output_dir: Path,
    max_shard_size: str,
    force: bool,
    base_overrides: Dict[str, str],
) -> Dict[str, str]:
    cfg = ROLE_CONFIGS[role_id]
    override_base = base_overrides.get(role_id)
    if override_base and not Path(override_base).exists():
        print(f"[merge][warn] role={role_id} config base missing, fallback to default: {override_base}")
        override_base = ""
    base_path = Path(override_base or cfg["base"])
    adapter_root = epoch_checkpoint / cfg["lora_dir"]
    adapter_path = adapter_root / cfg["adapter"]
    if not (adapter_path / "adapter_config.json").exists():
        adapter_path = adapter_root
    target_dir = output_dir / cfg["output"]

    require_path(base_path, f"{role_id} base model")
    require_path(adapter_path / "adapter_config.json", f"{role_id} adapter_config.json")
    require_path(adapter_path / "adapter_model.safetensors", f"{role_id} adapter_model.safetensors")

    if target_dir.exists():
        if force:
            shutil.rmtree(target_dir)
        else:
            require_path(target_dir / "config.json", f"{role_id} existing merged config")
            if not list(target_dir.glob("*.safetensors")):
                raise FileNotFoundError(f"Missing {role_id} existing merged safetensors in {target_dir}; rerun with --force")
            return {
                "role": role_id,
                "base": str(base_path),
                "adapter": str(adapter_path),
                "output": str(target_dir),
                "reused": "true",
            }

    target_dir.mkdir(parents=True, exist_ok=True)
    print(f"[merge] role={role_id} base={base_path}")
    print(f"[merge] role={role_id} adapter={adapter_path}")
    print(f"[merge] role={role_id} output={target_dir}")

    tokenizer = AutoTokenizer.from_pretrained(str(base_path), trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        str(base_path),
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        low_cpu_mem_usage=True,
        device_map={"": "cpu"},
    )
    model = PeftModel.from_pretrained(model, str(adapter_path), adapter_name=cfg["adapter"], is_trainable=False)
    model = model.merge_and_unload()
    model.config.use_cache = True
    model.save_pretrained(str(target_dir), safe_serialization=True, max_shard_size=max_shard_size)
    tokenizer.save_pretrained(str(target_dir))

    del model
    del tokenizer
    return {
        "role": role_id,
        "base": str(base_path),
        "adapter": str(adapter_path),
        "output": str(target_dir),
        "reused": "false",
    }


def main() -> None:
    args = parse_args()
    epoch_checkpoint = Path(args.epoch_checkpoint).resolve()
    output_dir = Path(args.output_dir).resolve()
    require_path(epoch_checkpoint / "trainer_state.json", "epoch trainer_state.json")
    output_dir.mkdir(parents=True, exist_ok=True)

    roles = [item.strip() for item in args.roles.split(",") if item.strip()]
    unknown = [role for role in roles if role not in ROLE_CONFIGS]
    if unknown:
        raise ValueError(f"Unknown roles: {unknown}; valid={sorted(ROLE_CONFIGS)}")

    base_overrides = load_base_overrides(args.config_yaml)
    manifest = []
    for role_id in roles:
        manifest.append(merge_one(role_id, epoch_checkpoint, output_dir, args.max_shard_size, args.force, base_overrides))
    manifest_path = output_dir / "merge_manifest.json"
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump({"epoch_checkpoint": str(epoch_checkpoint), "models": manifest}, f, ensure_ascii=False, indent=2)
    print(f"[merge] manifest={manifest_path}")


if __name__ == "__main__":
    main()
