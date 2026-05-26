#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent
SYSTEM_ROOT = SCRIPT_DIR.parent
PROMPTS_DIR = SYSTEM_ROOT / "prompts"
DEFAULT_PROMPT_CONFIG_PATH = str(PROMPTS_DIR / "agent_prompts.jsonl")
DEFAULT_DIRECT_JUDGER_PROMPT_PATH = str(PROMPTS_DIR / "direct_judge.txt")


def str2bool(value: str) -> bool:
    return str(value).strip().lower() not in {"", "0", "false", "no", "off"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the V2 U-MARL pipeline from scratch: primary agents first, then direct judger."
    )
    parser.add_argument("--input_path", type=str, required=True)
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--prompt_config_path", type=str, default=DEFAULT_PROMPT_CONFIG_PATH)
    parser.add_argument("--direct_judger_prompt_path", type=str, default=DEFAULT_DIRECT_JUDGER_PROMPT_PATH)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--primary_batch_size", type=int, default=32)
    parser.add_argument("--judger_batch_size", type=int, default=64)
    parser.add_argument("--max_length", type=int, default=32768)
    parser.add_argument(
        "--max_model_len",
        type=int,
        default=0,
        help="vLLM context length for prompt + generation. 0 keeps each stage's legacy max_length + 1024 behavior.",
    )
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.9)
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--top_p", type=float, default=0.8)
    parser.add_argument("--thinking", type=str, choices=["yes", "no"], default="yes")
    parser.add_argument(
        "--max_attempts",
        type=int,
        default=0,
        help="Override primary/direct retry budget. 0 keeps the pipeline default.",
    )
    parser.add_argument(
        "--primary_agent_ids",
        type=str,
        default="",
        help="Comma-separated primary agent ids to run and require. Empty means all agents.",
    )
    parser.add_argument(
        "--parser_profile",
        type=str,
        default="default",
        help="Primary parser profile. Use instruct_no_reason for instruct prompts that omit <reason>.",
    )
    parser.add_argument("--resume", type=str, default="true")
    parser.add_argument("--max_samples", type=int, default=0)
    parser.add_argument("--max_items", type=int, default=0)
    parser.add_argument("--ray_address", type=str, default="")
    parser.add_argument("--output_suffix", type=str, default="")
    parser.add_argument(
        "--ignore_attempt_count",
        action="store_true",
        help="After completed passes, unlock invalid primary/direct-judger outputs for up to 3 more retries.",
    )
    parser.add_argument("--dry_run", action="store_true")
    return parser.parse_args()


def build_paths(input_path: Path, output_dir: Path, output_suffix: str) -> dict[str, Path]:
    test_stem = input_path.stem
    base_name = f"output_{test_stem}"
    return {
        "primary_output_path": output_dir / f"{base_name}.primary_only{output_suffix}.jsonl",
        "final_output_path": output_dir / f"{base_name}{output_suffix}.jsonl",
        "primary_log_path": output_dir / f"{base_name}.primary_only{output_suffix}.log",
        "final_log_path": output_dir / f"{base_name}.direct_judger{output_suffix}.log",
    }


def path_status(path: Path) -> str:
    return "OK" if path.exists() else "MISSING"


def run_logged(cmd: list[str], log_path: Path, dry_run: bool) -> None:
    print("command:", " ".join(cmd))
    print(f"log_path={log_path}")
    if dry_run:
        return
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log_file:
        subprocess.run(cmd, check=True, stdout=log_file, stderr=subprocess.STDOUT)


def main() -> None:
    args = parse_args()
    input_path = Path(args.input_path).resolve()
    model_path = Path(args.model_path).resolve()
    output_dir = Path(args.output_dir).resolve()
    prompt_config_path = Path(args.prompt_config_path).resolve()
    direct_judger_prompt_path = Path(args.direct_judger_prompt_path).resolve()
    primary_script = (SCRIPT_DIR / "run_qe_primary_only_vllm_ray.py").resolve()
    judger_script = (SCRIPT_DIR / "run_qe_direct_judger.py").resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    derived = build_paths(input_path, output_dir, args.output_suffix)

    print("============================================================")
    print("[run_u_marl_pipeline]")
    print(f"input_path={input_path} [{path_status(input_path)}]")
    print(f"model_path={model_path} [{path_status(model_path)}]")
    print(f"prompt_config_path={prompt_config_path} [{path_status(prompt_config_path)}]")
    print(f"direct_judger_prompt_path={direct_judger_prompt_path} [{path_status(direct_judger_prompt_path)}]")
    print(f"primary_script={primary_script} [{path_status(primary_script)}]")
    print(f"judger_script={judger_script} [{path_status(judger_script)}]")
    print(f"output_dir={output_dir}")
    print(f"ignore_attempt_count={bool(args.ignore_attempt_count)}")
    print(f"max_attempts={args.max_attempts if args.max_attempts > 0 else 'default'}")
    print(f"parser_profile={args.parser_profile}")
    for key, value in derived.items():
        print(f"{key}={value}")
    print("============================================================")

    required_paths = [input_path, model_path, prompt_config_path, direct_judger_prompt_path, primary_script, judger_script]
    missing_paths = [path for path in required_paths if not path.exists()]
    if missing_paths:
        raise FileNotFoundError("Missing required paths:\n" + "\n".join(str(path) for path in missing_paths))

    ray_args: list[str] = []
    if args.ray_address:
        ray_args.extend(["--ray_address", args.ray_address])

    retry_args: list[str] = []
    if args.ignore_attempt_count:
        retry_args.append("--ignore_attempt_count")

    primary_cmd = [
        sys.executable,
        str(primary_script),
        "--input_path",
        str(input_path),
        "--model_path",
        str(model_path),
        "--prompt_config_path",
        str(prompt_config_path),
        "--output_path",
        str(derived["primary_output_path"]),
        "--num_workers",
        str(args.num_workers),
        "--batch_size",
        str(args.primary_batch_size),
        "--max_length",
        str(args.max_length),
        "--max_model_len",
        str(args.max_model_len),
        "--gpu_memory_utilization",
        str(args.gpu_memory_utilization),
        "--thinking",
        args.thinking,
        "--max_attempts",
        str(args.max_attempts),
        "--primary_agent_ids",
        args.primary_agent_ids,
        "--parser_profile",
        args.parser_profile,
        "--temperature",
        str(args.temperature),
        "--top_p",
        str(args.top_p),
        "--resume",
        args.resume,
        "--max_samples",
        str(args.max_samples),
        *retry_args,
        *ray_args,
    ]
    judger_cmd = [
        sys.executable,
        str(judger_script),
        "--source_output_path",
        str(derived["primary_output_path"]),
        "--model_path",
        str(model_path),
        "--prompt_path",
        str(direct_judger_prompt_path),
        "--output_path",
        str(derived["final_output_path"]),
        "--num_workers",
        str(args.num_workers),
        "--batch_size",
        str(args.judger_batch_size),
        "--max_length",
        str(args.max_length),
        "--max_model_len",
        str(args.max_model_len),
        "--gpu_memory_utilization",
        str(args.gpu_memory_utilization),
        "--thinking",
        args.thinking,
        "--max_attempts",
        str(args.max_attempts),
        "--primary_agent_ids",
        args.primary_agent_ids,
        "--temperature",
        str(args.temperature),
        "--top_p",
        str(args.top_p),
        "--resume",
        args.resume,
        "--max_samples",
        str(args.max_samples),
        "--max_items",
        str(args.max_items),
        *retry_args,
        *ray_args,
    ]

    run_logged(primary_cmd, derived["primary_log_path"], args.dry_run)
    run_logged(judger_cmd, derived["final_log_path"], args.dry_run)


if __name__ == "__main__":
    main()
