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
DEFAULT_DIRECT_JUDGER_PROMPT_PATH = str(PROMPTS_DIR / "direct_judge.txt")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the V2 U-MARL reuse pipeline: consume V1 primary results and finish with direct judger."
    )
    parser.add_argument("--source_output_path", type=str, required=True)
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--prompt_path", type=str, default=DEFAULT_DIRECT_JUDGER_PROMPT_PATH)
    parser.add_argument("--test_stem", type=str, default="")
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--max_length", type=int, default=32768)
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.9)
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--top_p", type=float, default=0.8)
    parser.add_argument("--thinking", type=str, choices=["yes", "no"], default="yes")
    parser.add_argument("--resume", type=str, default="true")
    parser.add_argument("--max_samples", type=int, default=0)
    parser.add_argument("--max_items", type=int, default=0)
    parser.add_argument("--ray_address", type=str, default="")
    parser.add_argument("--output_suffix", type=str, default="")
    parser.add_argument("--dry_run", action="store_true")
    return parser.parse_args()


def infer_test_stem(source_output_path: Path) -> str:
    name = source_output_path.name
    if name.startswith("output_"):
        name = name[len("output_") :]
    for suffix in (
        ".primary_only.smoke.jsonl",
        ".primary_only.jsonl",
        ".smoke.jsonl",
        ".jsonl",
        ".json",
    ):
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return source_output_path.stem


def path_status(path: Path) -> str:
    return "OK" if path.exists() else "MISSING"


def main() -> None:
    args = parse_args()
    source_output_path = Path(args.source_output_path).resolve()
    model_path = Path(args.model_path).resolve()
    output_dir = Path(args.output_dir).resolve()
    prompt_path = Path(args.prompt_path).resolve()
    judger_script = (SCRIPT_DIR / "run_qe_direct_judger.py").resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    test_stem = args.test_stem.strip() or infer_test_stem(source_output_path)
    output_path = output_dir / f"output_{test_stem}{args.output_suffix}.jsonl"
    log_path = output_dir / f"output_{test_stem}.reuse_primary_direct_judger{args.output_suffix}.log"

    print("============================================================")
    print("[run_u_marl_pipeline_reuse]")
    print(f"source_output_path={source_output_path} [{path_status(source_output_path)}]")
    print(f"model_path={model_path} [{path_status(model_path)}]")
    print(f"prompt_path={prompt_path} [{path_status(prompt_path)}]")
    print(f"judger_script={judger_script} [{path_status(judger_script)}]")
    print(f"output_dir={output_dir}")
    print(f"output_path={output_path}")
    print(f"log_path={log_path}")
    print("============================================================")

    required_paths = [source_output_path, model_path, prompt_path, judger_script]
    missing_paths = [path for path in required_paths if not path.exists()]
    if args.dry_run:
        if missing_paths:
            print("[dry-run] missing runtime inputs:")
            for path in missing_paths:
                print(path)
        return
    if missing_paths:
        raise FileNotFoundError("Missing required paths:\n" + "\n".join(str(path) for path in missing_paths))

    ray_args: list[str] = []
    if args.ray_address:
        ray_args.extend(["--ray_address", args.ray_address])

    cmd = [
        sys.executable,
        str(judger_script),
        "--source_output_path",
        str(source_output_path),
        "--model_path",
        str(model_path),
        "--prompt_path",
        str(prompt_path),
        "--output_path",
        str(output_path),
        "--num_workers",
        str(args.num_workers),
        "--batch_size",
        str(args.batch_size),
        "--max_length",
        str(args.max_length),
        "--gpu_memory_utilization",
        str(args.gpu_memory_utilization),
        "--thinking",
        args.thinking,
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
        *ray_args,
    ]

    print("command:", " ".join(cmd))
    print(f"log_path={log_path}")

    with log_path.open("w", encoding="utf-8") as log_file:
        subprocess.run(cmd, check=True, stdout=log_file, stderr=subprocess.STDOUT)


if __name__ == "__main__":
    main()
