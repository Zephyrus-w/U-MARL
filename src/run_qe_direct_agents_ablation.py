#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
from pathlib import Path

from qe_pipeline.constants import DEFAULT_PROMPT_CONFIG_PATH
from qe_pipeline.direct_agents_ablation import run_direct_agents_ablation


PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"
DEFAULT_FACTUAL_PROMPT_PATH = str(PROMPTS_DIR / "factual_error_agent_prompt_no_unsure.txt")
DEFAULT_TERM_PROMPT_PATH = str(PROMPTS_DIR / "term_agent_prompt_no_unsure.txt")
DEFAULT_LOANWORD_PROMPT_PATH = str(PROMPTS_DIR / "loanword_agent_prompt_no_unsure.txt")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the no-pipeline direct multi-agent ablation from raw test data without reusing any existing primary-agent outputs."
    )
    parser.add_argument("--input_path", type=str, required=True, help="Raw test dataset (.json/.jsonl) to run from scratch.")
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--output_path", type=str, required=True)

    parser.add_argument("--prompt_config_path", type=str, default=DEFAULT_PROMPT_CONFIG_PATH)
    parser.add_argument("--factual_prompt_path", type=str, default=DEFAULT_FACTUAL_PROMPT_PATH)
    parser.add_argument("--term_prompt_path", type=str, default=DEFAULT_TERM_PROMPT_PATH)
    parser.add_argument("--loanword_prompt_path", type=str, default=DEFAULT_LOANWORD_PROMPT_PATH)

    parser.add_argument("--checkpoint_path", type=str, default="")
    parser.add_argument("--trace_path", type=str, default="")
    parser.add_argument("--state_path", type=str, default="")
    parser.add_argument("--metrics_path", type=str, default="")

    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--max_length", type=int, default=16384)
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.9)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--top_p", type=float, default=0.8)
    parser.add_argument("--thinking", type=str, choices=["yes", "no"], default="yes")
    parser.add_argument("--max_samples", type=int, default=0)
    parser.add_argument("--resume", type=str, default="true")
    parser.add_argument("--ray_address", type=str, default="")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_direct_agents_ablation(args)


if __name__ == "__main__":
    main()
