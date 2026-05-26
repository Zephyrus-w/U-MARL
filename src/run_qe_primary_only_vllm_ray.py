#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse

from qe_pipeline.common import (
    derive_checkpoint_path,
    derive_metrics_path,
    derive_state_path,
    derive_trace_path,
    load_input_data,
    save_json,
    str2bool,
    utcnow_iso,
)
from qe_pipeline.constants import AGENT_SPECS, AGENT_SPEC_BY_ID, DEFAULT_PROMPT_CONFIG_PATH
from qe_pipeline.pipeline import _print_summary, _remove_if_exists, _run_primary_stage
from qe_pipeline.prompts import load_prompt_templates
from qe_pipeline.workspace import (
    extend_invalid_primary_attempt_budget,
    initialize_rows,
    persist_updated_rows,
    refresh_final_summary,
    rewrite_latest_output,
    set_primary_required_agent_ids,
    summarize_rows,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run only the 5 primary QE agents and keep unsure items for later direct-judger resolution."
    )
    parser.add_argument("--input_path", type=str, required=True)
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--output_path", type=str, required=True)

    parser.add_argument("--prompt_config_path", type=str, default=DEFAULT_PROMPT_CONFIG_PATH)

    parser.add_argument("--checkpoint_path", type=str, default="")
    parser.add_argument("--trace_path", type=str, default="")
    parser.add_argument("--state_path", type=str, default="")
    parser.add_argument("--metrics_path", type=str, default="")

    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--max_length", type=int, default=16384)
    parser.add_argument(
        "--max_model_len",
        type=int,
        default=0,
        help="vLLM context length for prompt + generation. 0 keeps the legacy max_length + 1024 behavior.",
    )
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.9)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--top_p", type=float, default=0.8)
    parser.add_argument("--thinking", type=str, choices=["yes", "no"], default="yes")
    parser.add_argument(
        "--max_attempts",
        type=int,
        default=0,
        help="Override per-agent parse retry budget. 0 keeps the pipeline default.",
    )
    parser.add_argument(
        "--primary_agent_ids",
        type=str,
        default="",
        help="Comma-separated primary agent ids to run and require, e.g. factual,term,loanword. Empty means all agents.",
    )
    parser.add_argument(
        "--parser_profile",
        type=str,
        default="default",
        help="Primary parser profile. Use instruct_no_reason for instruct prompts that omit <reason>.",
    )
    parser.add_argument("--max_samples", type=int, default=0)
    parser.add_argument("--resume", type=str, default="true")
    parser.add_argument("--ray_address", type=str, default="")
    parser.add_argument(
        "--ignore_attempt_count",
        action="store_true",
        help="After one full primary pass has completed, unlock invalid_primary samples for up to 3 more primary-agent retries.",
    )
    return parser.parse_args()


def parse_primary_agent_ids(raw: str) -> list[str]:
    if not raw:
        return [spec["agent_id"] for spec in AGENT_SPECS]
    agent_ids = [part.strip() for part in raw.split(",") if part.strip()]
    unknown = [agent_id for agent_id in agent_ids if agent_id not in AGENT_SPEC_BY_ID]
    if unknown:
        raise ValueError(f"Unknown primary agent ids: {unknown}. Valid ids: {sorted(AGENT_SPEC_BY_ID)}")
    ordered = [spec["agent_id"] for spec in AGENT_SPECS if spec["agent_id"] in set(agent_ids)]
    if not ordered:
        raise ValueError("--primary_agent_ids did not contain any valid agent id.")
    return ordered


def primary_stage_is_complete(rows) -> bool:
    return bool(rows) and all(bool((row.get("primary") or {}).get("complete")) for row in rows)


def main() -> None:
    from qe_pipeline.inference import RayVLLMContext

    args = parse_args()
    args.resume = str2bool(getattr(args, "resume", True))

    checkpoint_path = getattr(args, "checkpoint_path", "") or derive_checkpoint_path(args.output_path)
    trace_path = getattr(args, "trace_path", "") or derive_trace_path(args.output_path)
    state_path = getattr(args, "state_path", "") or derive_state_path(args.output_path)
    metrics_path = getattr(args, "metrics_path", "") or derive_metrics_path(args.output_path)

    if not args.resume:
        for path in (args.output_path, checkpoint_path, trace_path, state_path, metrics_path):
            _remove_if_exists(path)

    input_data = load_input_data(args.input_path)
    if args.max_samples > 0:
        input_data = input_data[: args.max_samples]
    if not input_data:
        raise ValueError("Input dataset is empty.")

    rows = initialize_rows(
        input_data=input_data,
        output_path=args.output_path,
        checkpoint_path=checkpoint_path,
        resume=args.resume,
    )
    args.primary_agent_ids = parse_primary_agent_ids(args.primary_agent_ids)
    for row in rows:
        set_primary_required_agent_ids(row, args.primary_agent_ids)
        if args.max_attempts > 0:
            for agent_id in args.primary_agent_ids:
                row["primary"]["agent_outputs"][agent_id]["max_attempt_count"] = max(1, int(args.max_attempts))
        refresh_final_summary(row)

    print("============================================================")
    print("[run-config]")
    print(
        f"input_path={args.input_path}\n"
        f"model_path={args.model_path}\n"
        f"output_path={args.output_path}\n"
        f"checkpoint_path={checkpoint_path}\n"
        f"trace_path={trace_path}\n"
        f"state_path={state_path}\n"
        f"metrics_path={metrics_path}"
    )
    print(
        f"mode=primary_only resume={args.resume} "
        f"ignore_attempt_count={bool(args.ignore_attempt_count)} "
        f"primary_agent_ids={','.join(args.primary_agent_ids)} "
        f"parser_profile={args.parser_profile} "
        f"max_attempts={args.max_attempts if args.max_attempts > 0 else 'default'} "
        f"max_samples={args.max_samples} "
        f"num_workers={args.num_workers} batch_size={args.batch_size}"
    )
    print(
        f"max_length={args.max_length} max_model_len={args.max_model_len or 'legacy'} thinking={args.thinking} "
        f"temperature={args.temperature} top_p={args.top_p}"
    )
    print("============================================================")
    _print_summary("before", rows)

    if args.ignore_attempt_count:
        if primary_stage_is_complete(rows):
            unlocked_indices = extend_invalid_primary_attempt_budget(rows)
            if unlocked_indices:
                persist_updated_rows(
                    checkpoint_path=checkpoint_path,
                    trace_path=trace_path,
                    all_rows=rows,
                    updated_indices=unlocked_indices,
                    stage="primary.ignore_attempt_count",
                    message=f"extended_retry_budget_by=3 rows={len(unlocked_indices)}",
                )
            print(
                "[primary] --ignore_attempt_count enabled after a completed primary pass; "
                f"unlocked_invalid_rows={len(unlocked_indices)}"
            )
        else:
            print(
                "[primary] --ignore_attempt_count was passed, but the primary pass is not complete yet; "
                "ignoring this flag for the current run."
            )

    primary_roles = [spec["config_role"] for spec in AGENT_SPECS if spec["agent_id"] in set(args.primary_agent_ids)]
    role_to_template = load_prompt_templates(args.prompt_config_path, roles=primary_roles)
    stage_timings = {}

    with RayVLLMContext(args) as backend:
        _run_primary_stage(
            args=args,
            role_to_template=role_to_template,
            rows=rows,
            backend=backend,
            checkpoint_path=checkpoint_path,
            trace_path=trace_path,
            stage_timings=stage_timings,
        )

    rewrite_latest_output(args.output_path, rows)

    save_json(
        metrics_path,
        {
            "metric_name": "qe_primary_only",
            "generated_at": utcnow_iso(),
            "input_path": args.input_path,
            "model_path": args.model_path,
            "output_path": args.output_path,
            "ignore_attempt_count": bool(args.ignore_attempt_count),
            "summary": summarize_rows(rows),
            "timing_sec": stage_timings,
        },
    )
    save_json(
        state_path,
        {
            "generated_at": utcnow_iso(),
            "mode": "primary_only",
            "resume": args.resume,
            "ignore_attempt_count": bool(args.ignore_attempt_count),
            "input_path": args.input_path,
            "model_path": args.model_path,
            "output_path": args.output_path,
            "checkpoint_path": checkpoint_path,
            "trace_path": trace_path,
            "metrics_path": metrics_path,
            "summary": summarize_rows(rows),
        },
    )

    _print_summary("after", rows)
    print(f"output_path={args.output_path}")
    print(f"checkpoint_path={checkpoint_path}")
    print(f"trace_path={trace_path}")
    print(f"state_path={state_path}")
    print(f"metrics_path={metrics_path}")


if __name__ == "__main__":
    main()
