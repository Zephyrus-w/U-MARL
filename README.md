# U-MARL Anonymous Code Package

This package contains the code needed to run the U-MARL instruct-model pipeline and the two post-training stages. It intentionally excludes model weights, datasets, generated predictions, logs, caches, and machine-specific launch scripts.

## Contents

- `src/`: inference pipeline, parsers, span validation, metrics, and summarization utilities.
- `prompts/for_instruct/`: instruct prompts for `en-mr`, `zh-en`, and `en-de`.
- `post_training/sft_for_instruct/`: first-level agent SFT data builders and LLaMA-Factory YAML templates.
- `post_training/phase1_judger_sft/`: direct-judge SFT/evaluation utilities and anonymized LLaMA-Factory YAML templates.
- `post_training/phase2_primary_rl/PettingLLMs_instruct/`: instruct-model AT-GRPO framework used for phase-2 primary-agent training.
- `post_training/phase2_primary_rl/scripts/`: Python helpers for merging epoch LoRA adapters and collecting epoch-evaluation metrics.

## Placeholders

The copied configuration files use placeholder roots instead of local absolute paths:

- `${REPO_ROOT}`: this repository root.
- `${MODEL_ROOT}`: local directory containing base or merged language models.
- `${DATA_ROOT}`: local directory containing prepared SFT/RL data.
- `${QE_DATA_ROOT}`: local directory containing QE train/test files.
- `${ENV_ROOT}`: local directory containing Python environments.

Replace these placeholders with local paths before running training or inference.

## Exclusions

The package does not include:

- model weights or LoRA checkpoints;
- raw, processed, or generated datasets;
- experiment outputs, logs, W&B runs, and cached files;
- bash launch scripts tied to a specific machine;
- data-construction scripts that mix test-set examples into training data.

## Notes

The pipeline code expects the model paths, prompt paths, and test files to be supplied explicitly through command-line arguments or environment variables. The included YAML files are templates that document the hyperparameters used for SFT and phase-2 AT-GRPO, but they are not bound to any private filesystem layout.
