from __future__ import annotations

import argparse
import os
import random
import socket
import time
from typing import Any, Callable, Dict, List, Sequence, Tuple

import ray
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams


def _str2bool(value: Any) -> bool:
    return str(value).strip().lower() in {"1", "true", "t", "yes", "y"}


@ray.remote(num_gpus=1)
class VLLMWorker:
    def __init__(self, worker_id: int, args_dict: Dict[str, Any]) -> None:
        self.worker_id = worker_id
        self.args = argparse.Namespace(**args_dict)
        vllm_port_base = int(getattr(self.args, "_vllm_port_base", 0) or 0)
        if vllm_port_base > 0:
            vllm_port = vllm_port_base + worker_id * 100
            os.environ["VLLM_PORT"] = str(vllm_port)
            os.environ.setdefault("VLLM_HOST_IP", "127.0.0.1")
            print(f"[worker {worker_id}] VLLM_PORT={vllm_port}")

        print(f"[worker {worker_id}] loading tokenizer: {self.args.model_path}")
        self.tokenizer = AutoTokenizer.from_pretrained(self.args.model_path, trust_remote_code=True)

        print(
            f"[worker {worker_id}] loading model: {self.args.model_path} "
            f"(gpu_memory_utilization={self.args.gpu_memory_utilization})"
        )
        requested_max_model_len = int(getattr(self.args, "max_model_len", 0) or 0)
        max_model_len = requested_max_model_len if requested_max_model_len > 0 else self.args.max_length + 1024
        requested_max_num_seqs = int(getattr(self.args, "vllm_max_num_seqs", 0) or 0)
        if requested_max_num_seqs > 0:
            max_num_seqs = requested_max_num_seqs
        else:
            max_num_seqs = max(1, int(getattr(self.args, "batch_size", 1) or 1))
        enforce_eager = _str2bool(getattr(self.args, "vllm_enforce_eager", True))
        self.llm = LLM(
            model=self.args.model_path,
            tokenizer=self.args.model_path,
            trust_remote_code=True,
            gpu_memory_utilization=self.args.gpu_memory_utilization,
            dtype="bfloat16",
            max_model_len=max_model_len,
            max_num_seqs=max_num_seqs,
            enforce_eager=enforce_eager,
            tensor_parallel_size=1,
        )
        self.sampling_params = SamplingParams(
            temperature=self.args.temperature,
            max_tokens=self.args.max_length,
            top_p=self.args.top_p,
        )
        print(f"[worker {worker_id}] ready.")

    def _build_chat_prompt(self, system_prompt: str, user_prompt: str, thinking: str) -> str:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        enable_thinking = _str2bool(thinking)
        try:
            return self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=enable_thinking,
            )
        except TypeError:
            return self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )

    def generate_indexed_prompts(
        self,
        indexed_user_prompts: List[Tuple[int, str]],
        system_prompt: str,
        batch_size: int,
        thinking: str,
    ) -> List[Tuple[int, str]]:
        results: List[Tuple[int, str]] = []
        if not indexed_user_prompts:
            return results

        for start in range(0, len(indexed_user_prompts), batch_size):
            batch = indexed_user_prompts[start : start + batch_size]
            prompts = [
                self._build_chat_prompt(system_prompt=system_prompt, user_prompt=user_prompt, thinking=thinking)
                for _, user_prompt in batch
            ]
            outputs = self.llm.generate(prompts, sampling_params=self.sampling_params)
            for (sample_idx, _), output in zip(batch, outputs):
                text = output.outputs[0].text.strip() if output.outputs else ""
                results.append((sample_idx, text))

        return results


def detect_num_workers(requested_workers: int, num_prompts: int) -> int:
    available_gpu = int(ray.cluster_resources().get("GPU", 0))
    if available_gpu <= 0:
        raise RuntimeError("Ray did not detect any GPU resource.")
    workers = requested_workers if requested_workers > 0 else available_gpu
    workers = min(workers, available_gpu)
    workers = min(workers, max(1, num_prompts))
    return workers


def split_indexed_prompts(indexed_prompts: Sequence[Tuple[int, str]], num_workers: int) -> List[List[Tuple[int, str]]]:
    shards: List[List[Tuple[int, str]]] = [[] for _ in range(num_workers)]
    for idx, item in enumerate(indexed_prompts):
        shards[idx % num_workers].append(item)
    return shards


def _port_is_bindable(port: int) -> bool:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("127.0.0.1", port))
        return True
    except OSError:
        return False


def choose_vllm_port_base(num_workers: int) -> int:
    max_worker_offset = max(0, num_workers - 1) * 100
    high = 64000 - max_worker_offset
    for _ in range(50):
        base = random.randint(20000, high)
        if all(_port_is_bindable(base + worker_id * 100) for worker_id in range(num_workers)):
            return base
    base = 20000 + (os.getpid() % 200) * 100
    return min(base, high)


class RayVLLMContext:
    def __init__(self, args: Any) -> None:
        self.args = args
        self.workers: List[Any] = []
        self.worker_args = dict(vars(args))

    def __enter__(self) -> "RayVLLMContext":
        try:
            if self.args.ray_address:
                ray.init(address=self.args.ray_address, ignore_reinit_error=True, include_dashboard=False)
            else:
                os.environ.setdefault("RAY_DISABLE_DASHBOARD", "1")
                ray.init(
                    address="local",
                    ignore_reinit_error=True,
                    include_dashboard=False,
                    _node_ip_address="127.0.0.1",
                )
        except Exception as exc:
            if self.args.ray_address:
                raise RuntimeError(f"Failed to connect to the Ray cluster at {self.args.ray_address}.") from exc
            raise RuntimeError("Failed to start a local Ray instance.") from exc
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if ray.is_initialized():
            ray.shutdown()

    def _ensure_workers(self, num_prompts: int) -> None:
        if self.workers:
            return
        num_workers = detect_num_workers(self.args.num_workers, num_prompts)
        print(f"ray available gpu={int(ray.cluster_resources().get('GPU', 0))}, using workers={num_workers}")
        self.worker_args["_vllm_port_base"] = choose_vllm_port_base(num_workers)
        print(f"vllm_port_base={self.worker_args['_vllm_port_base']}")
        self.workers = [VLLMWorker.remote(worker_id=i, args_dict=self.worker_args) for i in range(num_workers)]

    def run_generation_stage(
        self,
        stage_name: str,
        indexed_user_prompts: List[Tuple[int, str]],
        system_prompt: str,
        batch_size: int,
        thinking: str,
    ) -> Tuple[Dict[int, str], float]:
        t0 = time.perf_counter()
        if not indexed_user_prompts:
            return {}, 0.0

        self._ensure_workers(len(indexed_user_prompts))
        shards = split_indexed_prompts(indexed_user_prompts, len(self.workers))
        refs = []
        for worker_id, shard in enumerate(shards):
            if not shard:
                continue
            refs.append(
                self.workers[worker_id].generate_indexed_prompts.remote(
                    indexed_user_prompts=shard,
                    system_prompt=system_prompt,
                    batch_size=batch_size,
                    thinking=thinking,
                )
            )

        outputs: Dict[int, str] = {}
        while refs:
            done, refs = ray.wait(refs, num_returns=1)
            shard_outputs = ray.get(done[0])
            for prompt_idx, text in shard_outputs:
                outputs[prompt_idx] = text

        elapsed = time.perf_counter() - t0
        print(f"[{stage_name}] prompts={len(indexed_user_prompts)} inference_done_sec={elapsed:.2f}")
        return outputs, elapsed

    def run_generation_stage_incremental(
        self,
        stage_name: str,
        indexed_user_prompts: List[Tuple[int, str]],
        system_prompt: str,
        batch_size: int,
        thinking: str,
        on_batch_done: Callable[[Dict[int, str], Dict[str, int]], None],
    ) -> float:
        t0 = time.perf_counter()
        if not indexed_user_prompts:
            return 0.0

        self._ensure_workers(len(indexed_user_prompts))
        shards = split_indexed_prompts(indexed_user_prompts, len(self.workers))
        pending_batches: Dict[int, List[List[Tuple[int, str]]]] = {}
        for worker_id, shard in enumerate(shards):
            if not shard:
                continue
            pending_batches[worker_id] = [
                shard[start : start + batch_size]
                for start in range(0, len(shard), batch_size)
            ]

        in_flight: Dict[Any, Dict[str, int]] = {}
        worker_batch_counters: Dict[int, int] = {worker_id: 0 for worker_id in pending_batches}
        completed_batch_count = 0

        def submit_next_batch(worker_id: int) -> None:
            batches = pending_batches.get(worker_id) or []
            if not batches:
                return
            batch = batches.pop(0)
            worker_batch_counters[worker_id] += 1
            batch_ref = self.workers[worker_id].generate_indexed_prompts.remote(
                indexed_user_prompts=batch,
                system_prompt=system_prompt,
                batch_size=batch_size,
                thinking=thinking,
            )
            in_flight[batch_ref] = {
                "worker_id": worker_id,
                "worker_batch_index": worker_batch_counters[worker_id],
                "prompt_count": len(batch),
            }

        for worker_id in pending_batches:
            submit_next_batch(worker_id)

        while in_flight:
            done, _ = ray.wait(list(in_flight.keys()), num_returns=1)
            batch_ref = done[0]
            batch_meta = in_flight.pop(batch_ref)
            shard_outputs = ray.get(batch_ref)
            batch_outputs = {prompt_idx: text for prompt_idx, text in shard_outputs}
            completed_batch_count += 1
            print(
                f"[{stage_name}] worker={batch_meta['worker_id']} "
                f"worker_batch={batch_meta['worker_batch_index']} "
                f"prompts={batch_meta['prompt_count']} persisted_batch={completed_batch_count}"
            )
            on_batch_done(batch_outputs, dict(batch_meta))
            submit_next_batch(batch_meta["worker_id"])

        elapsed = time.perf_counter() - t0
        print(
            f"[{stage_name}] prompts={len(indexed_user_prompts)} "
            f"persisted_batches={completed_batch_count} inference_done_sec={elapsed:.2f}"
        )
        return elapsed
