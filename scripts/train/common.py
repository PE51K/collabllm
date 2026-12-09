"""
Helpers shared by sft.py and offline_dpo.py: the optional torchrun start, the
task-level split, and the arguments that both scripts add for one-GPU runs.

Variant B on Qwen3.5-4B: the group trains on one A6000 without torchrun, on the
training tasks of its pinned split, with bf16 weights and the gradient
checkpointing of each variant.
"""

from __future__ import annotations

import argparse
import os
from typing import Tuple

import torch
import torch.distributed as dist

from collabllm.datasets.multiturn import MultiturnDataset
from collabllm.datasets.split import load_split


def add_run_args(p: argparse.ArgumentParser) -> None:
    """Arguments of the task split, the weights' dtype, and the training loop."""
    p.add_argument("--split_file", type=str, default=None,
                   help="JSON file of task ids (collabllm/datasets/split.py); "
                        "trains on the tasks of --split_name and skips --eval_ratio")
    p.add_argument("--split_name", type=str, default="train")
    p.add_argument("--benchmark", type=str, default=None,
                   help="key of --split_file, such as math-hard, bigcodebench, or medium")
    p.add_argument("--dtype", type=str, default="bfloat16",
                   help="dtype of the base weights: bfloat16, float32, or auto")
    p.add_argument("--gradient_checkpointing", type=int, default=1)
    p.add_argument("--save_only_model", action="store_true",
                   help="save checkpoints without optimizer and scheduler states")
    p.add_argument("--deepspeed", action="store_true",
                   help="DeepSpeed ZeRO-2 in a single process; torchrun runs always use it")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max_steps", type=int, default=-1, help="stop after this many updates, for a smoke test")


def init_distributed() -> int:
    """Start torch.distributed under torchrun; return the world size, 1 for a plain `python -m` run."""
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size > 1:
        local_rank = int(os.environ["LOCAL_RANK"])
        dist.init_process_group(backend="nccl", init_method=None)
        torch.cuda.set_device(local_rank)
        dist.barrier()
    return world_size


def load_multiturn(args: argparse.Namespace) -> Tuple[MultiturnDataset, float]:
    """The release rows, restricted to the tasks of --split_name if --split_file is given, and the eval ratio."""
    mds = MultiturnDataset(args.dataset_repo)
    if args.split_file:
        if not args.benchmark:
            raise ValueError("--split_file needs --benchmark")
        ids, key = load_split(args.split_file, args.benchmark, args.split_name)
        mds.select_tasks(ids, task_key=key)
        return mds, 0.0
    return mds, args.eval_ratio


def torch_dtype(name: str):
    return name if name == "auto" else getattr(torch, name)


def deepspeed_config(args: argparse.Namespace, world_size: int, overlap_comm: bool):
    """ZeRO-2 as the upstream scripts set it, or None for a single process without --deepspeed."""
    if world_size == 1 and not args.deepspeed:
        return None
    return {
        "zero_optimization": {
            "stage": 2,
            "overlap_comm": overlap_comm,
            "reduce_bucket_size": "auto",
            "contiguous_gradients": True,
            "offload_optimizer": {"device": "none"},
            "offload_param": {"device": "none"},
        },
        "gradient_clipping": "auto",
        "train_batch_size": "auto",
        "train_micro_batch_size_per_gpu": args.per_device_train_batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "steps_per_print": 200,
    }
