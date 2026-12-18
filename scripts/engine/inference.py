#!/usr/bin/env python3
"""
Parallel multiturn inference with per-example metric collection.

Example run:
Inference for the base model:
On medium dataset:
-------
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 torchrun --nproc_per_node=8 --master_port=56900 -m scripts.engine.inference \
    --dataset_name medium \
    --model_name meta-llama/Llama-3.1-8B-Instruct \
    --output_dir outputs/base/collabllm-multiturn-medium/inference-user4o \
    --eval_metric_names "document->bleu" "interactivity" "token_amount" \
    --user_generation_kwargs '{"model": "gpt-4o"}' \
    --assistant_generation_kwargs '{"model": "meta-llama/Llama-3.1-8B-Instruct", "temperature": 0.8}' \
    --eval_generation_kwargs '{"model": "claude-3-5-sonnet-latest"}' \
    --eval_size 20

On math-hard dataset:
-------
CUDA_VISIBLE_DEVICES=6,7 torchrun --nproc_per_node=2 --master_port=56900 -m scripts.engine.inference \
    --dataset_name math-hard \
    --model_name meta-llama/Llama-3.1-8B-Instruct \
    --output_dir outputs/base/collabllm-multiturn-math-hard/inference-4o \
    --eval_metric_names accuracy interactivity token_amount \
    --user_generation_kwargs '{"model": "gpt-4o"}' \
    --assistant_generation_kwargs '{"model": "meta-llama/Llama-3.1-8B-Instruct", "temperature": 0.6}' \
    --eval_generation_kwargs '{"model": "claude-3-5-sonnet-latest"}' \
    --eval_size 50

Inference for collallm models:
On medium dataset:
-------
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 torchrun --nproc_per_node=8 --master_port=56900 -m scripts.engine.inference \
    --dataset_name medium \
    --model_name outputs/offline_dpo_from_base/collabllm-multiturn-medium/ \
    --output_dir outputs/offline_dpo_from_base/collabllm-multiturn-medium/inference-user4o \
    --eval_metric_names "document->bleu" "interactivity" "token_amount" \
    --user_generation_kwargs '{"model": "gpt-4o"}' \
    --assistant_generation_kwargs '{"model": "offline_dpo_from_base-medium-Llama-3.1-8B-Instruct", "temperature": 0.8}' \
    --eval_generation_kwargs '{"model": "claude-3-5-sonnet-latest"}' \
    --eval_size 20 \
    --use_lora \
    --add_system_prompt

On math-hard dataset:
-------
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 torchrun --nproc_per_node=8 --master_port=56900 -m scripts.engine.inference \
    --dataset_name math-hard \
    --model_name outputs/offline_dpo_from_base/collabllm-multiturn-math-hard/ \
    --output_dir outputs/offline_dpo_from_base/collabllm-multiturn-math-hard/inference-4o \
    --eval_metric_names accuracy interactivity token_amount \
    --user_generation_kwargs '{"model": "gpt-4o"}' \
    --assistant_generation_kwargs '{"model": "offline_dpo_from_base-math-hard-Llama-3.1-8B-Instruct", "temperature": 0.6}' \
    --eval_generation_kwargs '{"model": "claude-3-5-sonnet-latest"}' \
    --eval_size 50 \
    --use_lora \
    --add_system_prompt
"""
import os
import sys
import json
import glob
import time
import argparse
import logging
import torch
import numpy as np
from tqdm import tqdm
import torch.distributed as dist

from dotenv import load_dotenv
from typing import Optional, Tuple
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftConfig, PeftModel, LoraConfig, get_peft_model

from collabllm.reward import multiturn_aware_reward
from collabllm.simulation import ChatSessionSimulator
from examples.single_turn_ds import datasets_info
from examples.metrics import *
# docs/reproduction.md, CollabLLM: SFT, split: the validation tasks from the release and the test without -large tasks.
from collabllm.datasets.task_split import load_split, row_task_id, task_id, test_tasks, validation_tasks
# docs/reproduction.md, CollabLLM: SFT, trace_logging: every user, judge and extractor call of a conversation.
from collabllm import trace
# docs/reproduction.md, PIR: Active SFT, evaluation_loop: PIR's loop in this harness.
from collabllm import pir_loop
from collabllm.modules import UserSimulator

logger = logging.getLogger(__name__)


def parse_args():
    p = argparse.ArgumentParser("Distributed multiturn inference")

    # LoRA config
    p.add_argument("--peft_r", type=int, default=32)
    p.add_argument("--peft_alpha", type=int, default=16)
    p.add_argument(
        "--target_modules",
        type=str,
        default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj"
    )

    # Evaluation + model
    p.add_argument("--eval_size", type=int, default=500)
    p.add_argument("--max_new_tokens", type=int, default=2048) 
    p.add_argument("--max_model_len", type=int, default=8196)
    p.add_argument("--dataset_name", type=str, required=True)
    p.add_argument("--add_system_prompt", action="store_true", default=False)
    p.add_argument("--max_metric_workers", type=int, default=4)
    p.add_argument("--max_turns", type=int, default=14)
    p.add_argument("--model_name", type=str, required=True)
    p.add_argument("--output_dir", type=str, required=True)
    p.add_argument("--eval_metric_names", nargs="+", required=True)
    p.add_argument("--eval_generation_kwargs", type=json.loads, default={})
    p.add_argument("--user_generation_kwargs", type=json.loads, default={})
    p.add_argument("--assistant_generation_kwargs", type=json.loads, default={})
    p.add_argument("--gpu_memory_utilization", type=float, default=0.8)

    p.add_argument("--use_lora", action="store_true", default=False)
    p.add_argument("--use_4bit", action="store_true", default=False)

    # docs/reproduction.md, CollabLLM: SFT, split and evaluation_loop: the loader reads the 50 validation tasks from the
    # release or the test without -large tasks, by the task ids of the split file.
    p.add_argument("--split", choices=["validation", "test"], default="test")
    p.add_argument("--split_file", type=str, default=None)
    # docs/reproduction.md, CollabLLM: SFT, trace_logging: the checkpoint that each line of conversations.jsonl names.
    p.add_argument("--checkpoint", type=str, default=None)
    # docs/reproduction.md, CollabLLM: SFT, inference_engine: variant B serves the model with CUDA graphs; --enforce_eager
    # gives variant A's eager mode.
    p.add_argument("--enforce_eager", action="store_true", default=False)
    # docs/reproduction.md, PIR: Active SFT, evaluation_loop: "CollabLLM's harness with PIR's loop, prompts and token caps
    # ported, interactive and in self-play"; --pir_dir is the PIR repository, whose prompts the loop reads.
    p.add_argument("--mode", choices=["collabllm", "pir-interactive", "pir-self-play"], default="collabllm")
    p.add_argument("--pir_dir", type=str, default=None)
    # One A6000 per job in place of the code's torchrun ranks: --num_shards jobs split the items as the code's ranks
    # do, each writing its own lines; the last job to finish writes eval_results.json over all lines.
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--num_shards", type=int, default=1)

    return p.parse_args()



def load_model_and_tokenizer(
    model_name: str,
    bnb_cfg: Optional[BitsAndBytesConfig],
    lora_cfg: Optional[LoraConfig],
    device: str = "cuda",
    is_eval: bool = False,
    gpu_memory_utilization: float = 0.8,
    max_model_len: int = 8196,
    enforce_eager: bool = False,
) -> Tuple[torch.nn.Module, AutoTokenizer]:
    try:
        pc = PeftConfig.from_pretrained(model_name)
        # fixes: the model stays on the GPU only to save its adapter for vLLM; 8 GB of Qwen3.5-4B there and 0.85 of the
        # A6000's 48 GB for vLLM (docs/reproduction.md, CollabLLM: SFT, inference_engine, variant B) do not fit, so it
        # loads on the CPU.
        base = AutoModelForCausalLM.from_pretrained(
            pc.base_model_name_or_path,
            device_map={"": device},
            quantization_config=bnb_cfg,
            trust_remote_code=True,
            dtype=torch.bfloat16,
        )
        model = PeftModel.from_pretrained(base, model_name, is_trainable=not is_eval)
        tok = AutoTokenizer.from_pretrained(pc.base_model_name_or_path, trust_remote_code=True)
        base_model_name = pc.base_model_name_or_path
    except Exception:
        logger.error(f"Failed to load PeftConfig for {model_name}, loading as base model.")
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            device_map={"": device},
            quantization_config=bnb_cfg,
            trust_remote_code=True,
            dtype=torch.bfloat16,
        )
        tok = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        if lora_cfg:
            model = get_peft_model(model, lora_cfg)
        base_model_name = model_name

    tok.padding_side, tok.pad_token = ("left" if is_eval else "right"), tok.eos_token
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total     = sum(p.numel() for p in model.parameters())
    print(f"Trainable params: {trainable:,}/{total:,} ({trainable/total:.2%})")

    try:
        from vllm import LLM

        vllm_base_model = LLM(
            model=base_model_name,
            dtype="bfloat16" if torch.cuda.is_bf16_supported() else "float16",
            quantization="bitsandbytes" if bnb_cfg else None,
            enable_lora=True if lora_cfg else False,
            max_lora_rank=lora_cfg.r if lora_cfg else None,
            # Use `distributed_executor_backend="external_launcher"` so that
            # this llm engine/instance only creates one worker.
            distributed_executor_backend="external_launcher",
            gpu_memory_utilization=gpu_memory_utilization,
            max_model_len=max_model_len,
            # docs/reproduction.md, CollabLLM: SFT, inference_engine: "Variant B: memory share 0.85, CUDA graphs, the
            # LoRA adapter served".
            enforce_eager=enforce_eager,
        )
    except ImportError:
        vllm_base_model = None
    
    return model.eval(), tok, vllm_base_model


def _item_id(ex, idx, task_key):
    """docs/reproduction.md, CollabLLM: SFT, trace_logging: the item of a line, the task id of the split file."""
    return row_task_id(ex, task_key) if task_key else str(idx)


def _done_ids(output_dir):
    done = set()
    for path in glob.glob(os.path.join(output_dir, "conversations*.jsonl")):
        # docs/reproduction.md, CollabLLM: SFT, llm_api_source: a line that a stopped job cut is skipped
        done.update(r["item"] for r in trace.read_jsonl(path))
    return done


def _aggregate(args, n_items):
    """eval_results.json over every line of the run's conversations*.jsonl, as the code averages over all ranks."""
    rows = []
    for path in sorted(glob.glob(os.path.join(args.output_dir, "conversations*.jsonl"))):
        rows += trace.read_jsonl(path)
    metrics = {}
    for k in args.eval_metric_names + (["helpfulness"] if args.mode == "pir-interactive" else []):
        vals = [r["metrics"][k] for r in rows if r["metrics"].get(k) is not None]
        metrics[k] = float(np.mean(vals)) if vals else None
    avg_metrics = dict(metrics)
    avg_metrics.update(n_items=n_items, n_scored=len(rows), complete=len(rows) == n_items,
                       api_cost_usd=round(sum(c.get("cost_usd", 0) for r in rows for c in r["calls"]), 4))
    if args.mode == "pir-interactive":
        avg_metrics["mean_asking_rounds"] = float(np.mean([len(r["pir"]["rounds"]) for r in rows])) if rows else None
    settings = vars(args)
    if args.mode != "collabllm":
        # fixes: PIR's loop takes its lengths and turns from pir_loop.py and serves the merged model without LoRA or a
        # system prompt of CollabLLM, so those arguments are replaced by pir_loop's limits in the results.
        settings = {k: v for k, v in settings.items() if k not in (
            "max_new_tokens", "max_model_len", "max_turns", "add_system_prompt", "use_lora", "use_4bit", "peft_r",
            "peft_alpha", "target_modules")}
        settings["pir_limits"] = dict(max_prompt_length=pir_loop.MAX_PROMPT_LENGTH,
                                      max_action_length=pir_loop.MAX_ACTION_LENGTH,
                                      max_response_length=pir_loop.MAX_RESPONSE_LENGTH,
                                      max_obs_length=pir_loop.MAX_OBS_LENGTH, max_turns=pir_loop.MAX_TURNS)
    avg_metrics.update(**settings)
    with open(os.path.join(args.output_dir, "eval_results.json"), "w") as f:
        json.dump(avg_metrics, f, indent=2)
    with open(os.path.join(args.output_dir, "eval_details.json"), "w") as f:
        json.dump([(r["metrics"], r["messages"]) for r in rows], f, indent=2)
    return avg_metrics


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    # Distributed init
    dist.init_process_group(backend="nccl")
    local_rank = int(os.environ["LOCAL_RANK"])
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    torch.cuda.set_device(local_rank)

    # Load data and slice
    dataset_cls = datasets_info[args.dataset_name]["class"]
    task_desc = datasets_info[args.dataset_name]["task_desc"]
    task_key = None
    # docs/reproduction.md, CollabLLM: SFT, evaluation_loop: "Its loader also reads the 50 validation tasks from the
    # release and drops -large tasks from the test".
    if args.split_file:
        task_key = load_split(args.split_file, args.dataset_name)["task_key"]
        if args.split == "validation":
            full_testset = validation_tasks(args.split_file, args.dataset_name)
        else:
            full_testset = test_tasks(args.split_file, args.dataset_name, dataset_cls().to_hf_dataset()["test"])
    else:
        full_testset = dataset_cls().to_hf_dataset()["test"]
    # fixes: select(range(eval_size)) fails when the split holds fewer items than --eval_size (500 by default; the
    # BigCodeBench test split has 228 tasks).
    if args.eval_size > 0:
        full_testset = full_testset.select(range(min(args.eval_size, len(full_testset))))
    total_size = len(full_testset)
    # One job per shard on one GPU, as the code's ranks split the items.
    world_size, rank = (args.num_shards, args.shard) if args.num_shards > 1 else (world_size, rank)
    shard_size = total_size // world_size
    start = rank * shard_size
    end = total_size if rank == world_size - 1 else (rank + 1) * shard_size
    testset = full_testset.select(range(start, end))

    # docs/reproduction.md, CollabLLM: SFT, trace_logging: one line per conversation, written when it ends; a rerun
    # skips the items that the run's lines hold.
    done = _done_ids(args.output_dir)
    pending = [(start + i, ex) for i, ex in enumerate(testset)
               if _item_id(ex, start + i, task_key) not in done]
    print(f"{args.split}: {total_size} items, shard {rank}/{world_size}: {len(testset)}, pending {len(pending)}")
    out_path = os.path.join(args.output_dir, f"conversations.shard{rank}.jsonl")
    err_path = os.path.join(args.output_dir, f"errors.shard{rank}.jsonl")
    # docs/reproduction.md, CollabLLM: SFT, llm_api_source: the next line starts after the last whole one
    trace.cut_torn_line(out_path)

    lora_cfg = LoraConfig(
        r=args.peft_r,
        lora_alpha=args.peft_alpha,
        bias="none",
        task_type="CAUSAL_LM",
        init_lora_weights="gaussian",
        target_modules=args.target_modules.split(","),
    ) if args.use_lora else None

    # Bits-and-bytes
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=args.use_4bit,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=False,
        bnb_4bit_compute_dtype=torch.bfloat16,
    ) if args.use_4bit else None

    torch.cuda.empty_cache()

    api_stop = None
    if pending and args.mode == "collabllm":
        # Load model
        model, tok, vllm = load_model_and_tokenizer(
            model_name=args.model_name,
            lora_cfg=lora_cfg,
            bnb_cfg=bnb_cfg, # No quantization for eval
            is_eval=True,
            max_model_len=args.max_model_len,
            # fixes: --gpu_memory_utilization was parsed but not passed, so vLLM always took the default of 0.8.
            gpu_memory_utilization=args.gpu_memory_utilization,
            # see load_model_and_tokenizer: the model only saves its adapter, on the CPU.
            device="cpu",
            enforce_eager=args.enforce_eager,
        )
    elif pending:
        # docs/reproduction.md, PIR: Active SFT, inference_engine: "The adapter and the 6 new embedding rows are merged
        # into the weights that vLLM loads"; the loop needs no copy of the model outside vLLM.
        from vllm import LLM
        model = None
        tok = AutoTokenizer.from_pretrained(args.model_name)
        vllm = LLM(model=args.model_name, dtype="bfloat16", distributed_executor_backend="external_launcher",
                   gpu_memory_utilization=args.gpu_memory_utilization, max_model_len=args.max_model_len,
                   enforce_eager=args.enforce_eager)
        pir_prompts = pir_loop.load_prompts(args.pir_dir)

    if pending:
        ensembled_kwargs = {
            "local_model": model,
            "local_tokenizer": tok if model is not None else None,
            "vllm_base_model": vllm if model is not None else None,
            "assistant_generation_kwargs": args.assistant_generation_kwargs,
            "user_generation_kwargs": args.user_generation_kwargs,
        }
    # Run local inference
    # fixes: an item that raised waited for a rerun by hand, so the chain stopped at the incomplete validation of SFT on
    # bigcodebench (jobs 33425 and 33427, 2026-12-16); the job tries the items that raised again, in up to 3 passes.
    for attempt in range(3):
        failed = []
        for idx, ex in tqdm(pending, desc=f"Rank {rank} processing examples"):
            item = _item_id(ex, idx, task_key)
            tr = trace.open_trace()
            started = time.time()
            pir = None
            try:
                if args.mode == "collabllm":
                    chat_history = ChatSessionSimulator().run_chat_simulation(
                        num_samples=1, # sample one conversation
                        chat_history=None,
                        max_new_turns=args.max_turns,
                        task_desc=task_desc,
                        single_turn_prompt=ex["single_turn_prompt"],
                        add_system_prompt_ratio=1.0 if args.add_system_prompt else 0.0,
                        verbose=False,
                        **ensembled_kwargs
                    )
                    chat_history = chat_history[0]
                else:
                    # docs/reproduction.md, PIR: Active SFT, simulated_user: "First message: CollabLLM's simulated user on
                    # DeepSeek, since test tasks have no release row".
                    first = UserSimulator(task_desc=task_desc, single_turn_prompt=ex["single_turn_prompt"],
                                          **args.user_generation_kwargs)([])
                    pir = pir_loop.run_conversation(
                        vllm, tok, benchmark=args.dataset_name, single_turn_prompt=ex["single_turn_prompt"],
                        first_user_message=first, mode=args.mode.split("-", 1)[1],
                        temperature=args.assistant_generation_kwargs.get("temperature", 0.0),
                        top_p=args.assistant_generation_kwargs.get("top_p", 1.0),
                        prompts=pir_prompts, user_kwargs=args.user_generation_kwargs)
                    # docs/reproduction.md, PIR: Active SFT, evaluation_loop: "Scored by CollabLLM's metrics on the text
                    # after </think>, as for the CollabLLM models".
                    chat_history = pir_loop.messages_for_metrics(pir)

                metrics = multiturn_aware_reward(
                    num_samples=1, 
                    max_new_turns=0, # evaluate the current chat
                    task_desc=task_desc,
                    single_turn_prompt=ex["single_turn_prompt"],
                    single_turn_completion=ex["single_turn_completion"],
                    metadata=ex["single_turn_metadata"],
                    reward_generation_kwargs=args.eval_generation_kwargs,
                    chat_history=chat_history,
                    metric_names=args.eval_metric_names,
                    metric_weights=[0] * len(args.eval_metric_names),
                    max_metric_workers=args.max_metric_workers,
                    **ensembled_kwargs
                )

                metrics = {k: float(np.mean(v)) for k, v in metrics.items()}
                # docs/reproduction.md, PIR: Active SFT, judges: "PIR's helpfulness prompt on DeepSeek", one score per
                # asking round, averaged over the conversation's rounds.
                if args.mode == "pir-interactive":
                    rounds = [(r["asking"], r["response"]) for r in pir["rounds"]]
                    scores = [pir_loop.helpfulness(pir_prompts["helpfulness"], ex["single_turn_prompt"], q, rounds[:i],
                                                   {k: v for k, v in args.eval_generation_kwargs.items()})
                              for i, (q, _) in enumerate(rounds)]
                    pir["helpfulness"] = scores
                    metrics["helpfulness"] = float(np.mean(scores)) if scores else None
            except trace.ApiStop as e:
                api_stop = e
                break
            except Exception as e:  # noqa: BLE001
                # one failed item does not end the run; a rerun tries it again
                logger.exception("item %s failed", item)
                with open(err_path, "a") as f:
                    f.write(json.dumps({"item": item, "error": repr(e)[:2000], "calls": tr.calls}, default=str) + "\n")
                failed.append((idx, ex))
                continue
            finally:
                trace.close_trace()

            line = {"item": item, "index": idx, "split": args.split, "benchmark": args.dataset_name,
                    "checkpoint": args.checkpoint or args.model_name, "mode": args.mode,
                    "seconds": round(time.time() - started, 1), "metrics": metrics, "messages": chat_history,
                    "calls": tr.calls}
            if pir is not None:
                line["pir"] = pir
            with open(out_path, "a") as f:
                f.write(json.dumps(line, default=str) + "\n")
        if api_stop is not None or not failed:
            break
        pending = failed

    results = _aggregate(args, total_size)
    print(json.dumps({k: results[k] for k in list(results)[:len(args.eval_metric_names) + 6]}, indent=2))

    dist.destroy_process_group()
    # docs/reproduction.md, CollabLLM: SFT, llm_api_source: at a stop, trace.ApiStop has written the stop file and the
    # run exits with code 75; reproduction/jobs/api_guard.py then holds the job, which resumes from its lines.
    if api_stop is not None:
        print(f"API stop: {api_stop}", file=sys.stderr)
        sys.exit(75)

if __name__ == "__main__":
    load_dotenv(".env")
    main()
