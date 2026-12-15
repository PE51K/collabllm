#!/usr/bin/env python3
"""
Preparation: To run the following, you need to generate multiturn data from `scripts.engine.build_dataset`

DPO train a causal-LM + LoRA adapter on a multi-turn dataset.
Example (on 4 NVIDIA A100-SXM4-80GB GPUs):
-------
CUDA_VISIBLE_DEVICES=0,1,2,3 WANDB__SERVICE_WAIT=300 torchrun --master_port=56500 --nnodes=1 --nproc_per_node=4 -m scripts.train.offline_dpo \
    --dataset_repo collabllm/collabllm-multiturn-medium \
    --model_name meta-llama/Llama-3.1-8B-Instruct \
    --output_dir outputs/offline_dpo_from_base/collabllm-multiturn-medium \
    --per_device_train_batch_size 4 \
    --per_device_eval_batch_size 2 \
    --gradient_accumulation_steps 4 \
    --save_total_limit 10 \
    --num_train_epochs 8 \
    --learning_rate 5e-6 \
    --eval_steps 10 \
    --logging_steps 1 \
    --wandb_entity dsp-team \
    --wandb_project collabllm \
    --use_lora

CUDA_VISIBLE_DEVICES=0,1,2,3 WANDB__SERVICE_WAIT=300 torchrun --master_port=56500 --nnodes=1 --nproc_per_node=4 -m scripts.train.offline_dpo \
    --dataset_repo collabllm/collabllm-multiturn-math-hard \
    --model_name outputs/sft/collabllm-multiturn-math-hard \
    --output_dir outputs/offline_dpo/collabllm-multiturn-math-hard \
    --per_device_train_batch_size 4 \
    --per_device_eval_batch_size 4 \
    --gradient_accumulation_steps 4 \
    --save_total_limit 10 \
    --num_train_epochs 8 \
    --learning_rate 5e-6 \
    --eval_steps 10 \
    --logging_steps 1 \
    --wandb_entity dsp-team \
    --wandb_project collabllm \
    --use_lora
"""

from __future__ import annotations

import argparse, os, json, math
from typing import Tuple, Optional

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)
import torch.distributed as dist
from peft import PeftConfig, PeftModel, LoraConfig, get_peft_model
from collabllm.datasets.multiturn import MultiturnDataset
# docs/reproduction.md, CollabLLM: offline DPO, from SFT, training_framework: "TRL 0.18.1's DPO computation ported to
# transformers 5.22.2, no DeepSpeed"; TRL 0.18.1 itself fails to import with transformers 5.22.2.
from transformers import TrainerCallback, TrainingArguments
from collabllm.dpo_trl0181 import DPOTrainer0181
# docs/reproduction.md, CollabLLM: offline DPO, from SFT, split: the agreed split, by task.
from collabllm.datasets.task_split import release_rows
# docs/reproduction.md, CollabLLM: offline DPO, from SFT, trace_logging: loss, rewards, margin and pair accuracy per step.
from collabllm.train_log import JsonlLogCallback
import wandb


def save_staged(model, tok, output: str) -> None:
    """fixes: save_pretrained writes safetensors to the cluster's NFS at about 4 MB/s (8.4 GB of Qwen3.5-4B in 34
    minutes), while sequential writes reach 33 MB/s. The model is saved to the node's local disk, then copied."""
    import shutil
    import tempfile
    stage = tempfile.mkdtemp(prefix="save-staged-")
    try:
        model.save_pretrained(stage, safe_serialization=True)
        tok.save_pretrained(stage)
        os.makedirs(output, exist_ok=True)
        for name in os.listdir(stage):
            shutil.copyfile(os.path.join(stage, name), os.path.join(output, name))
    finally:
        shutil.rmtree(stage, ignore_errors=True)


class SaveAtThirds(TrainerCallback):
    """docs/reproduction.md, CollabLLM: offline DPO, from SFT, evaluation_loop: "3 validation checkpoints": a checkpoint
    after 1/3, 2/3 and all of the updates."""

    def __init__(self, total_steps: int):
        self.steps = {max(1, round(total_steps * k / 3)) for k in (1, 2, 3)}

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step in self.steps:
            control.should_save = True
        return control


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser("Parameter-free multiturn DPO trainer")

    # Data / paths
    p.add_argument("--dataset_repo", type=str, required=True)
    p.add_argument("--eval_ratio",   type=float, default=0.1)
    p.add_argument("--output_dir",   type=str, required=True)
    p.add_argument("--resume_ckpt_dir", type=str, default=None)

    # Base / adapter models
    p.add_argument("--model_name", type=str, required=True)
    p.add_argument("--peft_r",     type=int,   default=32)
    p.add_argument("--peft_alpha", type=int,   default=16)
    p.add_argument("--peft_dropout", type=float, default=0.1)
    p.add_argument("--target_modules",
                   type=str, default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj")

    # Optim & schedule
    p.add_argument("--learning_rate", type=float, default=1e-5)
    p.add_argument("--num_train_epochs", type=int, default=1)
    p.add_argument("--per_device_train_batch_size", type=int, default=4)
    p.add_argument("--per_device_eval_batch_size", type=int, default=4)
    p.add_argument("--gradient_accumulation_steps", type=int, default=4)
    p.add_argument("--eval_steps", type=int, default=500)
    p.add_argument("--save_total_limit", type=int, default=3)
    p.add_argument("--max_seq_length", type=int, default=4096)
    p.add_argument("--warmup_ratio", type=float, default=0)        
    p.add_argument("--logging_steps", type=int, default=1)           
    p.add_argument("--max_prompt_length", type=int, default=4096) 
    p.add_argument("--max_new_tokens", type=int, default=2048) 
    p.add_argument("--minimum_gap", type=float, default=0.02) 
    # docs/reproduction.md, CollabLLM: offline DPO, from SFT, training_data and split: with --split_file, only the pairs
    # of the benchmark's 450 training tasks, and no eval split.
    p.add_argument("--split_file", type=str, default=None)
    p.add_argument("--benchmark",  type=str, default=None, help="math-hard, bigcodebench or medium")
    p.add_argument("--max_steps", type=int, default=-1, help="stop after this many updates, for a smoke test")

    # Precision / hardware
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--use_lora", action="store_true", default=False)
    p.add_argument("--use_4bit", action="store_true", default=False)

    # Tracking
    p.add_argument("--wandb_project", type=str)
    p.add_argument("--wandb_entity",  type=str)
    p.add_argument("--push_to_hub",   action="store_true")
    p.add_argument("--hf_org",        type=str)

    # Optional JSON/YAML override
    p.add_argument("--config_file", type=str)

    args = p.parse_args()
    if args.config_file:
        with open(args.config_file) as f:
            override = json.load(f) if args.config_file.endswith(".json") else \
                       __import__("yaml").safe_load(f)
        for k, v in override.items():
            setattr(args, k, v)
    return args

# --------------------------------------------------------------------------- #
# Utilities
# --------------------------------------------------------------------------- #
def load_model_and_tokenizer(
    model_name: str,
    bnb_cfg: Optional[BitsAndBytesConfig],
    lora_cfg: Optional[LoraConfig],
    device: str = "cuda",
    is_eval: bool = False,
) -> Tuple[torch.nn.Module, AutoTokenizer]:
    try:
        pc = PeftConfig.from_pretrained(model_name)
        base = AutoModelForCausalLM.from_pretrained(
            pc.base_model_name_or_path,
            device_map={"": device},
            quantization_config=bnb_cfg,
            trust_remote_code=True,
        )
        model = PeftModel.from_pretrained(base, model_name, is_trainable=not is_eval)
        tok = AutoTokenizer.from_pretrained(pc.base_model_name_or_path, trust_remote_code=True)
    except Exception:
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            device_map={"": device},
            quantization_config=bnb_cfg,
            trust_remote_code=True,
        )
        tok = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        if lora_cfg:
            model = get_peft_model(model, lora_cfg)

    tok.padding_side, tok.pad_token = ("left" if is_eval else "right"), tok.eos_token
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total     = sum(p.numel() for p in model.parameters())
    print(f"Trainable params: {trainable:,}/{total:,} ({trainable/total:.2%})")
    
    print(model.device)
    return model, tok

# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> None:
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    local_rank = int(os.environ['LOCAL_RANK'])
    dist.init_process_group(backend='nccl', init_method=None)
    torch.cuda.set_device(local_rank)
    dist.barrier()

    # Dataset
    # docs/reproduction.md, CollabLLM: offline DPO, from SFT, training_data: "The same pairs, from the 450 training tasks
    # only"; evaluation_loop: "the trainer's eval loss is off".
    if args.split_file:
        source = release_rows(args.split_file, args.benchmark, "train")
        args.eval_ratio = 0.0
    else:
        source = args.dataset_repo
    ds = MultiturnDataset(source).to_dpo_dataset(eval_ratio=args.eval_ratio, minimum_gap=args.minimum_gap)
    print(f"DPO pairs: {len(ds['train'])} training, {len(ds['eval'])} eval")

    # Bits-and-bytes
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=args.use_4bit,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=False,
        bnb_4bit_compute_dtype=torch.bfloat16,
    ) if args.use_4bit else None

    # LoRA
    lora_cfg = LoraConfig(
        r=args.peft_r,
        lora_alpha=args.peft_alpha,
        bias="none",
        task_type="CAUSAL_LM",
        init_lora_weights="gaussian",
        target_modules=args.target_modules.split(","),
    ) if args.use_lora else None
    
    # Load model
    # docs/reproduction.md, CollabLLM: offline DPO, from SFT, trainable_part: "the SFT adapter merged into Qwen3.5-4B in
    # fp32, a new adapter of the same configuration, and the merged model as reference"; base_model: Qwen3.5-4B in
    # bf16. TRL 0.18.1 did the same merge inside DPOTrainer (a PeftModel with a peft_config), on the base model that
    # from_pretrained loads in fp32 by default in transformers 4.
    pc = PeftConfig.from_pretrained(args.model_name)
    base = AutoModelForCausalLM.from_pretrained(pc.base_model_name_or_path, dtype=torch.float32,
                                                device_map={"": "cpu"}, trust_remote_code=True)
    merged = PeftModel.from_pretrained(base, args.model_name).merge_and_unload()
    merged = merged.to(torch.bfloat16)
    tok = AutoTokenizer.from_pretrained(pc.base_model_name_or_path, trust_remote_code=True)
    # fixes: the new adapter's config names the base model that the SFT adapter was trained on, so the evaluation
    # (inference.py loads PeftConfig.base_model_name_or_path) would serve the DPO adapter without the SFT weights. The
    # merged SFT model is saved in bf16, the weights that the adapter trains on, and named as the adapter's base.
    merged_dir = os.path.join(args.output_dir, "sft-merged")
    if local_rank == 0:
        save_staged(merged, tok, merged_dir)
    merged = merged.to(args.device)
    model = get_peft_model(merged, lora_cfg)
    model.peft_config["default"].base_model_name_or_path = merged_dir
    tok.padding_side, tok.pad_token = "right", tok.eos_token
    model.print_trainable_parameters()

    # Trainer config
    # docs/reproduction.md, CollabLLM: offline DPO, from SFT, training_framework: no DeepSpeed; hardware_and_step_layout:
    # "One A6000; 4 right-padded pairs per micro-batch, accumulated to 64; full logits; a reference pass every step;
    # gradient checkpointing". beta, the loss type and the lengths go to DPOTrainer0181, as DPOConfig gave them.
    # evaluation_loop: the trainer's eval loss is off; checkpoints after 1/3, 2/3 and all of the updates.
    micro_batches = math.ceil(len(ds["train"]) / args.per_device_train_batch_size)
    steps_per_epoch = max(math.ceil(micro_batches / args.gradient_accumulation_steps), 1)
    total_steps = args.max_steps if args.max_steps > 0 else steps_per_epoch * args.num_train_epochs
    train_args = TrainingArguments(
        max_grad_norm=1.0,
        optim="adamw_torch",
        # trace_logging: the code hard-codes report_to="wandb", so a run needs a wandb login
        report_to="wandb" if args.wandb_project else "none",
        save_strategy="no",
        eval_strategy="no",
        gradient_checkpointing=True,  
        lr_scheduler_type="cosine",
        # docs/reproduction.md, CollabLLM: offline DPO, from SFT, training_framework: transformers 5.22 takes the warm-up
        # ratio as a float warmup_steps.
        warmup_steps=args.warmup_ratio,
        learning_rate=args.learning_rate,
        logging_steps=args.logging_steps,
        num_train_epochs=args.num_train_epochs,
        max_steps=args.max_steps,
        save_total_limit=args.save_total_limit,
        # docs/split-and-compute.md, common: no optimizer state in the checkpoints, which the evaluation does not read.
        save_only_model=True,
        gradient_checkpointing_kwargs={'use_reentrant': False},
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        run_name=args.output_dir,
        output_dir=args.output_dir,
        fp16=not torch.cuda.is_bf16_supported(), 
        bf16=torch.cuda.is_bf16_supported(),
    )

    # W&B
    if args.wandb_project and os.environ.get("LOCAL_RANK", "0") == "0":
        wandb.init(
            project=args.wandb_project,
            entity=args.wandb_entity,
            name=args.output_dir.replace("/", "_"),
            config=train_args.to_dict(),
            save_code=True,
            job_type="train",
        )
    
    def process(row):
        # docs/reproduction.md, CollabLLM: offline DPO, from SFT, base_model: Qwen3.5's template with thinking off, in the
        # reference and in the prompt.
        reference = tok.apply_chat_template(row["prompt"] + [{'role': 'assistant', 'content': row["chosen"]}], tokenize=False, enable_thinking=False)
        row["prompt"] = tok.apply_chat_template(row["prompt"], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        row["chosen"] = row["chosen"].strip() + tok.eos_token
        row["rejected"] = row["rejected"].strip() +  tok.eos_token
        # docs/reproduction.md, CollabLLM: offline DPO, from SFT, training_framework: "The prompt-and-answer assertion at
        # offline_dpo.py:262 must still hold under Qwen3.5's template". Llama 3.1's template ends the reference with
        # the eos token; Qwen3.5's writes a newline after its eos token <|im_end|>, which the assertion allows.
        assert reference in (row["prompt"] + row["chosen"], row["prompt"] + row["chosen"] + "\n"), (row["prompt"] + row["chosen"], reference)
        return row

    ds["train"] = ds["train"].map(process, load_from_cache_file=False)
    ds["eval"] = ds["eval"].map(process, load_from_cache_file=False)
    ds["train"] = ds["train"].select_columns(["prompt", "chosen", "rejected"])

    trainer = DPOTrainer0181(
        model=model,
        train_dataset=ds["train"],
        processing_class=tok,
        args=train_args,
        beta=0.1,
        max_length=args.max_new_tokens,
        max_prompt_length=args.max_prompt_length,
        callbacks=[JsonlLogCallback(os.path.join(args.output_dir, "train_log.jsonl")), SaveAtThirds(total_steps)],
    )
    trainer.train(resume_from_checkpoint=args.resume_ckpt_dir)

    trainer.save_model(args.output_dir)
    tok.save_pretrained(args.output_dir)

    if args.push_to_hub and args.hf_org:
        repo = f"offline_dpo-{args.dataset_repo.replace('/', '_')}"
        trainer.model.push_to_hub(f"{args.hf_org}/{repo}", private=True)
        tok.push_to_hub(f"{args.hf_org}/{repo}", private=True)

    if args.wandb_project:
        wandb.finish()

if __name__ == "__main__":
    main()