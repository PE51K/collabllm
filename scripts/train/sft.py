#!/usr/bin/env python3
"""
Preparation: To run the following, you need to generate multiturn data from `scripts.engine.build_dataset`

Fine-tune or SFT a causal-LM + LoRA adapter on a multi-turn dataset.
Examples:
w/ Lora (on 2 NVIDIA A100-SXM4-80GB GPUs):
-------
CUDA_VISIBLE_DEVICES=0,1 WANDB__SERVICE_WAIT=300 torchrun --master_port=56400 --nnodes=1 --nproc_per_node=2 -m scripts.train.sft \
    --dataset_repo collabllm/collabllm-multiturn-medium \
    --output_dir outputs/sft/collabllm-multiturn-medium \
    --model_name meta-llama/Llama-3.1-8B-Instruct \
    --per_device_train_batch_size 4 \
    --per_device_eval_batch_size 4 \
    --gradient_accumulation_steps 8 \
    --num_train_epochs 3 \
    --learning_rate 1e-5 \
    --eval_steps 1 \
    --logging_steps 1 \
    --wandb_entity dsp-team \
    --wandb_project collabllm \
    --use_lora

w/ Lora & Quantization (4-bit) (on 4 NVIDIA A100-SXM4-80GB GPUs):
-------
CUDA_VISIBLE_DEVICES=0,1,2,3 WANDB__SERVICE_WAIT=300 torchrun --master_port=56800 --nnodes=1 --nproc_per_node=4 -m scripts.train.sft \
    --dataset_repo collabllm/collabllm-multiturn-math-hard \
    --output_dir outputs/debug/collabllm-multiturn-math-hard \
    --model_name meta-llama/Llama-3.1-8B-Instruct \
    --per_device_train_batch_size 4 \
    --per_device_eval_batch_size 4 \
    --gradient_accumulation_steps 4 \
    --num_train_epochs 3 \
    --learning_rate 1e-5 \
    --eval_steps 1 \
    --logging_steps 1 \
    --wandb_entity dsp-team \
    --wandb_project collabllm \
    --lower_bound_metric "rewards.accuracy" \
    --lower_bound 0.5 \
    --use_lora  --use_4bit
"""

from __future__ import annotations

import argparse, os, json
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
# docs/reproduction.md, CollabLLM: SFT, split: the agreed split, by task.
from collabllm.datasets.task_split import release_rows
# docs/reproduction.md, CollabLLM: SFT, trace_logging: loss, learning rate and gradient norm per step to a local JSONL.
from collabllm.train_log import JsonlLogCallback
from trl import SFTConfig, SFTTrainer
import wandb

# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser("Parameter-free multiturn SFT trainer")

    # Data / paths
    p.add_argument("--dataset_repo",    type=str, required=True)
    p.add_argument("--output_dir",      type=str, required=True)
    p.add_argument("--resume_ckpt_dir", type=str, default=None)
    p.add_argument("--eval_ratio",         type=float, default=0.1)
    p.add_argument("--lower_bound_metric", type=str, default=None)
    p.add_argument("--lower_bound",        type=float, default=0.0)
    # docs/reproduction.md, CollabLLM: SFT, training_data and split: with --split_file, only the release rows of the
    # benchmark's 450 training tasks are read, and the trainer's eval split is empty.
    p.add_argument("--split_file", type=str, default=None)
    p.add_argument("--benchmark",  type=str, default=None, help="math-hard, bigcodebench or medium")
    # docs/reproduction.md, CollabLLM: SFT, hardware_and_step_layout: Liger's fused linear cross-entropy in place of the
    # full logits.
    p.add_argument("--liger_flce", action="store_true", default=False)
    p.add_argument("--max_steps", type=int, default=-1, help="stop after this many updates, for a smoke test")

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
class LigerFlceSFTTrainer(SFTTrainer):
    """docs/reproduction.md, CollabLLM: SFT, hardware_and_step_layout: "Liger's fused cross-entropy, without gradient
    checkpointing: a step's gradient differs 1.1% from the code's". TRL 1.19 refuses Liger's fused linear cross-entropy
    in its own Liger option, so the loss is computed here: the hidden states of the last layer go with the LM head's
    weight into Liger's kernel, which never builds the logits tensor. The token sum is divided by the trainer's
    num_items_in_batch, the label tokens of the whole update, as TRL's own loss does."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        from liger_kernel.transformers import LigerFusedLinearCrossEntropyLoss
        self._flce = LigerFusedLinearCrossEntropyLoss(reduction="sum", ignore_index=-100)

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        peft_model = self.accelerator.unwrap_model(model)
        causal_lm = peft_model.get_base_model() if hasattr(peft_model, "get_base_model") else peft_model
        # bf16 compute with the fp32 LoRA weights, as the Trainer's bf16 autocast gives the model's own forward
        with torch.autocast("cuda", dtype=torch.bfloat16):
            hidden = causal_lm.model(input_ids=inputs["input_ids"], attention_mask=inputs.get("attention_mask"),
                                     use_cache=False).last_hidden_state
            hidden = hidden[:, :-1].reshape(-1, hidden.shape[-1])
            labels = inputs["labels"][:, 1:].reshape(-1)
            loss = self._flce(causal_lm.lm_head.weight, hidden, labels)
        n = num_items_in_batch if num_items_in_batch is not None else (labels != -100).sum()
        loss = loss / torch.as_tensor(n, device=loss.device).clamp(min=1)
        return (loss, None) if return_outputs else loss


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
        # docs/reproduction.md, CollabLLM: SFT, base_model: Qwen3.5-4B in bf16.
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

    tok.padding_side, tok.pad_token = ("left" if is_eval else "right"), tok.eos_token
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total     = sum(p.numel() for p in model.parameters())
    print(f"Trainable params: {trainable:,}/{total:,} ({trainable/total:.2%})")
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
    # docs/reproduction.md, CollabLLM: SFT, training_data: "The release rows of the 450 training tasks of each release,
    # same filter"; split: the trainer's eval loss is off, so no row is held out.
    if args.split_file:
        source = release_rows(args.split_file, args.benchmark, "train")
        args.eval_ratio = 0.0
    else:
        source = args.dataset_repo
    ds = MultiturnDataset(source).to_sft_dataset(eval_ratio=args.eval_ratio,
                                                 lower_bound_metric=args.lower_bound_metric,
                                                 lower_bound=args.lower_bound)
    # docs/reproduction.md, CollabLLM: SFT, base_model: Qwen3.5's template with thinking off; TRL passes the row's
    # chat_template_kwargs to apply_chat_template.
    ds = ds.map(lambda row: {"chat_template_kwargs": {"enable_thinking": False}})
    print(f"SFT conversations: {len(ds['train'])} training, {len(ds['eval'])} eval")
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
    model, tok = load_model_and_tokenizer(
        args.model_name,
        bnb_cfg=bnb_cfg,
        lora_cfg=lora_cfg,
        device=args.device,
        is_eval=False,
    )

    # docs/reproduction.md, CollabLLM: SFT, training_framework: "TRL's SFTTrainer on transformers 5.22.2 and PEFT
    # 0.22.0, no DeepSpeed"; the ZeRO-2 configuration of the code is not passed on one GPU.
    do_eval = len(ds["eval"]) > 0

    # Trainer config (uses newly exposed warmup_ratio & logging_steps)
    train_cfg = SFTConfig(
        output_dir=args.output_dir,
        logging_steps=args.logging_steps,
        # docs/reproduction.md, CollabLLM: SFT, training_framework: transformers 5.22 takes the warm-up ratio as a float warmup_steps.
        warmup_steps=args.warmup_ratio,
        optim="adamw_torch",
        report_to="wandb" if args.wandb_project else "none",
        # docs/reproduction.md, CollabLLM: SFT, evaluation_loop: "the trainer's eval loss is off".
        do_eval=do_eval,
        eval_steps=args.eval_steps,
        save_strategy="epoch",
        eval_strategy="steps" if do_eval else "no",
        # docs/reproduction.md, CollabLLM: SFT, training_framework: transformers 5.22 names group_by_length as a
        # sampling strategy.
        train_sampling_strategy="group_by_length",
        # docs/reproduction.md, CollabLLM: SFT, hardware_and_step_layout: "Liger's fused cross-entropy, without
        # gradient checkpointing".
        gradient_checkpointing=not args.liger_flce,
        lr_scheduler_type="cosine",
        metric_for_best_model="eval_loss" if do_eval else None,
        learning_rate=args.learning_rate,
        num_train_epochs=args.num_train_epochs,
        max_steps=args.max_steps,
        save_total_limit=args.save_total_limit,
        # docs/split-and-compute.md, common: no optimizer state in the checkpoints, which the evaluation does not read.
        save_only_model=True,
        # docs/reproduction.md, CollabLLM: SFT, training_recipe: max length 4,096; TRL 1.19 names it max_length.
        max_length=args.max_seq_length,
        gradient_checkpointing_kwargs={'use_reentrant': False},
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        run_name=args.output_dir,
        fp16=not torch.cuda.is_bf16_supported(), 
        bf16=torch.cuda.is_bf16_supported(),  
    )

    # W&B
    if args.wandb_project and os.environ.get("LOCAL_RANK", "0") == "0":
        wandb.init(
            project=args.wandb_project,
            entity=args.wandb_entity,
            name=args.output_dir.replace("/", "_"),
            config=train_cfg.to_dict(),
            save_code=True,
            job_type="train",
        )
    
    # docs/reproduction.md, CollabLLM: SFT, training_framework: TRL 1.19 refuses a PeftModel together with a
    # peft_config; TRL 0.18.1 merged the fresh adapter and made a new one of the same configuration, so in both the
    # model trains one fresh adapter of CollabLLM's LoRA configuration.
    trainer_cls = LigerFlceSFTTrainer if args.liger_flce else SFTTrainer
    trainer = trainer_cls(
        model=model,
        train_dataset=ds["train"],
        eval_dataset=ds["eval"] if do_eval else None,
        processing_class=tok,
        peft_config=None if hasattr(model, "peft_config") else lora_cfg,
        args=train_cfg,
        callbacks=[JsonlLogCallback(os.path.join(args.output_dir, "train_log.jsonl"))],
    )
    trainer.train(resume_from_checkpoint=args.resume_ckpt_dir)

    trainer.save_model(args.output_dir)
    tok.save_pretrained(args.output_dir)

    if args.push_to_hub and args.hf_org:
        repo = f"sft-{args.dataset_repo.replace('/', '_')}"
        trainer.model.push_to_hub(f"{args.hf_org}/{repo}", private=True)
        tok.push_to_hub(f"{args.hf_org}/{repo}", private=True)

    if args.wandb_project:
        wandb.finish()

if __name__ == "__main__":

    main()
