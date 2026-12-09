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

w/ Lora on one GPU, on the training tasks of a split file (collabllm/datasets/split.py):
-------
python -m scripts.train.sft \
    --dataset_repo collabllm/collabllm-multiturn-math-hard-large \
    --split_file splits.json --benchmark math-hard --split_name train \
    --output_dir outputs/sft/math-hard \
    --model_name Qwen/Qwen3.5-4B \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 64 \
    --num_train_epochs 3 \
    --learning_rate 1e-5 \
    --gradient_checkpointing 0 \
    --save_only_model \
    --use_lora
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
from peft import PeftConfig, PeftModel, LoraConfig
from trl import SFTConfig, SFTTrainer

# Variant B on Qwen3.5-4B: one GPU without torchrun, the task split of the group, and wandb
# imported only when --wandb_project asks for it, since the group's environment has none.
from scripts.train.common import add_run_args, deepspeed_config, init_distributed, load_multiturn, torch_dtype


# Variant B on Qwen3.5-4B: TRL 1.19, which imports with transformers 5.22 where the code's TRL
# 0.18.1 fails, computes SFT through its own fused LM head; variant B computes it with liger-kernel's fused linear
# cross-entropy (FLCE), whose step gradient lies 1.1% from the code's full-logits gradient, against 1.0 to 1.1%
# between 2 runs of one configuration, and whose rate the time estimate counts.
class FLCESFTTrainer(SFTTrainer):
    """
    SFT with the fused linear cross-entropy (FLCE) of liger-kernel, as variants
    A and B of docs/split-and-compute.md compute CollabLLM's SFT: the
    cross-entropy of the completion tokens from the last hidden states in
    chunks, without the full logits, summed and divided by the completion
    tokens of the update. TRL 1.x's own fused LM head, which SFTTrainer
    otherwise uses, has no measured deviation from the code.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        from liger_kernel.transformers import LigerFusedLinearCrossEntropyLoss
        self.flce = LigerFusedLinearCrossEntropyLoss(reduction="sum")

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        unwrapped = self.accelerator.unwrap_model(model)
        if model is not unwrapped:
            raise NotImplementedError("the FLCE loss calls the backbone directly and runs in one process")
        lm = unwrapped.get_base_model() if isinstance(unwrapped, PeftModel) else unwrapped
        labels = inputs["labels"][:, 1:]
        kwargs = {k: v for k, v in inputs.items() if k != "labels"}
        with self.accelerator.autocast():
            h = lm.model(**kwargs, use_cache=False).last_hidden_state[:, :-1]
            loss = self.flce(lm.lm_head.weight, h.reshape(-1, h.shape[-1]), labels.reshape(-1))
        loss = loss / (num_items_in_batch if num_items_in_batch is not None else (labels != -100).sum())
        return (loss, {}) if return_outputs else loss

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

    # Variant B on Qwen3.5-4B: the split file, the dtype, gradient checkpointing (off in
    # variant B's SFT), the seed, and a step limit for checks.
    add_run_args(p)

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
    device: str = "cuda",
    is_eval: bool = False,
    dtype: str = "bfloat16",
) -> Tuple[torch.nn.Module, AutoTokenizer]:
    """
    Variant B on Qwen3.5-4B: TRL 1.19 adds the new adapter itself.
    The base model, or a saved adapter on its base. A new adapter is not added
    here: TRL 1.x adds it from `peft_config` and refuses a PeftModel with one.
    """
    try:
        pc = PeftConfig.from_pretrained(model_name)
    except Exception:
        pc = None
    if pc is not None:
        base = AutoModelForCausalLM.from_pretrained(
            pc.base_model_name_or_path,
            device_map={"": device},
            quantization_config=bnb_cfg,
            trust_remote_code=True,
            dtype=torch_dtype(dtype),
        )
        model = PeftModel.from_pretrained(base, model_name, is_trainable=not is_eval)
        tok = AutoTokenizer.from_pretrained(pc.base_model_name_or_path, trust_remote_code=True)
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            device_map={"": device},
            quantization_config=bnb_cfg,
            trust_remote_code=True,
            dtype=torch_dtype(dtype),
        )
        tok = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)

    tok.padding_side, tok.pad_token = ("left" if is_eval else "right"), tok.eos_token
    return model, tok

# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> None:
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    # Variant B on Qwen3.5-4B: a plain `python -m` run on one GPU; torchrun runs still work.
    world_size = init_distributed()

    # Dataset
    mds, eval_ratio = load_multiturn(args)
    ds = mds.to_sft_dataset(eval_ratio=eval_ratio,
                            lower_bound_metric=args.lower_bound_metric,
                            lower_bound=args.lower_bound)
    has_eval = len(ds["eval"]) > 0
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
        device=args.device,
        is_eval=False,
        dtype=args.dtype,
    )
    if isinstance(model, PeftModel):
        lora_cfg = None  # continue training the loaded adapter

    # DeepSpeed zero
    ds_cfg = deepspeed_config(args, world_size, overlap_comm=False)

    # Variant B on Qwen3.5-4B: Qwen3.5 needs transformers 5, with which TRL 1.19 runs.
    # Trainer config. Ported to transformers 5 and TRL 1.x: warmup_ratio is a
    # fraction in warmup_steps, group_by_length a sampling strategy, and
    # max_seq_length is max_length. TRL 1.x computes the loss from chunks of
    # the hidden states, without the full logits.
    train_cfg = SFTConfig(
        output_dir=args.output_dir,
        logging_steps=args.logging_steps,
        warmup_steps=args.warmup_ratio,
        optim="adamw_torch",
        report_to="wandb" if args.wandb_project else "none",
        do_eval=has_eval,
        eval_steps=args.eval_steps,
        save_strategy="epoch",
        eval_strategy="steps" if has_eval else "no",
        train_sampling_strategy="group_by_length",
        gradient_checkpointing=bool(args.gradient_checkpointing),
        lr_scheduler_type="cosine",
        metric_for_best_model="eval_loss" if has_eval else None,
        learning_rate=args.learning_rate,
        num_train_epochs=args.num_train_epochs,
        save_total_limit=args.save_total_limit,
        save_only_model=args.save_only_model,
        max_length=args.max_seq_length,
        gradient_checkpointing_kwargs={'use_reentrant': False},
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        run_name=args.output_dir,
        deepspeed=ds_cfg,
        seed=args.seed,
        max_steps=args.max_steps,
        fp16=not torch.cuda.is_bf16_supported(), 
        bf16=torch.cuda.is_bf16_supported(),  
    )

    # W&B
    if args.wandb_project and os.environ.get("LOCAL_RANK", "0") == "0":
        import wandb
        wandb.init(
            project=args.wandb_project,
            entity=args.wandb_entity,
            name=args.output_dir.replace("/", "_"),
            config=train_cfg.to_dict(),
            save_code=True,
            job_type="train",
        )
    
    # Variant B on Qwen3.5-4B: FLCE in place of TRL's fused LM head (FLCESFTTrainer).
    trainer = FLCESFTTrainer(
        model=model,
        train_dataset=ds["train"],
        eval_dataset=ds["eval"] if has_eval else None,
        processing_class=tok,
        peft_config=lora_cfg,
        args=train_cfg,
    )
    trainable = sum(p.numel() for p in trainer.model.parameters() if p.requires_grad)
    total     = sum(p.numel() for p in trainer.model.parameters())
    print(f"Trainable params: {trainable:,}/{total:,} ({trainable/total:.2%})")
    trainer.train(resume_from_checkpoint=args.resume_ckpt_dir)

    trainer.save_model(args.output_dir)
    tok.save_pretrained(args.output_dir)

    if args.push_to_hub and args.hf_org:
        repo = f"sft-{args.dataset_repo.replace('/', '_')}"
        trainer.model.push_to_hub(f"{args.hf_org}/{repo}", private=True)
        tok.push_to_hub(f"{args.hf_org}/{repo}", private=True)

    if args.wandb_project:
        import wandb
        wandb.finish()

if __name__ == "__main__":

    main()
