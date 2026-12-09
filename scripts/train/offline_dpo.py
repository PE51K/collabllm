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

From an SFT adapter on one GPU, on the training tasks of a split file (collabllm/datasets/split.py):
-------
python -m scripts.train.offline_dpo \
    --dataset_repo collabllm/collabllm-multiturn-math-hard-large \
    --split_file splits.json --benchmark math-hard --split_name train \
    --model_name outputs/sft/math-hard \
    --output_dir outputs/offline_dpo/math-hard \
    --per_device_train_batch_size 4 \
    --gradient_accumulation_steps 16 \
    --num_train_epochs 8 \
    --learning_rate 5e-6 \
    --chat_template_kwargs '{"enable_thinking": false}' \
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
import torch.nn.functional as F
from trl import DPOConfig, DPOTrainer
from trl.trainer.utils import use_adapter

# Variant B on Qwen3.5-4B: one GPU without torchrun, the task split of the group, and wandb
# imported only when --wandb_project asks for it, since the group's environment has none.
from scripts.train.common import add_run_args, deepspeed_config, init_distributed, load_multiturn, torch_dtype


# Variant B on Qwen3.5-4B: variant B keeps the code's DPO computation, which TRL 0.18.1 ran, but
# TRL 0.18.1 fails to import with transformers 5.22, which Qwen3.5 needs; TRL 1.19 runs the trainer, and this class
# restores 0.18.1's loss.
class TRL018DPOTrainer(DPOTrainer):
    """
    TRL 1.x's DPOTrainer with the sigmoid loss computed as TRL 0.18.1, which
    CollabLLM's code ran, computes it: the log-probability of each completion
    from the full bf16 logits of the right-padded batch (the chosen sequences,
    then the rejected), log_softmax in bf16 row by row and the sum in bf16, for
    the policy and for the reference, the policy with its adapter off; the
    margin as (chosen - rejected) - (reference chosen - reference rejected) in
    bf16. TRL 1.x computes the log-probabilities in fp32 tiles and subtracts in
    another order, which moves a bf16 margin by up to several nats. The logits
    come from the backbone and the LM head, since the forward that accelerate
    wraps for mixed precision returns them in fp32, and log_softmax runs
    outside autocast, which would compute it in fp32.
    """

    def _completion_logps(self, lm, inputs):
        ids = inputs["input_ids"]
        with self.accelerator.autocast():
            h = lm.model(input_ids=ids, attention_mask=inputs["attention_mask"], use_cache=False).last_hidden_state
            logits = lm.lm_head(h)
        labels = torch.roll(ids, shifts=-1, dims=1)
        loss_mask = torch.roll(inputs["completion_mask"], shifts=-1, dims=1).bool()
        labels = labels.masked_fill(~loss_mask, 0)
        with torch.autocast(device_type=logits.device.type, enabled=False):
            per_token = torch.stack([F.log_softmax(row, dim=-1).gather(-1, lab.unsqueeze(-1)).squeeze(-1)
                                     for row, lab in zip(logits, labels)])
            per_token = torch.roll(per_token.masked_fill(~loss_mask, 0), shifts=1, dims=1)
            return per_token.sum(-1).chunk(2)

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        mode = "train" if self.model.training else "eval"
        unwrapped = self.accelerator.unwrap_model(self.model)
        if model is not unwrapped:
            raise NotImplementedError("the loss calls the backbone directly and runs in one process")
        if not isinstance(unwrapped, PeftModel) or self.ref_model is not None:
            raise NotImplementedError("the reference is the policy with its adapter off, as in CollabLLM's offline DPO")
        lm = unwrapped.get_base_model()
        chosen, rejected = self._completion_logps(lm, inputs)
        with torch.no_grad(), use_adapter(unwrapped, adapter_name="ref" if "ref" in unwrapped.peft_config else None):
            ref_chosen, ref_rejected = self._completion_logps(lm, inputs)
        with torch.autocast(device_type=chosen.device.type, enabled=False):
            logits = (chosen - rejected) - (ref_chosen - ref_rejected)
            losses = (-F.logsigmoid(self.beta * logits) * (1 - self.label_smoothing)
                      - F.logsigmoid(-self.beta * logits) * self.label_smoothing)
            chosen_rewards = self.beta * (chosen - ref_chosen).detach()
            rejected_rewards = self.beta * (rejected - ref_rejected).detach()
            loss = losses.mean()
        for key, value in (("rewards/chosen", chosen_rewards), ("rewards/rejected", rejected_rewards),
                           ("rewards/accuracies", (chosen_rewards > rejected_rewards).float()),
                           ("rewards/margins", chosen_rewards - rejected_rewards),
                           ("logps/chosen", chosen.detach()), ("logps/rejected", rejected.detach())):
            self._metrics[mode][key].append(self.accelerator.gather(value).float().mean().item())
        return (loss, {}) if return_outputs else loss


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

    # Precision / hardware
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--use_lora", action="store_true", default=False)
    p.add_argument("--use_4bit", action="store_true", default=False)

    # Tracking
    p.add_argument("--wandb_project", type=str)
    p.add_argument("--wandb_entity",  type=str)
    p.add_argument("--push_to_hub",   action="store_true")
    p.add_argument("--hf_org",        type=str)

    # Variant B on Qwen3.5-4B: the split file, the dtype, gradient checkpointing, the seed,
    # and a step limit for checks; the merge of the SFT adapter that TRL 0.18.1 did inside the trainer; Qwen3.5's
    # thinking switch in the chat template.
    add_run_args(p)
    p.add_argument("--merge_dtype", type=str, default="float32",
                   help="dtype in which an SFT adapter given as --model_name is merged into its base")
    p.add_argument("--merged_dir", type=str, default=None,
                   help="where to save the merged weights; default <output_dir>/merged-base")
    p.add_argument("--chat_template_kwargs", type=json.loads, default={},
                   help='JSON of chat-template options, e.g. {"enable_thinking": false} for Qwen3.5')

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
    merge_dtype: str = "float32",
    merged_dir: Optional[str] = None,
) -> Tuple[torch.nn.Module, AutoTokenizer]:
    """
    Variant B on Qwen3.5-4B: TRL 1.19 does not merge the SFT adapter as the code's TRL 0.18.1 did.
    The base model, or a saved adapter merged into its base. TRL 0.18.1 merged
    a PeftModel passed with a peft_config and trained a new adapter against the
    merged weights; TRL 1.x refuses that pair, so the merge happens here, in
    `merge_dtype`, and the merged weights are rounded once to `dtype`.
    With `merged_dir`, the merged weights are saved there and become the base
    that the new adapter's config names, so vLLM serves the adapter on them.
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
            dtype=torch_dtype(merge_dtype),
        )
        model = PeftModel.from_pretrained(base, model_name).merge_and_unload()
        if dtype != merge_dtype:
            model = model.to(dtype=torch_dtype(dtype))
        tok = AutoTokenizer.from_pretrained(pc.base_model_name_or_path, trust_remote_code=True)
        if merged_dir and int(os.environ.get("LOCAL_RANK", "0")) == 0:
            model.save_pretrained(merged_dir)
            tok.save_pretrained(merged_dir)
        if merged_dir:
            # PEFT writes this path as base_model_name_or_path of the new adapter
            model.name_or_path = model.config._name_or_path = os.path.abspath(merged_dir)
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
    
    print(model.device)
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
    ds = mds.to_dpo_dataset(eval_ratio=eval_ratio, minimum_gap=args.minimum_gap)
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
        merge_dtype=args.merge_dtype,
        merged_dir=args.merged_dir or os.path.join(args.output_dir, "merged-base"),
    )
    if lora_cfg is not None:
        print(f"New adapter: {lora_cfg.r=}, {lora_cfg.lora_alpha=}, {lora_cfg.target_modules=}")

    # DeepSpeed zero
    ds_cfg = deepspeed_config(args, world_size, overlap_comm=True)

    # Variant B on Qwen3.5-4B: Qwen3.5 needs transformers 5, with which TRL 1.19 runs.
    # Trainer config. Ported to transformers 5 and TRL 1.x: warmup_ratio is a
    # fraction in warmup_steps, and max_prompt_length is gone. TRL 0.18.1
    # first kept the last max_prompt_length tokens of the prompt and then the
    # last max_length tokens of prompt + completion ("keep_end", its default);
    # with max_length <= max_prompt_length the second cut alone gives the same
    # sequence, which "keep_end" does here.
    if args.max_new_tokens > args.max_prompt_length:
        raise ValueError("--max_new_tokens (DPO max_length) above --max_prompt_length is not ported")
    train_args = DPOConfig(
        beta=0.1,
        loss_type=["sigmoid"],
        max_grad_norm=1.0,
        optim="adamw_torch",
        report_to="wandb" if args.wandb_project else "none",
        do_eval=has_eval,
        eval_steps=args.eval_steps, 
        save_strategy='epoch',
        eval_strategy="steps" if has_eval else "no",
        gradient_checkpointing=bool(args.gradient_checkpointing),
        lr_scheduler_type="cosine",
        metric_for_best_model="eval_loss" if has_eval else None,
        warmup_steps=args.warmup_ratio,
        learning_rate=args.learning_rate,
        logging_steps=args.logging_steps,
        num_train_epochs=args.num_train_epochs,
        save_total_limit=args.save_total_limit,
        save_only_model=args.save_only_model,
        gradient_checkpointing_kwargs={'use_reentrant': False},
        max_length=args.max_new_tokens, 
        truncation_mode="keep_end",
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        run_name=args.output_dir,
        output_dir=args.output_dir,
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
            config=train_args.to_dict(),
            save_code=True,
            job_type="train",
        )
    
    # Variant B on Qwen3.5-4B: the code's double EOS and Qwen3.5's thinking switch.
    # TRL 0.18.1 appended an EOS token to the completion that `process` already
    # ends with EOS, so the code trained on 2; TRL 1.x adds none to a completion
    # that ends with it, and `process` writes both.
    def process(row):
        reference = tok.apply_chat_template(row["prompt"] + [{'role': 'assistant', 'content': row["chosen"]}],
                                            tokenize=False, **args.chat_template_kwargs)
        row["prompt"] = tok.apply_chat_template(row["prompt"], tokenize=False, add_generation_prompt=True,
                                                **args.chat_template_kwargs)
        row["chosen"] = row["chosen"].strip() + tok.eos_token
        row["rejected"] = row["rejected"].strip() +  tok.eos_token
        # Templates such as Qwen's end a turn with EOS and a newline
        assert reference.startswith(row["prompt"] + row["chosen"])
        row["chosen"] += tok.eos_token
        row["rejected"] += tok.eos_token
        return row

    ds["train"] = ds["train"].map(process, load_from_cache_file=False)
    if has_eval:
        ds["eval"] = ds["eval"].map(process, load_from_cache_file=False)

    # Variant B on Qwen3.5-4B: TRL 0.18.1's loss on TRL 1.19 (TRL018DPOTrainer).
    trainer = TRL018DPOTrainer(
        model=model,
        train_dataset=ds["train"],
        eval_dataset=ds["eval"] if has_eval else None,
        processing_class=tok,
        peft_config=lora_cfg,
        args=train_args,
    )
    trainable = sum(p.numel() for p in trainer.model.parameters() if p.requires_grad)
    total     = sum(p.numel() for p in trainer.model.parameters())
    print(f"Trainable params: {trainable:,}/{total:,} ({trainable/total:.2%})")
    trainer.train(resume_from_checkpoint=args.resume_ckpt_dir)

    trainer.save_model(args.output_dir)
    tok.save_pretrained(args.output_dir)

    if args.push_to_hub and args.hf_org:
        repo = f"offline_dpo-{args.dataset_repo.replace('/', '_')}"
        trainer.model.push_to_hub(f"{args.hf_org}/{repo}", private=True)
        tok.push_to_hub(f"{args.hf_org}/{repo}", private=True)

    if args.wandb_project:
        import wandb
        wandb.finish()

if __name__ == "__main__":
    main()