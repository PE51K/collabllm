"""
collabllm.dpo_trl0181
~~~~~~~~~~~~~~~~~~~~~
TRL 0.18.1's DPO computation on transformers 5.

docs/reproduction.md (envsynth-interactive-agents, experiments/clarification/
underspecified-multi-turn-task), CollabLLM: offline DPO, from SFT,
training_framework, to_be: "TRL 0.18.1's DPO computation ported to
transformers 5.22.2, no DeepSpeed". TRL 0.18.1 fails to import with
transformers 5.22.2, and TRL 1.19's DPOTrainer computes the log-probabilities
with a Triton kernel of its own, so the parts of trl/trainer/dpo_trainer.py
and trl/trainer/utils.py (v0.18.1) that offline_dpo.py uses are copied here
for the settings it passes: sigmoid loss, beta 0.1, no label smoothing,
reference-free off, the reference model being the policy with its adapter
disabled (ref_model None and a PeftModel), max_length with truncation
keep_end, max_prompt_length, no max_completion_length, padding-free off,
dropout disabled, no precomputed reference log-probabilities.

Each function names its source in TRL 0.18.1. The branches that these
settings never reach (encoder-decoder models, images, padding-free batches,
RPO, WPO, LD-DPO, the other loss types) are left out.
"""

from __future__ import annotations

from collections import defaultdict
from contextlib import contextmanager
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import Trainer


# --------------------------------------------------------------------------- #
# trl/trainer/utils.py, v0.18.1                                               #
# --------------------------------------------------------------------------- #
def pad(tensors: List[torch.Tensor], padding_value: int = 0, padding_side: str = "right") -> torch.Tensor:
    """trl.trainer.utils.pad, without pad_to_multiple_of."""
    output_shape = np.max([t.shape for t in tensors], 0).tolist()
    output = torch.full((len(tensors), *output_shape), padding_value, dtype=tensors[0].dtype,
                        device=tensors[0].device)
    for i, t in enumerate(tensors):
        if padding_side == "left":
            seq_start = output_shape[0] - t.shape[0]
        elif padding_side == "right":
            seq_start = 0
        else:
            raise ValueError("padding_side must be 'left' or 'right'")
        seq_slice = slice(seq_start, seq_start + t.shape[0])
        slices = (seq_slice,) + tuple(slice(0, s) for s in t.shape[1:])
        output[i][slices] = t
    return output


def pad_to_length(tensor: torch.Tensor, length: int, pad_value, dim: int = -1) -> torch.Tensor:
    """trl.trainer.utils.pad_to_length."""
    if tensor.size(dim) >= length:
        return tensor
    pad_size = list(tensor.shape)
    pad_size[dim] = length - tensor.size(dim)
    return torch.cat([tensor, pad_value * torch.ones(*pad_size, dtype=tensor.dtype, device=tensor.device)], dim=dim)


def flush_left(mask: torch.Tensor, *tensors: torch.Tensor):
    """trl.trainer.utils.flush_left."""
    _, M = mask.shape
    mask_copy = mask.clone()
    tensors = [t.clone() for t in tensors]
    first_non_zero = mask_copy.argmax(dim=1)
    pos = torch.arange(M, device=mask_copy.device).unsqueeze(0)
    idx_roll = (pos + first_non_zero.unsqueeze(1)) % M
    mask_roll = mask_copy.gather(1, idx_roll)
    rolled_tensors = [t.gather(1, idx_roll) for t in tensors]
    col_sums = mask_roll.sum(dim=0)
    empty_cols = col_sums == 0
    first_empty_col = int(empty_cols.to(torch.int8).argmax()) if empty_cols.any() else M
    flushed_mask = mask_roll[:, :first_empty_col]
    flushed_tensors = [t[:, :first_empty_col] for t in rolled_tensors]
    if not flushed_tensors:
        return flushed_mask
    return flushed_mask, *flushed_tensors


def flush_right(mask: torch.Tensor, *tensors: torch.Tensor):
    """trl.trainer.utils.flush_right."""
    _, M = mask.shape
    mask_copy = mask.clone()
    tensors = [t.clone() for t in tensors]
    flipped_mask = torch.fliplr(mask_copy)
    first_non_zero = flipped_mask.argmax(dim=1)
    pos = torch.arange(M, device=mask_copy.device).unsqueeze(0)
    idx_roll = (pos - first_non_zero.unsqueeze(1)) % M
    mask_roll = mask_copy.gather(1, idx_roll)
    rolled_tensors = [t.gather(1, idx_roll) for t in tensors]
    col_sums = mask_roll.sum(dim=0)
    non_empty_cols = col_sums != 0
    first_non_empty_col = int(non_empty_cols.to(torch.int8).argmax()) if non_empty_cols.any() else M
    flushed_mask = mask_roll[:, first_non_empty_col:]
    flushed_tensors = [t[:, first_non_empty_col:] for t in rolled_tensors]
    if not flushed_tensors:
        return flushed_mask
    return flushed_mask, *flushed_tensors


def selective_log_softmax(logits: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    """trl.trainer.utils.selective_log_softmax: a per-row log_softmax for bf16 logits."""
    if logits.dtype in [torch.float32, torch.float64]:
        selected_logits = torch.gather(logits, dim=-1, index=index.unsqueeze(-1)).squeeze(-1)
        logsumexp_values = torch.stack([torch.logsumexp(lg, dim=-1) for lg in logits])
        return selected_logits - logsumexp_values
    per_token_logps = []
    for row_logits, row_labels in zip(logits, index):
        row_logps = F.log_softmax(row_logits, dim=-1)
        per_token_logps.append(row_logps.gather(dim=-1, index=row_labels.unsqueeze(-1)).squeeze(-1))
    return torch.stack(per_token_logps)


def disable_dropout_in_model(model: nn.Module) -> None:
    """trl.trainer.utils.disable_dropout_in_model (DPOConfig.disable_dropout defaults to True)."""
    for module in model.modules():
        if isinstance(module, nn.Dropout):
            module.p = 0


# --------------------------------------------------------------------------- #
# trl/trainer/dpo_trainer.py, v0.18.1                                         #
# --------------------------------------------------------------------------- #
def tokenize_row(features: Dict[str, str], tokenizer, max_prompt_length: Optional[int],
                 max_completion_length: Optional[int]) -> Dict[str, List[int]]:
    """DPOTrainer.tokenize_row with add_special_tokens False (a decoder-only model): the completions get the eos token
    appended, the prompt keeps its last max_prompt_length tokens."""
    prompt_input_ids = tokenizer(features["prompt"], add_special_tokens=False)["input_ids"]
    chosen_input_ids = tokenizer(features["chosen"], add_special_tokens=False)["input_ids"]
    rejected_input_ids = tokenizer(features["rejected"], add_special_tokens=False)["input_ids"]
    chosen_input_ids = chosen_input_ids + [tokenizer.eos_token_id]
    rejected_input_ids = rejected_input_ids + [tokenizer.eos_token_id]
    if max_prompt_length is not None:
        prompt_input_ids = prompt_input_ids[-max_prompt_length:]
    if max_completion_length is not None:
        chosen_input_ids = chosen_input_ids[:max_completion_length]
        rejected_input_ids = rejected_input_ids[:max_completion_length]
    return {"prompt_input_ids": prompt_input_ids, "chosen_input_ids": chosen_input_ids,
            "rejected_input_ids": rejected_input_ids}


class DataCollatorForPreference:
    """trl.trainer.dpo_trainer.DataCollatorForPreference: the prompt padded on the left, the completions on the
    right."""

    def __init__(self, pad_token_id: int):
        self.pad_token_id = pad_token_id

    def __call__(self, examples: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        prompt_input_ids = [torch.tensor(e["prompt_input_ids"]) for e in examples]
        prompt_attention_mask = [torch.ones_like(x) for x in prompt_input_ids]
        chosen_input_ids = [torch.tensor(e["chosen_input_ids"]) for e in examples]
        chosen_attention_mask = [torch.ones_like(x) for x in chosen_input_ids]
        rejected_input_ids = [torch.tensor(e["rejected_input_ids"]) for e in examples]
        rejected_attention_mask = [torch.ones_like(x) for x in rejected_input_ids]
        return {
            "prompt_input_ids": pad(prompt_input_ids, padding_value=self.pad_token_id, padding_side="left"),
            "prompt_attention_mask": pad(prompt_attention_mask, padding_value=0, padding_side="left"),
            "chosen_input_ids": pad(chosen_input_ids, padding_value=self.pad_token_id),
            "chosen_attention_mask": pad(chosen_attention_mask, padding_value=0),
            "rejected_input_ids": pad(rejected_input_ids, padding_value=self.pad_token_id),
            "rejected_attention_mask": pad(rejected_attention_mask, padding_value=0),
        }


class DPOTrainer0181(Trainer):
    """The training step of TRL 0.18.1's DPOTrainer for offline_dpo.py's settings, on transformers' Trainer.

    The model is a PeftModel; its adapter is disabled for the reference pass, which runs every step under no_grad.
    The loss of a micro-batch is the mean of its pairs' losses, and the Trainer divides it by the accumulation steps,
    as in TRL 0.18.1, which leaves num_items_in_batch unused.
    """

    def __init__(self, *, model, args, train_dataset, processing_class, beta: float = 0.1,
                 max_length: Optional[int] = None, max_prompt_length: Optional[int] = None,
                 truncation_mode: str = "keep_end", label_pad_token_id: int = -100, callbacks=None):
        self.beta = beta
        self.max_length = max_length
        self.max_prompt_length = max_prompt_length
        self.truncation_mode = truncation_mode
        self.label_pad_token_id = label_pad_token_id
        self.padding_value = processing_class.pad_token_id
        disable_dropout_in_model(model)

        columns = train_dataset.column_names
        train_dataset = train_dataset.map(
            tokenize_row, remove_columns=columns, load_from_cache_file=False,
            fn_kwargs={"tokenizer": processing_class, "max_prompt_length": max_prompt_length,
                       "max_completion_length": None},
            desc="Tokenizing train dataset",
        )
        args.remove_unused_columns = False
        super().__init__(model=model, args=args, train_dataset=train_dataset,
                         data_collator=DataCollatorForPreference(self.padding_value),
                         processing_class=processing_class, callbacks=callbacks)
        self.model_accepts_loss_kwargs = False
        self._stored_metrics = defaultdict(lambda: defaultdict(list))

    # DPOTrainer.null_ref_context with ref_adapter_name None
    @contextmanager
    def null_ref_context(self):
        with self.accelerator.unwrap_model(self.model).disable_adapter():
            yield

    # DPOTrainer.compute_ref_log_probs
    def compute_ref_log_probs(self, batch):
        with torch.no_grad(), self.null_ref_context():
            out = self.concatenated_forward(self.model, batch)
        return out["chosen_logps"], out["rejected_logps"]

    def _forward_bf16(self, model, **kwargs):
        """The model's forward under bf16 autocast, with bf16 logits. Under the code's DeepSpeed bf16 the logits stay in
        bf16, and selective_log_softmax takes its per-row bf16 path; accelerate's native bf16 wrapper would cast them to
        fp32, which adds 16 GB for 8 sequences of 2,048 tokens and a 248,320-token vocabulary."""
        unwrapped = self.accelerator.unwrap_model(model)
        forward = getattr(unwrapped, "_original_forward", unwrapped.forward)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return forward(**kwargs)

    # DPOTrainer.concatenated_inputs
    @staticmethod
    def concatenated_inputs(batch, padding_value: int):
        output = {
            "prompt_input_ids": torch.cat([batch["prompt_input_ids"], batch["prompt_input_ids"]], dim=0),
            "prompt_attention_mask": torch.cat([batch["prompt_attention_mask"], batch["prompt_attention_mask"]],
                                               dim=0),
        }
        max_completion_length = max(batch["chosen_input_ids"].shape[1], batch["rejected_input_ids"].shape[1])
        output["completion_input_ids"] = torch.cat((
            pad_to_length(batch["chosen_input_ids"], max_completion_length, pad_value=padding_value),
            pad_to_length(batch["rejected_input_ids"], max_completion_length, pad_value=padding_value),
        ))
        output["completion_attention_mask"] = torch.cat((
            pad_to_length(batch["chosen_attention_mask"], max_completion_length, pad_value=0),
            pad_to_length(batch["rejected_attention_mask"], max_completion_length, pad_value=0),
        ))
        return output

    # DPOTrainer.concatenated_forward, decoder-only and not padding-free
    def concatenated_forward(self, model, batch):
        num_examples = batch["prompt_input_ids"].shape[0]
        concatenated_batch = self.concatenated_inputs(batch, padding_value=self.padding_value)
        model_kwargs = {"use_cache": False}
        prompt_input_ids = concatenated_batch["prompt_input_ids"]
        prompt_attention_mask = concatenated_batch["prompt_attention_mask"]
        completion_input_ids = concatenated_batch["completion_input_ids"]
        completion_attention_mask = concatenated_batch["completion_attention_mask"]

        input_ids = torch.cat((prompt_input_ids, completion_input_ids), dim=1)
        attention_mask = torch.cat((prompt_attention_mask, completion_attention_mask), dim=1)
        loss_mask = torch.cat((torch.zeros_like(prompt_attention_mask), completion_attention_mask), dim=1)

        if self.max_length is not None and self.max_length < attention_mask.size(1):
            if self.truncation_mode == "keep_start":
                attention_mask, input_ids, loss_mask = flush_left(attention_mask, input_ids, loss_mask)
                attention_mask = attention_mask[:, : self.max_length]
                input_ids = input_ids[:, : self.max_length]
                loss_mask = loss_mask[:, : self.max_length]
            elif self.truncation_mode == "keep_end":
                attention_mask, input_ids, loss_mask = flush_right(attention_mask, input_ids, loss_mask)
                input_ids = input_ids[:, -self.max_length:]
                attention_mask = attention_mask[:, -self.max_length:]
                loss_mask = loss_mask[:, -self.max_length:]
                attention_mask, input_ids, loss_mask = flush_left(attention_mask, input_ids, loss_mask)
            else:
                raise ValueError(f"Unknown truncation mode: '{self.truncation_mode}'.")
        else:
            attention_mask, input_ids, loss_mask = flush_left(attention_mask, input_ids, loss_mask)

        model_kwargs["attention_mask"] = attention_mask
        outputs = self._forward_bf16(model, input_ids=input_ids, **model_kwargs)
        logits = outputs.logits

        labels = torch.roll(input_ids, shifts=-1, dims=1)
        loss_mask = torch.roll(loss_mask, shifts=-1, dims=1).bool()
        if logits.shape[:2] != labels.shape[:2]:
            logits = logits[:, -labels.shape[1]:]
        labels[~loss_mask] = 0
        per_token_logps = selective_log_softmax(logits, labels)
        per_token_logps[~loss_mask] = 0
        per_token_logps = torch.roll(per_token_logps, shifts=1, dims=1)
        all_logps = per_token_logps.sum(-1)

        return {
            "chosen_logps": all_logps[:num_examples],
            "rejected_logps": all_logps[num_examples:],
            "mean_chosen_logits": logits[:num_examples][loss_mask[:num_examples]].mean(),
            "mean_rejected_logits": logits[num_examples:][loss_mask[num_examples:]].mean(),
        }

    # DPOTrainer.dpo_loss, loss_type sigmoid, label_smoothing 0, f_divergence reverse_kl
    def dpo_loss(self, chosen_logps, rejected_logps, ref_chosen_logps, ref_rejected_logps):
        device = self.accelerator.device
        logratios = (chosen_logps - rejected_logps).to(device)
        ref_logratios = (ref_chosen_logps - ref_rejected_logps).to(device)
        logits = logratios - ref_logratios
        losses = -F.logsigmoid(self.beta * logits)
        chosen_rewards = self.beta * (chosen_logps.to(device) - ref_chosen_logps.to(device)).detach()
        rejected_rewards = self.beta * (rejected_logps.to(device) - ref_rejected_logps.to(device)).detach()
        return losses, chosen_rewards, rejected_rewards

    # DPOTrainer.get_batch_loss_metrics
    def get_batch_loss_metrics(self, model, batch, train_eval: str = "train"):
        metrics = {}
        model_output = self.concatenated_forward(model, batch)
        ref_chosen_logps, ref_rejected_logps = self.compute_ref_log_probs(batch)
        losses, chosen_rewards, rejected_rewards = self.dpo_loss(
            model_output["chosen_logps"], model_output["rejected_logps"], ref_chosen_logps, ref_rejected_logps)
        reward_accuracies = (chosen_rewards > rejected_rewards).float()
        prefix = "eval_" if train_eval == "eval" else ""
        gather = self.accelerator.gather_for_metrics
        metrics[f"{prefix}rewards/chosen"] = gather(chosen_rewards).mean().item()
        metrics[f"{prefix}rewards/rejected"] = gather(rejected_rewards).mean().item()
        metrics[f"{prefix}rewards/accuracies"] = gather(reward_accuracies).mean().item()
        metrics[f"{prefix}rewards/margins"] = gather(chosen_rewards - rejected_rewards).mean().item()
        metrics[f"{prefix}logps/chosen"] = gather(model_output["chosen_logps"]).detach().mean().item()
        metrics[f"{prefix}logps/rejected"] = gather(model_output["rejected_logps"]).detach().mean().item()
        metrics[f"{prefix}logits/chosen"] = gather(model_output["mean_chosen_logits"]).detach().mean().item()
        metrics[f"{prefix}logits/rejected"] = gather(model_output["mean_rejected_logits"]).detach().mean().item()
        return losses.mean(), metrics

    # DPOTrainer.compute_loss
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        loss, metrics = self.get_batch_loss_metrics(model, inputs, train_eval="train")
        loss = loss.to(self.args.device)
        for key, value in metrics.items():
            self._stored_metrics["train"][key].append(value)
        if return_outputs:
            return loss, metrics
        return loss

    # DPOTrainer.log
    def log(self, logs: Dict[str, float], start_time: Optional[float] = None) -> None:
        train_eval = "train" if "loss" in logs else "eval"
        for key, metrics in self._stored_metrics[train_eval].items():
            logs[key] = torch.tensor(metrics).mean().item()
        del self._stored_metrics[train_eval]
        return super().log(logs, start_time)
