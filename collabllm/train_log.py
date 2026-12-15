"""
collabllm.train_log
~~~~~~~~~~~~~~~~~~~
Writes every log of the trainer to a local JSONL file.

docs/reproduction.md (envsynth-interactive-agents, experiments/clarification/
underspecified-multi-turn-task), CollabLLM: SFT, trace_logging, to_be:
"Training: loss, learning rate and gradient norm per step to a local JSONL";
CollabLLM: offline DPO, from SFT: "loss, chosen and rejected rewards, margin and
pair accuracy per step". The code as is logs only to wandb, and the DPO script
needs a wandb login. With logging_steps 1, each update writes one line with
the step, the epoch and every value that the trainer logs.
"""

from __future__ import annotations

import json
import os
import time

from transformers import TrainerCallback


class JsonlLogCallback(TrainerCallback):
    def __init__(self, path: str):
        self.path = path
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not state.is_world_process_zero or not logs:
            return
        line = {"step": state.global_step, "epoch": state.epoch, "time": round(time.time(), 1), **logs}
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(line, default=float) + "\n")
