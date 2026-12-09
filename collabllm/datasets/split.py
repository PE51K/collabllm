"""
collabllm.datasets.split
~~~~~~~~~~~~~~~~~~~~~~~~
Task-level splits pinned in a JSON file.

A task id is the first 16 hex digits of the SHA-256 of the task's key text:
the single-turn prompt, or a field such as `single_turn_completion` where
several tasks share a prompt, or a field of `single_turn_metadata` such as
Abg-CoQA's question `id` (the split file names the field per benchmark).

Split file format::

    {
      "<benchmark>": {
        "task_key": "single_turn_prompt",
        "train": ["<task id>", ...],
        "val":   ["<task id>", ...],
        "test":  ["<task id>", ...]
      },
      ...
    }

`<benchmark>` is a key of `examples.single_turn_ds.datasets_info`, such as
"math-hard". Ids keep the order in which the split lists its tasks.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Dict, List, Tuple


def task_id(text: str) -> str:
    """Stable id of a single-turn task from its key text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


# Variant B on Qwen3.5-4B: Abg-CoQA keys its questions by id, since 522 of its 1,055 test questions share
# CollabLLM's prompt with another question.
def key_text(row: Dict[str, Any], key: str) -> str:
    """The text that the id of a row's task hashes: a field of the row, or of its single_turn_metadata."""
    return row[key] if key in row else row["single_turn_metadata"][key]


def load_split(split_file: str, benchmark: str, split_name: str) -> Tuple[List[str], str]:
    """Return the task ids of one split of one benchmark, and the field they hash."""
    with open(split_file, encoding="utf-8") as f:
        spec = json.load(f)
    if benchmark not in spec:
        raise KeyError(f"Benchmark '{benchmark}' is not in {split_file}: {list(spec)}")
    entry = spec[benchmark]
    if split_name not in entry:
        raise KeyError(f"Split '{split_name}' is not in {split_file}[{benchmark}]: {list(entry)}")
    return list(entry[split_name]), entry.get("task_key", "single_turn_prompt")
