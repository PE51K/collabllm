"""
collabllm.datasets.task_split
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
The agreed split of the 3 chat benchmarks, pinned in a JSON file of task ids.

docs/reproduction.md (envsynth-interactive-agents, experiments/clarification/
underspecified-multi-turn-task), CollabLLM: SFT, split, to_be: "Validation:
50 tasks per benchmark, held out by task (seed 42). Test: branch main's split
minus every -large task, which leaves 500 problems, 121 coding tasks and 171
articles". The code as is samples 10% of the release rows, so one task can
land in training and validation, and tests on tasks that the -large releases
train on.

A task id is the first 16 hex digits of the SHA-256 of the task's key text:
the single-turn prompt on math-hard and bigcodebench, and the article
(single_turn_completion) on medium, whose prompts can repeat a title. The file
is written by reproduction/splits/make_splits.py of envsynth-interactive-agents:

    {"<benchmark>": {"task_key": "...", "release": "<HF repo>",
                     "train": [ids], "validation": [ids], "test": [ids]}, ...}
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from typing import Any, Dict, List, Set

from datasets import Dataset, load_dataset


def task_id(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def load_split(split_file: str, benchmark: str) -> Dict[str, Any]:
    with open(split_file, encoding="utf-8") as f:
        spec = json.load(f)
    if benchmark not in spec:
        raise KeyError(f"{benchmark} is not in {split_file}: {sorted(spec)}")
    return spec[benchmark]


def row_task_id(row: Dict[str, Any], task_key: str) -> str:
    return task_id(row[task_key])


def split_ids(split_file: str, benchmark: str, split: str) -> Set[str]:
    return set(load_split(split_file, benchmark)[split])


def release_rows(split_file: str, benchmark: str, split: str) -> List[Dict[str, Any]]:
    """The release rows of the tasks of one split, in the release's order."""
    spec = load_split(split_file, benchmark)
    ids = set(spec[split])
    rows = [dict(r) for r in load_dataset(spec["release"], split="train")
            if row_task_id(r, spec["task_key"]) in ids]
    found = {row_task_id(r, spec["task_key"]) for r in rows}
    if found != ids:
        raise ValueError(f"{benchmark} {split}: {len(ids - found)} tasks of the split have no release row")
    return rows


def validation_tasks(split_file: str, benchmark: str) -> Dataset:
    """One item per validation task, in the fields of the test items: single_turn_prompt, single_turn_completion,
    single_turn_metadata, taken from the task's first release row."""
    seen, items = set(), []
    spec = load_split(split_file, benchmark)
    for r in release_rows(split_file, benchmark, "validation"):
        tid = row_task_id(r, spec["task_key"])
        if tid in seen:
            continue
        seen.add(tid)
        items.append({"single_turn_prompt": r["single_turn_prompt"],
                      "single_turn_completion": r["single_turn_completion"],
                      "single_turn_metadata": r["single_turn_metadata"]})
    return Dataset.from_list(items)


def test_tasks(split_file: str, benchmark: str, testset: Dataset) -> Dataset:
    """The items of the code's test split that the split's test list names, in the code's order; an id that the list
    holds twice keeps 2 items."""
    spec = load_split(split_file, benchmark)
    left = Counter(spec["test"])
    keep = []
    for i, r in enumerate(testset):
        tid = row_task_id(r, spec["task_key"])
        if left[tid] > 0:
            left[tid] -= 1
            keep.append(i)
    if len(keep) != len(spec["test"]):
        raise ValueError(f"{benchmark} test: {len(keep)} items match the {len(spec['test'])} ids of the split")
    return testset.select(keep)
