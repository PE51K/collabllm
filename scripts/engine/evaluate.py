#!/usr/bin/env python3
"""
Variant B on Qwen3.5-4B: inference.py starts one torchrun process per GPU,
loads the model with transformers beside vLLM, and simulates one conversation
at a time; the group has one A6000, and its time estimate counts assistant
turns that vLLM generates for many conversations at once. This script runs the
test of docs/evaluation-protocols.md in one process.

Multi-turn evaluation on one GPU, a single-process port of inference.py. vLLM
serves the evaluated model (a base model, or a LoRA adapter on its base), an
API model plays the user, and API judges score each conversation. The
conversations of --batch_size tasks run together, so every assistant turn of
a batch is one vLLM call; the judges score a batch while the next one runs.
The history keeps the text after the last </think> of an assistant message,
and eval_details.jsonl its whole output in "trace".

--single_call asks each task once, without a simulated user, as the Abg-CoQA
test does; the metric asks_question labels the response, and eval_results.json
adds macro accuracy and ambiguity F1 against Abg-CoQA's labels.

PIR's models run with PIR's system prompt (--system_prompt_file) in 2 modes:
self-play, in which the model writes its own <response> after each <asking>,
and --interactive_asking, in which the simulated user's model answers each
question with PIR's prompt (collabllm/asking.py). With --single_call,
--interactive_asking ends the response at its first </asking>.

Tasks: with --split_file, the tasks of --split_name (collabllm/datasets/split.py),
the test tasks from the dataset class of examples/single_turn_ds and the
others from the multi-turn release named in the split file; without it, the
test split of the dataset class. --eval_size keeps the first N.

Outputs in --output_dir:
  eval_details.jsonl       one line per task: task_id, metrics, errors,
                           messages; a rerun skips the tasks it holds
  eval_conversations.jsonl the conversations that a stop at the API limit
                           left unscored; a rerun scores them first
  eval_results.json        per metric the mean, its standard error, the number
                           of scored tasks and of tasks whose metric failed;
                           "complete"; the API calls and tokens by model; the
                           arguments

Variant B on Qwen3.5-4B: a 401 or a 402 from the API, or a 429 after the
retries of its caller, stops the run (collabllm/api_limit.py). The scored
tasks stay in eval_details.jsonl, the conversations simulated but not scored
go to eval_conversations.jsonl, eval_results.json gets "complete": false, and
the process exits with code 75. The same command, rerun after the limit
resets, scores the saved conversations and simulates the rest; the
conversations of the batch that the stop interrupted are simulated again.

Example: the CollabLLM offline DPO adapter of Qwen3.5-4B on the test tasks of MATH-Hard
-------
python -m scripts.engine.evaluate \\
    --dataset_name math-hard \\
    --split_file splits.json --split_name test \\
    --model_name outputs/offline_dpo/math-hard \\
    --output_dir outputs/offline_dpo/math-hard/eval-test \\
    --eval_metric_names accuracy interactivity token_amount num_turns \\
    --user_generation_kwargs '{"model": "openrouter/openai/gpt-4o-mini"}' \\
    --assistant_generation_kwargs '{"temperature": 0.8}' \\
    --eval_generation_kwargs '{"model": "openrouter/deepseek/deepseek-v4.1-flash-1017"}' \\
    --chat_template_kwargs '{"enable_thinking": false}' \\
    --vllm_kwargs '{"limit_mm_per_prompt": {"image": 0, "video": 0}}' \\
    --add_system_prompt

Abg-CoQA: --dataset_name abg-coqa --dataset_kwargs '{"root": "<the Abg-CoQA repository>"}'
--single_call --eval_metric_names asks_question, with the model of BigCodeBench-Chat.

PIR's Active SFT model in its interactive mode on MATH-Hard:
--model_name <checkpoint> --add_system_prompt --system_prompt_file <PIR's system prompt>
--interactive_asking --chat_template_kwargs '{"enable_thinking": true}'
--assistant_generation_kwargs '{"temperature": 0.6, "top_p": 0.95}' --max_new_tokens 4096
BigCodeBench's pass_rate runs its unit tests in BIGCODEBENCH_PYTHON when that is set
(examples/metrics/pass_rate.py).
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import os
import statistics
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Tuple

import litellm
from dotenv import load_dotenv

from collabllm.api_limit import EXIT_API_LIMIT, stops
from collabllm.datasets.multiturn import MultiturnDataset
from collabllm.datasets.split import key_text, load_split, task_id
from collabllm.prompts import SYSTEM_PROMPT
from collabllm.reward import _score_one_metric
from collabllm.simulation import ChatSessionSimulator
from collabllm.utils.template import strip_system_prompt
from examples.metrics import *  # noqa: F401,F403  registers the metrics
from examples.single_turn_ds import datasets_info

logger = logging.getLogger("scripts.engine.evaluate")
FIELDS = ("single_turn_prompt", "single_turn_completion", "single_turn_metadata")


def parse_args():
    p = argparse.ArgumentParser("Multi-turn evaluation on one GPU")

    # Tasks
    p.add_argument("--dataset_name", type=str, required=True, help="a key of examples/single_turn_ds")
    p.add_argument("--dataset_kwargs", type=json.loads, default={}, help="arguments of the dataset class")
    p.add_argument("--split_file", type=str, default=None)
    p.add_argument("--split_name", type=str, default="test")
    p.add_argument("--eval_size", type=int, default=-1, help="keep the first N tasks; -1 keeps all")

    # Evaluated model
    p.add_argument("--model_name", type=str, required=True, help="a base model, or a folder with adapter_config.json")
    p.add_argument("--assistant_generation_kwargs", type=json.loads, default={})
    p.add_argument("--max_new_tokens", type=int, default=2048, help="max_tokens per turn, unless the kwargs above set it")
    p.add_argument("--max_model_len", type=int, default=16384,
                   help="context of vLLM; a conversation ends when its next prompt fills it")
    p.add_argument("--chat_template_kwargs", type=json.loads, default={})
    p.add_argument("--vllm_kwargs", type=json.loads, default={}, help="extra arguments of vllm.LLM")
    p.add_argument("--gpu_memory_utilization", type=float, default=0.85)
    p.add_argument("--add_system_prompt", action="store_true", default=False)
    p.add_argument("--system_prompt_file", type=str, default=None,
                   help="the system prompt of --add_system_prompt in place of CollabLLM's")
    p.add_argument("--seed", type=int, default=42)

    # Simulation and judges
    p.add_argument("--max_turns", type=int, default=14, help="messages of user and assistant per conversation")
    p.add_argument("--single_call", action="store_true", default=False,
                   help="one response to the single-turn prompt, without a simulated user")
    p.add_argument("--interactive_asking", action="store_true", default=False,
                   help="PIR's interactive mode: the user's model answers each <asking> question")
    p.add_argument("--max_asking", type=int, default=5, help="<asking> questions per assistant turn")
    p.add_argument("--user_generation_kwargs", type=json.loads, default={})
    p.add_argument("--eval_metric_names", nargs="+", required=True)
    p.add_argument("--eval_generation_kwargs", type=json.loads, default={})
    p.add_argument("--batch_size", type=int, default=128, help="conversations simulated together")
    p.add_argument("--max_user_workers", type=int, default=32)
    p.add_argument("--max_metric_workers", type=int, default=32)

    p.add_argument("--output_dir", type=str, required=True)
    return p.parse_args()


# --------------------------------------------------------------------------- #
# Tasks, model, API usage                                                     #
# --------------------------------------------------------------------------- #
def load_items(args) -> List[Dict[str, Any]]:
    """The single-turn items to evaluate: task_id and the 3 single-turn fields."""
    dataset_class = datasets_info[args.dataset_name]["class"]
    if args.split_file:
        ids, key = load_split(args.split_file, args.dataset_name, args.split_name)
        if args.split_name == "test":
            rows = dataset_class(**args.dataset_kwargs).to_hf_dataset()["test"]
            by_id: Dict[str, Dict[str, Any]] = {}
            for r in rows:
                by_id.setdefault(task_id(key_text(r, key)), r)
            missing = [t for t in ids if t not in by_id]
            if missing:
                raise ValueError(f"{len(missing)} test task ids are not in the test split, e.g. {missing[:3]}")
            items = [{"task_id": t, **{f: by_id[t][f] for f in FIELDS}} for t in ids]
        else:
            with open(args.split_file, encoding="utf-8") as f:
                release = json.load(f)[args.dataset_name]["release"]
            items = MultiturnDataset(release).task_items(ids, task_key=key)
    else:
        rows = dataset_class(**args.dataset_kwargs).to_hf_dataset()["test"]
        items = [{"task_id": task_id(r["single_turn_prompt"]), **{f: r[f] for f in FIELDS}} for r in rows]
    return items[: args.eval_size] if args.eval_size > 0 else items


def load_llm(args) -> Tuple[Any, Optional[str]]:
    """vLLM engine of the base model, and the adapter folder when --model_name holds one."""
    from vllm import LLM

    cfg_path = os.path.join(args.model_name, "adapter_config.json")
    if os.path.isfile(cfg_path):
        with open(cfg_path, encoding="utf-8") as f:
            cfg = json.load(f)
        base, lora_path = cfg["base_model_name_or_path"], args.model_name
        lora_kwargs = {"enable_lora": True, "max_lora_rank": cfg["r"]}
    else:
        base, lora_path, lora_kwargs = args.model_name, None, {}
    llm = LLM(
        model=base,
        dtype="bfloat16",
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        seed=args.seed,
        **lora_kwargs,
        **args.vllm_kwargs,
    )
    return llm, lora_path


class ApiUsage:
    """Calls and tokens of litellm.completion by model, counted in every module that calls it."""

    def __init__(self, previous: Optional[Dict[str, Dict[str, int]]] = None):
        self.lock = threading.Lock()
        self.by_model: Dict[str, Dict[str, int]] = {m: dict(v) for m, v in (previous or {}).items()}
        inner = litellm.completion

        def completion(*a, **kw):
            resp = inner(*a, **kw)
            usage = getattr(resp, "usage", None)
            if usage is not None:
                details = getattr(usage, "prompt_tokens_details", None)
                cached = getattr(details, "cached_tokens", 0) if details is not None else 0
                with self.lock:
                    d = self.by_model.setdefault(kw.get("model", "unknown"),
                                                 {"calls": 0, "input_tokens": 0, "cached_input_tokens": 0,
                                                  "output_tokens": 0})
                    d["calls"] += 1
                    d["input_tokens"] += usage.prompt_tokens or 0
                    d["cached_input_tokens"] += cached or 0
                    d["output_tokens"] += usage.completion_tokens or 0
            return resp

        litellm.completion = completion


# --------------------------------------------------------------------------- #
# Scoring                                                                     #
# --------------------------------------------------------------------------- #
def score(item: Dict[str, Any], messages: List[Dict[str, str]], metric_names: List[str],
          metric_kwargs: Dict[str, Any]) -> Dict[str, Any]:
    """All metrics of one conversation; a metric that raises gets None and its error, except an error that stops
    the run (collabllm/api_limit.py), which score() raises. The metrics read the messages without their reasoning
    traces."""
    chat = [{"role": m["role"], "content": m["content"]} for m in strip_system_prompt(messages)]
    metrics: Dict[str, Optional[float]] = {}
    errors: Dict[str, str] = {}
    for name in metric_names:
        try:
            metrics[name] = float(_score_one_metric(name, chat, metric_kwargs, item["single_turn_prompt"],
                                                    item["single_turn_completion"], item["single_turn_metadata"]))
        except Exception as e:  # noqa: BLE001  a judge or a sandbox can fail in many ways
            # Variant B on Qwen3.5-4B: a failure recorded at the OpenRouter limit would be skipped by every rerun.
            if stops(e):
                raise
            metrics[name] = None
            errors[name] = f"{type(e).__name__}: {e}"[:2000]
    return {"task_id": item["task_id"], "metrics": metrics, "errors": errors, "messages": messages}


def clarification_scores(rows: List[Dict[str, Any]], ambiguous: Dict[str, bool]) -> Dict[str, Any]:
    """Abg-CoQA's scores of the asks_question labels. Macro accuracy: the mean over the ambiguous and the clear
    questions of the share labeled right, a question on an ambiguous one and an answer on a clear one. Ambiguity F1:
    the F1 score of the class "ambiguous", where asking predicts it."""
    pairs = [(r["metrics"]["asks_question"], ambiguous[r["task_id"]]) for r in rows
             if r["metrics"].get("asks_question") is not None]
    asked_amb = [a for a, amb in pairs if amb]
    asked_clear = [a for a, amb in pairs if not amb]
    tp, fp = int(sum(asked_amb)), int(sum(asked_clear))
    fn = len(asked_amb) - tp
    macro = ((tp / len(asked_amb) + 1 - fp / len(asked_clear)) / 2) if asked_amb and asked_clear else None
    return {"macro_accuracy": macro, "ambiguity_f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else None,
            "ambiguous": len(asked_amb), "clear": len(asked_clear), "asked_ambiguous": tp, "asked_clear": fp}


def aggregate(details_path: str, items: List[Dict[str, Any]], metric_names: List[str]) -> Dict[str, Any]:
    records: Dict[str, Dict[str, Any]] = {}
    with open(details_path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            records[r["task_id"]] = r
    task_ids = [it["task_id"] for it in items]
    rows = [records[t] for t in task_ids if t in records]
    out: Dict[str, Any] = {"tasks": len(rows), "tasks_missing": len(task_ids) - len(rows), "metrics": {}}
    for name in metric_names:
        vals = [r["metrics"].get(name) for r in rows]
        ok = [v for v in vals if v is not None]
        out["metrics"][name] = {
            "mean": sum(ok) / len(ok) if ok else None,
            "se": statistics.stdev(ok) / math.sqrt(len(ok)) if len(ok) > 1 else None,
            "n": len(ok),
            "failed": len(vals) - len(ok),
        }
    if "asks_question" in metric_names and all("ambiguity" in it["single_turn_metadata"] for it in items):
        out["abg_coqa"] = clarification_scores(rows, {it["task_id"]: it["single_turn_metadata"]["ambiguity"]
                                                      for it in items})
    return out


def answer_once(llm, lora_path: Optional[str], batch: List[Dict[str, Any]], args, assistant_kwargs: Dict[str, Any],
                system_prompt: str) -> List[List[Dict[str, str]]]:
    """One response per task to its single-turn prompt, without a simulated user. Variant B on Qwen3.5-4B: the
    protocol tests Abg-CoQA in one call per question, as CollabLLM's paper does."""
    head = [{"role": "system", "content": system_prompt}] if args.add_system_prompt else []
    sessions = [head + [{"role": "user", "content": it["single_turn_prompt"]}] for it in batch]
    if args.interactive_asking:
        assistant_kwargs = {**assistant_kwargs, "stop": ["</asking>"], "include_stop_str_in_output": True}
    replies = ChatSessionSimulator()._batch_generate_with_vllm(
        sessions, llm, None, args.model_name, assistant_kwargs, lora_path=lora_path,
        chat_template_kwargs=args.chat_template_kwargs, max_model_len=args.max_model_len)
    out = []
    for s, r in zip(sessions, replies):
        if r is None:
            out.append(s)
        elif "</think>" in r and "</asking>" not in r:
            # the judge reads the answer without its reasoning, as in the chat benchmarks; a response that reaches
            # </asking> counts as a question without the judge
            out.append(s + [{"role": "assistant", "content": r.rsplit("</think>", 1)[1].strip(), "trace": r}])
        else:
            out.append(s + [{"role": "assistant", "content": r}])
    return out


# --------------------------------------------------------------------------- #
# Main                                                                        #
# --------------------------------------------------------------------------- #
def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    details_path = os.path.join(args.output_dir, "eval_details.jsonl")
    pending_path = os.path.join(args.output_dir, "eval_conversations.jsonl")
    results_path = os.path.join(args.output_dir, "eval_results.json")

    items = load_items(args)
    done = set()
    if os.path.exists(details_path):
        with open(details_path, encoding="utf-8") as f:
            done = {json.loads(line)["task_id"] for line in f}
    # Variant B on Qwen3.5-4B: the conversations that a stop at the OpenRouter limit left unscored.
    conversations: Dict[str, List[Dict[str, str]]] = {}
    if os.path.exists(pending_path):
        with open(pending_path, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                if r["task_id"] not in done:
                    conversations[r["task_id"]] = r["messages"]
    todo = [it for it in items if it["task_id"] not in done]
    to_score = [it for it in todo if it["task_id"] in conversations]
    to_simulate = [it for it in todo if it["task_id"] not in conversations]
    logger.info(f"{len(items)} tasks, {len(items) - len(todo)} already scored, {len(to_score)} simulated and not "
                f"scored, {len(to_simulate)} to simulate")

    previous = {}
    if (done or conversations) and os.path.exists(results_path):
        with open(results_path, encoding="utf-8") as f:
            previous = json.load(f).get("api_usage", {})
    usage = ApiUsage(previous)
    task_desc = datasets_info[args.dataset_name]["task_desc"]
    assistant_kwargs = {"model": args.model_name, "max_tokens": args.max_new_tokens,
                        **args.assistant_generation_kwargs}
    system_prompt = SYSTEM_PROMPT
    if args.system_prompt_file:
        with open(args.system_prompt_file, encoding="utf-8") as f:
            system_prompt = f.read()

    start = time.time()
    scored = set()
    stopped: List[BaseException] = []  # the API error that stopped the run
    if todo:
        write_lock = threading.Lock()
        with open(details_path, "a", encoding="utf-8") as out, \
                ThreadPoolExecutor(args.max_metric_workers) as pool:

            def score_and_write(item, messages):
                if stopped:
                    return
                try:
                    rec = score(item, messages, args.eval_metric_names, args.eval_generation_kwargs)
                except Exception as e:  # noqa: BLE001
                    if not stops(e):
                        raise
                    stopped.append(e)
                    return
                with write_lock:
                    out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    out.flush()
                    scored.add(item["task_id"])

            futures = [pool.submit(score_and_write, it, conversations[it["task_id"]]) for it in to_score]
            try:
                if to_simulate:
                    llm, lora_path = load_llm(args)
                for b in range(0, len(to_simulate), args.batch_size):
                    if stopped:
                        break
                    batch = to_simulate[b: b + args.batch_size]
                    t0 = time.time()
                    if args.single_call:
                        sessions = answer_once(llm, lora_path, batch, args, assistant_kwargs, system_prompt)
                    else:
                        sessions = ChatSessionSimulator().run_chat_simulation(
                            task_desc=task_desc,
                            single_turn_prompt=[it["single_turn_prompt"] for it in batch],
                            chat_history=None,
                            assistant_generation_kwargs=assistant_kwargs,
                            user_generation_kwargs=args.user_generation_kwargs,
                            max_new_turns=args.max_turns,
                            add_system_prompt_ratio=1.0 if args.add_system_prompt else 0.0,
                            vllm_base_model=llm,
                            lora_path=lora_path,
                            chat_template_kwargs=args.chat_template_kwargs,
                            max_model_len=args.max_model_len,
                            system_prompt=system_prompt,
                            strip_reasoning=True,
                            asking_user_kwargs=args.user_generation_kwargs if args.interactive_asking else None,
                            max_asking=args.max_asking,
                            max_workers=args.max_user_workers,
                            verbose=False,
                        )
                    for it, msgs in zip(batch, sessions):
                        conversations[it["task_id"]] = msgs
                    futures += [pool.submit(score_and_write, it, msgs) for it, msgs in zip(batch, sessions)]
                    logger.info(f"simulated tasks {b + 1}-{b + len(batch)} of {len(to_simulate)} "
                                f"in {time.time() - t0:.0f} s")
            except Exception as e:  # noqa: BLE001
                if not stops(e):
                    raise
                stopped.append(e)
            for fut in futures:
                fut.result()

    unscored = {t: m for t, m in conversations.items() if t not in scored}
    if stopped and unscored:
        with open(pending_path, "w", encoding="utf-8") as f:
            for t, m in unscored.items():
                f.write(json.dumps({"task_id": t, "messages": m}, ensure_ascii=False) + "\n")
    elif os.path.exists(pending_path):
        os.remove(pending_path)

    results = aggregate(details_path, items, args.eval_metric_names)
    results["complete"] = not stopped
    results["api_usage"] = usage.by_model
    results["wall_seconds_last_run"] = round(time.time() - start, 1)
    results["args"] = vars(args)
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    for name, m in results["metrics"].items():
        se = f" ± {m['se']:.4f}" if m["se"] is not None else ""
        mean = f"{m['mean']:.4f}" if m["mean"] is not None else "none"
        logger.info(f"{name}: {mean}{se} (n={m['n']}, failed={m['failed']})")
    if "abg_coqa" in results:
        logger.info(f"Abg-CoQA: {results['abg_coqa']}")
    if stopped:
        e = stopped[0]
        logger.error(f"stopped at the API limit ({type(e).__name__}: {str(e)[:300]}): {results['tasks']} of "
                     f"{len(items)} tasks scored, {len(unscored)} conversations saved in {pending_path}; rerun the "
                     f"same command after the limit resets")
        sys.exit(EXIT_API_LIMIT)


if __name__ == "__main__":
    load_dotenv(".env")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    main()
