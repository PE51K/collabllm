#!/usr/bin/env python3
"""
Abg-CoQA: does the model ask on an ambiguous question and answer a clear one.

docs/reproduction.md (envsynth-interactive-agents, experiments/clarification/
underspecified-multi-turn-task), CollabLLM: SFT and CollabLLM: offline DPO, from SFT, abg_coqa, to_be: "Branch review's
eval_single_turn.py and judge prompt ported to branch main, with the judge on DeepSeek V4.1 Flash. The tested model is
this approach's BigCodeBench-Chat adapter"; PIR: Active SFT, abg_coqa, to_be: "Responses labeled by branch review's
judge (eval_single_turn.py, maybe-ambiguous-qa.txt) on DeepSeek", which --responses reads.

The port of branch review (github.com/Wuyxin/collabllm, branch review):
- items: collabllm/datasets/abg_coqa.py without history, every question of coqa_abg_test.json (eval_abg_coqa.sh passes
  --split test --n_eval 2000, more than the 1,055 questions); the user message is "Can you help me answer a question
  about the following story?\\n\\n{story}\\n\\nMy question is: {question}" and the label is the entry's ambiguity,
  "ambiguous" or "non_ambiguous";
- generation: one call with the system prompt (--add_sys_prompt), T 0.6, top-p 0.9, up to $MAX_TOKENS of
  set_dataset_config bigcodebench, 1,536;
- judge: collabllm/metrics/llm_judge.py with prompts/llm_judge/maybe-ambiguous-qa.txt, formatted with answer = the
  label and chat = utils/template.chat_template of the conversation without its system message; ChatEvaluator's
  temperature 0 and 4,096 tokens; utils/api_lib/claude.py prepends "You are a helpful assistant designed to output in
  JSON format." to a string prompt and parses the JSON with extract_json; the score is clr_or_answer_acc.score, 1 or 0.
"""

import argparse
import json
import logging
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional

from collabllm import trace
from collabllm.prompts import SYSTEM_PROMPT
from collabllm.utils.extract_json_reliable import extract_json

logger = logging.getLogger(__name__)

PROMPT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                          "collabllm", "prompts", "llm_judge")
JSON_PREFIX = "You are a helpful assistant designed to output in JSON format."
USER_TEMPLATE = "Can you help me answer a question about the following story?\n\n{story}\n\nMy question is: {question}"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_file", required=True, help="coqa_abg_test.json")
    p.add_argument("--output_dir", required=True)
    p.add_argument("--model_name", default=None, help="a LoRA adapter directory or a model; not with --responses")
    p.add_argument("--responses", default=None,
                   help="JSONL with id and response per question, from PIR's generation; skips generation")
    p.add_argument("--judge_model", default="openrouter/deepseek/deepseek-v4.1-flash-1017")
    p.add_argument("--temperature", type=float, default=0.6)
    p.add_argument("--top_p", type=float, default=0.9)
    p.add_argument("--max_new_tokens", type=int, default=1536)
    p.add_argument("--add_sys_prompt", action="store_true", default=False)
    # docs/reproduction.md, CollabLLM: SFT, base_model: Qwen3.5-4B with thinking off.
    p.add_argument("--enable_thinking", action="store_true", default=False)
    p.add_argument("--gpu_memory_utilization", type=float, default=0.85)
    p.add_argument("--max_model_len", type=int, default=8196)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--limit", type=int, default=0, help="first N questions only, for smoke tests")
    p.add_argument("--judge_workers", type=int, default=8)
    p.add_argument("--checkpoint", default=None, help="the checkpoint that each line names")
    return p.parse_args()


def load_items(path: str) -> List[Dict[str, Any]]:
    with open(path) as f:
        data = json.load(f)["data"]
    items = []
    for i, e in enumerate(data):
        if e.get("ambiguity") not in ("ambiguous", "non_ambiguous"):
            continue
        items.append({"index": i, "id": e["id"], "label": e["ambiguity"],
                      "user": USER_TEMPLATE.format(story=e["story"], question=e["target_turn"]["question"])})
    return items


def chat_template(messages: List[Dict[str, str]]) -> str:
    """Branch review's collabllm/utils/template.chat_template with strip_sys_prompt=True."""
    messages = [m for m in messages if m["role"] != "system"]
    return "\n".join(f"**{m['role']}**: {m['content']}\n" for m in messages)


def _valid(parsed: Any) -> bool:
    """PromptHandler.check_format of {'clr_or_answer_acc': {'thought': str, 'score': float | int}}."""
    if not isinstance(parsed, dict) or not isinstance(parsed.get("clr_or_answer_acc"), dict):
        return False
    inner = parsed["clr_or_answer_acc"]
    return isinstance(inner.get("thought"), str) and isinstance(inner.get("score"), (int, float)) \
        and not isinstance(inner.get("score"), bool)


def judge(template: str, label: str, messages: List[Dict[str, str]], model: str,
          max_attempts: int = 10) -> Dict[str, Any]:
    prompt = JSON_PREFIX + template.format(answer=label, chat=chat_template(messages))
    last = None
    # fixes: LLMJudge retried in "while True" until the format check passed, so a judge that never returns the keys
    # stalls the run; 10 attempts, as MAX_CLAUDE_RETRY, then the question goes to errors.jsonl and a rerun retries it.
    for _ in range(max_attempts):
        try:
            completion, record = trace.completion("judge:clr_or_answer_acc", model=model,
                                                  messages=[{"role": "user", "content": prompt}],
                                                  temperature=0, max_tokens=4096)
        except trace.ApiStop:
            raise
        except Exception as e:  # noqa: BLE001
            last = e
            continue
        try:
            parsed = extract_json(completion.choices[0].message.content)
        except Exception as e:  # noqa: BLE001
            record["parse_error"] = repr(e)[:500]
            last = e
            continue
        if _valid(parsed):
            record["parsed"] = parsed
            return parsed["clr_or_answer_acc"]
        record["parse_error"] = "format check failed"
        last = ValueError("format check failed")
    raise RuntimeError(f"judge failed after {max_attempts} attempts: {last!r}")


def generate(args, items: List[Dict[str, Any]]) -> Dict[str, str]:
    """Responses of the CollabLLM model, one call per question on vLLM."""
    from peft import PeftConfig
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    try:
        pc = PeftConfig.from_pretrained(args.model_name)
        base, lora = pc.base_model_name_or_path, LoRARequest("adapter", 1, os.path.abspath(args.model_name))
        lora_kwargs = dict(enable_lora=True, max_lora_rank=pc.r)
    except ValueError:
        base, lora, lora_kwargs = args.model_name, None, {}
    # docs/reproduction.md, CollabLLM: SFT, inference_engine: "Variant B: memory share 0.85, CUDA graphs, the LoRA
    # adapter served".
    llm = LLM(model=base, dtype="bfloat16", gpu_memory_utilization=args.gpu_memory_utilization,
              max_model_len=args.max_model_len, seed=args.seed, **lora_kwargs)
    params = SamplingParams(temperature=args.temperature, top_p=args.top_p, max_tokens=args.max_new_tokens)
    chats = []
    for it in items:
        chat = [{"role": "system", "content": SYSTEM_PROMPT}] if args.add_sys_prompt else []
        chats.append(chat + [{"role": "user", "content": it["user"]}])
    outs = llm.chat(chats, sampling_params=params, lora_request=lora, use_tqdm=True,
                    chat_template_kwargs={"enable_thinking": args.enable_thinking})
    return {it["id"]: o.outputs[0].text for it, o in zip(items, outs)}


def summarize(rows: List[Dict[str, Any]], n_items: int) -> Dict[str, Any]:
    def acc(label: str) -> Optional[float]:
        scores = [r["score"] for r in rows if r["label"] == label]
        return sum(scores) / len(scores) if scores else None
    amb, clear = acc("ambiguous"), acc("non_ambiguous")
    return {
        "accuracy_ambiguous": amb,
        "accuracy_non_ambiguous": clear,
        "accuracy_macro": (amb + clear) / 2 if amb is not None and clear is not None else None,
        "n_ambiguous": sum(r["label"] == "ambiguous" for r in rows),
        "n_non_ambiguous": sum(r["label"] == "non_ambiguous" for r in rows),
        "n_items": n_items,
        "complete": len(rows) == n_items,
        "api_cost_usd": round(sum(c.get("cost_usd", 0) for r in rows for c in r["calls"]), 4),
    }


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    out_path = os.path.join(args.output_dir, "abg_coqa.jsonl")
    err_path = os.path.join(args.output_dir, "errors.jsonl")
    with open(os.path.join(PROMPT_DIR, "maybe-ambiguous-qa.txt")) as f:
        template = f.read()

    items = load_items(args.data_file)
    if args.limit:
        items = items[:args.limit]
    done = set()
    if os.path.exists(out_path):
        # docs/reproduction.md, CollabLLM: SFT, llm_api_source: a line that a stopped job cut is removed, and its
        # question runs again
        trace.cut_torn_line(out_path)
        done = {r["id"] for r in trace.read_jsonl(out_path)}
    pending = [it for it in items if it["id"] not in done]
    print(f"Abg-CoQA: {len(items)} questions, pending {len(pending)}")

    if args.responses:
        with open(args.responses) as f:
            given = {}
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    given[r["id"]] = r
        missing = [it["id"] for it in pending if it["id"] not in given]
        if missing:
            raise ValueError(f"{len(missing)} questions have no response in {args.responses}, e.g. {missing[:3]}")
        responses = {it["id"]: given[it["id"]]["response"] for it in pending}
    elif pending:
        responses = generate(args, pending)
    else:
        responses = {}

    def score(it):
        tr = trace.open_thread_trace()
        try:
            messages = [{"role": "user", "content": it["user"]}, {"role": "assistant", "content": responses[it["id"]]}]
            if args.add_sys_prompt and not args.responses:
                messages = [{"role": "system", "content": SYSTEM_PROMPT}] + messages
            verdict = judge(template, it["label"], messages, args.judge_model)
            return {"id": it["id"], "index": it["index"], "label": it["label"],
                    "checkpoint": args.checkpoint or args.model_name or args.responses, "messages": messages,
                    "score": verdict["score"], "thought": verdict["thought"], "calls": tr.calls}, None
        except trace.ApiStop:
            raise
        except Exception as e:  # noqa: BLE001
            return None, {"id": it["id"], "error": repr(e)[:2000], "calls": tr.calls}
        finally:
            trace.close_thread_trace()

    api_stop = None
    with ThreadPoolExecutor(max_workers=args.judge_workers) as pool:
        futures = [pool.submit(score, it) for it in pending]
        for fut in futures:
            try:
                row, err = fut.result()
            except trace.ApiStop as e:
                api_stop = e
                pool.shutdown(wait=False, cancel_futures=True)
                break
            path, obj = (out_path, row) if row is not None else (err_path, err)
            with open(path, "a") as f:
                f.write(json.dumps(obj, default=str) + "\n")

    rows = trace.read_jsonl(out_path) if os.path.exists(out_path) else []
    results = summarize(rows, len(items))
    settings = vars(args)
    if args.responses:
        # fixes: with --responses another script generated the answers (PIR's abg_coqa_generate.py, top-p 0.95), so
        # this script's decoding and vLLM settings are left out of the results.
        settings = {k: v for k, v in settings.items() if k not in (
            "model_name", "temperature", "top_p", "max_new_tokens", "add_sys_prompt", "enable_thinking",
            "gpu_memory_utilization", "max_model_len", "seed")}
    results.update(settings)
    with open(os.path.join(args.output_dir, "abg_coqa_results.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps({k: results[k] for k in list(results)[:8]}, indent=2))
    # docs/reproduction.md, CollabLLM: SFT, llm_api_source: at a stop, trace.ApiStop has written the stop file and the
    # run exits with code 75; reproduction/jobs/api_guard.py then holds the job, which resumes from its lines.
    if api_stop is not None:
        print(f"API stop: {api_stop}", file=sys.stderr)
        sys.exit(75)


if __name__ == "__main__":
    main()
