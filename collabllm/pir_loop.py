"""
collabllm.pir_loop
~~~~~~~~~~~~~~~~~~
PIR's asking loop inside CollabLLM's evaluation.

docs/reproduction.md (envsynth-interactive-agents, experiments/clarification/
underspecified-multi-turn-task), PIR: Active SFT, evaluation_loop, to_be:
"CollabLLM's harness with PIR's loop, prompts and token caps ported,
interactive and in self-play. Scored by CollabLLM's metrics on the text after
</think>, as for the CollabLLM models"; simulated_user, to_be: "First message:
CollabLLM's simulated user on DeepSeek, since test tasks have no release row.
<asking> answers: DeepSeek V4.1 Flash with PIR's prompt and client rules";
judges: "PIR's helpfulness prompt on DeepSeek".

The sources in PIR (github.com/SUAT-AIRI/Proactive-Interactive-R1):
- system prompt and per-benchmark instruction: verl-tool/examples/
  data_preprocess/collabllm-multiturn-{math-hard,bigcodebench,medium}.py;
- loop and caps: verl-tool/verl_tool/llm_agent/manager.py with the settings of
  examples/train/proactive_interactive_r1/run_train_interacitve_7b_collab_
  math_large_us_llama-3.1-8B.sh: a prompt of at most 1,024 tokens (truncation
  right); each generation gets at most 2,048 tokens and what is left of
  max_model_len (prompt plus 4,096 response tokens) after the prompt, the
  generated text and the inserted answers; an answer of at most 1,024 tokens
  (truncation left); generation stopped at </asking> with the stop string
  kept; max_turns 5, so at most 6 generations; the scored response is its
  first 4,096 tokens (truncate_response_side left);
- answers: verl_tool/servers/tools/user_simulator_collab.py and
  simulator_client_collab.py: the last <asking>...</asking> of the
  generation, the earlier rounds as history, no temperature, up to 1,024
  tokens, timeout 60 s, 3 attempts 10 s apart, then a random fallback reply;
  the answer enters the trace as "\\n<response>{answer}</response>";
- scored output: verl_tool/workers/reward_manager/interactive_r1_*_collab.py
  split the response at </think>: index 0 is the reasoning, index 1 the
  output, and "" when the response has no </think>;
- helpfulness: verl_tool/workers/reward_manager/metrics/helpfulness.py, one
  call per asking round with the earlier rounds as history, T 0, 5 attempts
  30 s apart, 0 when none parses.
"""

from __future__ import annotations

import os
import random
import re
import time
from typing import Any, Dict, List, Optional, Tuple

from collabllm import trace
from collabllm.utils.extract_json_reliable import extract_json

SYSTEM_PROMPT = (
    "Answer the given question. "
    "You must conduct reasoning inside <think> and </think> first every time you get new information. "
    "If you find you lack some knowledge or clarification is required, you can call a asking engine by <asking> query </asking> and it will return the requested information between <response> and </response>. "
    "You can ask as many times as your want. "
    "If you find no further external knowledge needed, present the final answer after </think>."
)

TASK_DESC = {"math-hard": "question answering", "medium": "document editing", "bigcodebench": "code generation"}

MAX_PROMPT_LENGTH = 1024
MAX_ACTION_LENGTH = 2048
MAX_RESPONSE_LENGTH = 4096
MAX_OBS_LENGTH = 1024
MAX_TURNS = 5
MAX_MODEL_LEN = MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH
ACTION_STOP = "</asking>"

FALLBACK_RESPONSES = [
    "I don't have a specific intent right now. Please proceed based on your best judgment.",
    "I'm not sure about that. You can decide what's best.",
    "I don't have more information to add. Just carry on.",
    "I don't really have an answer for that. Can you try to solve it with what you have?",
    "That's not something I can answer. Please continue with the task.",
]


def load_prompts(pir_dir: str) -> Dict[str, str]:
    """PIR's user simulator and helpfulness prompts, read from the PIR repository."""
    paths = {
        "user": "verl-tool/verl_tool/servers/tools/utils/prompt/user_simulator_collab_prompt.txt",
        "helpfulness": "verl-tool/verl_tool/workers/reward_manager/metrics/prompt/helpfulness_reward_prompt.txt",
    }
    out = {}
    for key, rel in paths.items():
        with open(os.path.join(pir_dir, rel), "r", encoding="utf-8") as f:
            out[key] = f.read()
    return out


def instruction(benchmark: str, single_turn_prompt: str) -> str:
    """The text that PIR's preprocessing appends to the first user message."""
    if benchmark == "math-hard":
        return " Please reason step by step, and put your final answer within \\boxed{}."
    if benchmark == "bigcodebench":
        marker = "You should write self-contained code starting with:"
        if marker not in single_turn_prompt:
            raise ValueError("Prompt format error!")
        return "\n" + marker + "\n" + single_turn_prompt.split(marker)[-1].strip()
    if benchmark == "medium":
        return ""
    raise ValueError(f"unknown benchmark {benchmark}")


def _parse_messages(messages: List[Dict[str, str]]) -> str:
    """simulator_client_collab.parse_messages: the model's questions as **AI Collaborator**, the answers as
    **USER (You)**."""
    role_map = {"user": "**AI Collaborator**", "assistant": "**USER (You)**"}
    return "\n".join(f"{role_map[m['role']]}: {m['content']}" for m in messages if m["role"] in role_map)


def ask_user(prompt: str, question: str, rounds: List[Tuple[str, str]], task_desc: str, single_turn_prompt: str,
             llm_kwargs: Dict[str, Any], max_retries: int = 3, retry_wait: int = 10) -> Tuple[str, bool]:
    """UserSimulatorClient.chat on the API model; returns the answer and whether it is a fallback reply."""
    history = []
    for q, a in rounds:
        history += [{"role": "user", "content": q}, {"role": "assistant", "content": a}]
    system = prompt.format(task_desc=task_desc or "", single_turn_prompt=single_turn_prompt or "",
                           chat_history=_parse_messages(history))
    messages = [{"role": "system", "content": system}, {"role": "user", "content": question}]
    for attempt in range(1, max_retries + 1):
        record = None
        try:
            completion, record = trace.completion("pir_user", **llm_kwargs, messages=messages, max_tokens=1024,
                                                  timeout=60)
            parsed = extract_json(completion.choices[0].message.content)
            if not isinstance(parsed, dict) or not {"current_answer", "thought", "response"} <= parsed.keys():
                raise ValueError(f"missing keys in {type(parsed).__name__}")
            record["parsed"] = parsed["response"]
            return parsed["response"], False
        except trace.ApiStop:
            raise
        except Exception as e:  # noqa: BLE001
            if record is not None:
                record["parse_error"] = repr(e)[:500]
            if attempt < max_retries:
                time.sleep(retry_wait)
    return random.choice(FALLBACK_RESPONSES), True


def helpfulness(prompt: str, question: str, asking: str, earlier: List[Tuple[str, str]],
                llm_kwargs: Dict[str, Any], num_retries: int = 5, retry_after: int = 30) -> float:
    """HelpfullnessMetric.score on the API model."""
    history = "".join(f"Assistant: {q}\nUser: {a}\n" for q, a in earlier)
    eval_prompt = prompt.format(question=question, response=asking, chat_history=history)
    score = 0
    for _ in range(num_retries):
        try:
            completion, record = trace.completion("judge:helpfulness", **{"temperature": 0.0, **llm_kwargs},
                                                  messages=[{"role": "user", "content": eval_prompt}],
                                                  num_retries=1)
        except trace.ApiStop:
            raise
        except Exception:  # noqa: BLE001
            time.sleep(retry_after)
            continue
        try:
            parsed = extract_json(completion.choices[0].message.content)
        except Exception as e:  # noqa: BLE001
            record["parse_error"] = repr(e)[:500]
            continue
        if isinstance(parsed, dict) and {"thought", "helpfulness"} <= parsed.keys():
            score = parsed["helpfulness"]
            record["parsed"] = score
            break
        record["parse_error"] = f"keys {sorted(parsed) if isinstance(parsed, dict) else type(parsed).__name__}"
    return float(score)


def run_conversation(llm, tokenizer, *, benchmark: str, single_turn_prompt: str, first_user_message: str,
                     mode: str, temperature: float, top_p: float, prompts: Dict[str, str],
                     user_kwargs: Dict[str, Any], seed: Optional[int] = None) -> Dict[str, Any]:
    """One conversation of PIR's model: interactive (each </asking> answered by the simulated user) or self-play (one
    generation with no stop at </asking>, in which the model writes the replies itself)."""
    from vllm import SamplingParams

    user_text = first_user_message.strip() + instruction(benchmark, single_turn_prompt)
    chat = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_text}]
    # docs/reproduction.md, PIR: Active SFT, base_model: Qwen3.5's template with thinking on; the generation prompt
    # ends with "<think>\n".
    prompt_ids = tokenizer.apply_chat_template(chat, add_generation_prompt=True, enable_thinking=True, tokenize=True)
    prompt_ids = list(prompt_ids["input_ids"] if hasattr(prompt_ids, "keys") else prompt_ids)
    prompt_truncated = len(prompt_ids) > MAX_PROMPT_LENGTH
    prompt_ids = prompt_ids[:MAX_PROMPT_LENGTH]

    response_text, response_ids = "", []
    rounds: List[Tuple[str, str]] = []
    fallbacks, generations, ended_by = 0, 0, None
    steps = MAX_TURNS + 1 if mode == "interactive" else 1
    for step in range(steps):
        if mode == "interactive":
            budget = min(MAX_MODEL_LEN - len(prompt_ids) - len(response_ids), MAX_ACTION_LENGTH)
        else:
            budget = MAX_RESPONSE_LENGTH
        if budget <= 0:
            ended_by = "context_budget"
            break
        # The request of verl-tool's chat_scheduler.py leaves skip_special_tokens at vLLM's default, true, so the end
        # token stays out of the text; the tags and </think> are not special tokens and stay in it.
        params = dict(temperature=temperature, top_p=top_p, max_tokens=budget, seed=seed)
        if mode == "interactive":
            params.update(stop=[ACTION_STOP], include_stop_str_in_output=True)
        out = llm.generate({"prompt_token_ids": prompt_ids + response_ids}, SamplingParams(**params),
                           use_tqdm=False)[0].outputs[0]
        generations += 1
        text = out.text
        response_text += text
        # manager.py re-tokenizes the generated text, then appends the tokens of the observation
        response_ids += tokenizer(text, add_special_tokens=False)["input_ids"]
        if mode != "interactive" or not text.endswith(ACTION_STOP):
            ended_by = "answer" if out.finish_reason == "stop" else f"finish:{out.finish_reason}"
            break
        questions = re.findall(r"<asking>(.*?)</asking>", text, re.DOTALL)
        if not questions:
            # </asking> without <asking>: verl-tool's serve.py returns an empty observation with done false, so the
            # generation resumes from the text as it is, and the user is not asked.
            ended_by = "max_turns"
            continue
        question = questions[-1].strip()
        answer, fallback = ask_user(prompts["user"], question, rounds, TASK_DESC[benchmark], single_turn_prompt,
                                    user_kwargs)
        fallbacks += int(fallback)
        rounds.append((question, answer))
        obs = f"\n<response>{answer}</response>"
        obs_ids = tokenizer(obs, add_special_tokens=False)["input_ids"]
        if len(obs_ids) > MAX_OBS_LENGTH:
            obs_ids = obs_ids[-MAX_OBS_LENGTH:]
            obs = tokenizer.decode(obs_ids)
        response_text += obs
        response_ids += obs_ids
        ended_by = "max_turns"

    scored_text = response_text
    if len(response_ids) > MAX_RESPONSE_LENGTH:
        scored_text = tokenizer.decode(response_ids[:MAX_RESPONSE_LENGTH], skip_special_tokens=False)
    if "</think>" in scored_text:
        reasoning, output = scored_text.split("</think>")[0], scored_text.split("</think>")[1]
    else:
        reasoning, output = scored_text, ""
    return {
        "user_message": user_text,
        "prompt_tokens": len(prompt_ids),
        "prompt_truncated": prompt_truncated,
        "response": response_text,
        "response_tokens": len(response_ids),
        "response_truncated": len(response_ids) > MAX_RESPONSE_LENGTH,
        "reasoning": reasoning,
        "output": output.strip(),
        "rounds": [{"asking": q, "response": a} for q, a in rounds],
        "fallback_replies": fallbacks,
        "generations": generations,
        "ended_by": ended_by,
    }


def messages_for_metrics(conv: Dict[str, Any]) -> List[Dict[str, str]]:
    """The conversation that CollabLLM's metrics read: the first user message, each asking round as an assistant
    question and a user answer, and the text after </think> as the last assistant message; the reasoning stays out."""
    messages = [{"role": "user", "content": conv["user_message"]}]
    for r in conv["rounds"]:
        messages += [{"role": "assistant", "content": r["asking"]}, {"role": "user", "content": r["response"]}]
    messages.append({"role": "assistant", "content": conv["output"]})
    return messages
