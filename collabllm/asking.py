"""
collabllm.asking
~~~~~~~~~~~~~~~~
PIR's interactive mode inside one assistant turn: generation stops at
</asking>, a simulated user answers the question, the answer enters the output
as "\\n<response>answer</response>" (verl-tool's observation), and generation
goes on, at most `max_asking` times. The user answers with PIR's prompt and
client rules (verl-tool's user_simulator_collab.py and
simulator_client_collab.py): the hidden single-turn task, the conversation so
far, the question as the message, the "response" field of its JSON, 3 attempts,
then one of PIR's fallback replies; an error of collabllm/api_limit.py stops
the evaluation in place of the fallback.

Variant B on Qwen3.5-4B: the protocol tests PIR's models in CollabLLM's
harness, and PIR's own loop runs only inside verl-tool's GRPO training.
"""

from __future__ import annotations

import logging
import random
import re
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import litellm

from collabllm.api_limit import stops
from collabllm.prompts import ASKING_USER_PROMPT
from collabllm.utils.extract_json_reliable import extract_json

logger = logging.getLogger(__name__)

ASK_END = "</asking>"
FALLBACK_REPLIES = [
    "I don't have a specific intent right now. Please proceed based on your best judgment.",
    "I'm not sure about that. You can decide what's best.",
    "I don't have more information to add. Just carry on.",
    "I don't really have an answer for that. Can you try to solve it with what you have?",
    "That's not something I can answer. Please continue with the task.",
]

# (question, reply) pairs of the pauses of one turn
Pauses = List[Tuple[str, str]]


def last_question(text: str) -> str:
    found = re.findall(r"<asking>(.*?)</asking>", text, re.DOTALL)
    return found[-1].strip() if found else ""


def answer_question(
    question: str,
    *,
    task_desc: str,
    single_turn_prompt: str,
    history: Sequence[Dict[str, str]],
    pauses: Pauses,
    attempts: int = 3,
    **llm_kwargs: Any,
) -> str:
    """The simulated user's reply to one <asking> question. `history` is the
    conversation before this assistant turn, `pauses` the earlier questions and
    replies of the turn; PIR's prompt names the assistant "AI Collaborator"."""
    lines = [f"**{'USER (You)' if m['role'] == 'user' else 'AI Collaborator'}**: {m['content']}"
             for m in history if m["role"] in ("user", "assistant")]
    for q, r in pauses:
        lines += [f"**AI Collaborator**: {q}", f"**USER (You)**: {r}"]
    system = ASKING_USER_PROMPT.format(task_desc=task_desc, single_turn_prompt=single_turn_prompt,
                                       chat_history="\n".join(lines))
    messages = [{"role": "system", "content": system}, {"role": "user", "content": question}]
    kwargs = {"max_tokens": 1024, **llm_kwargs}
    for attempt in range(attempts):
        try:
            text = litellm.completion(messages=messages, **kwargs).choices[0].message.content
            payload = extract_json(text)
            if not {"current_answer", "thought", "response"} <= set(payload):
                raise ValueError(f"missing keys: {list(payload)}")
            return str(payload["response"])
        except Exception as e:  # noqa: BLE001  PIR's client retries on any failure
            # Variant B on Qwen3.5-4B: at the OpenRouter limit the evaluation stops in place of falling back to
            # one of PIR's replies (collabllm/api_limit.py).
            if stops(e, last_attempt=attempt == attempts - 1):
                raise
            logger.warning(f"asking user, attempt {attempt + 1} of {attempts}: {type(e).__name__}: {e}"[:300])
    return random.choice(FALLBACK_REPLIES)


def generate_with_asking(
    llm,
    prompt_ids: List[List[int]],
    sampling_kwargs: Dict[str, Any],
    answer: Callable[[int, str, Pauses], str],
    *,
    lora_request=None,
    max_asking: int = 5,
    max_model_len: Optional[int] = None,
    max_workers: int = 32,
) -> List[Optional[str]]:
    """One assistant turn per prompt. `answer(k, question, pauses)` gives the
    reply to prompt k's question; `sampling_kwargs["max_tokens"]` bounds the
    tokens that the model generates in the turn, the replies not included. A
    prompt that fills `max_model_len` gets None."""
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt

    tok = llm.get_tokenizer()
    n = len(prompt_ids)
    out_ids: List[List[int]] = [[] for _ in range(n)]
    texts = [""] * n
    left = [sampling_kwargs["max_tokens"]] * n
    pauses: List[Pauses] = [[] for _ in range(n)]
    filled = [max_model_len is not None and len(p) >= max_model_len for p in prompt_ids]
    active = [k for k in range(n) if not filled[k]]
    while active:
        run, params = [], []
        for k in active:
            budget = left[k]
            if max_model_len is not None:
                budget = min(budget, max_model_len - len(prompt_ids[k]) - len(out_ids[k]))
            if budget <= 0:
                continue
            stop = [ASK_END] if len(pauses[k]) < max_asking else []
            run.append(k)
            params.append(SamplingParams(**{**sampling_kwargs, "max_tokens": budget, "stop": stop,
                                            "include_stop_str_in_output": True}))
        if not run:
            break
        outs = llm.generate([TokensPrompt(prompt_token_ids=prompt_ids[k] + out_ids[k]) for k in run], params,
                            lora_request=lora_request, use_tqdm=False)
        asked = []
        for k, o in zip(run, outs):
            c = o.outputs[0]
            out_ids[k] += list(c.token_ids)
            texts[k] += c.text
            left[k] -= len(c.token_ids)
            if c.stop_reason == ASK_END:
                asked.append(k)
        questions = [last_question(texts[k]) for k in asked]
        with ThreadPoolExecutor(max_workers) as pool:
            replies = list(pool.map(lambda kq: answer(kq[0], kq[1], pauses[kq[0]]), zip(asked, questions)))
        for k, q, r in zip(asked, questions, replies):
            obs = f"\n<response>{r}</response>"
            pauses[k].append((q, r))
            texts[k] += obs
            out_ids[k] += tok.encode(obs, add_special_tokens=False)
        active = asked
    return [None if filled[k] else texts[k] for k in range(n)]
