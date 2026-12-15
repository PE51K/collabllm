"""
collabllm.trace
~~~~~~~~~~~~~~~
Records the API calls of one conversation, so that the evaluation can write
them next to its messages.

docs/reproduction.md (envsynth-interactive-agents, experiments/clarification/
underspecified-multi-turn-task), CollabLLM: SFT, trace_logging, to_be:
"Validation and test: one JSONL line per conversation, written when it ends,
with item, split, checkpoint, messages, and every user, judge and extractor
call (prompt, raw output, parsed score, tokens, cost)". The code as is keeps
only the messages and the scores; the judges' reasoning and the extractor's
output are lost.

`completion(kind, **kwargs)` calls `litellm.completion` and appends a record
to the trace of the current conversation, if one is open. inference.py scores
one conversation at a time, as the code does, so one module-level trace serves
the threads of the simulation and of the metrics; `open_trace()` starts it.

docs/reproduction.md, CollabLLM: SFT, llm_api_source, to_be: every API call
goes to OpenRouter through LiteLLM; a 402 (the key's daily limit reached), 401 or
403 raises `ApiStop`, which the judges re-raise in place of retrying it 50
times 60 s apart, so the evaluation can stop and resume.
"""

from __future__ import annotations

import threading
import time
from typing import Any, Dict, List, Optional

import litellm

# docs/reproduction.md, CollabLLM: SFT, llm_api_source, to_be: openrouter/deepseek/deepseek-v4.1-flash-1017.
# project.md prices it at $0.15 per 1M input tokens, $0.003 per 1M cached input tokens, and $0.60 per 1M output
# tokens; the trace gives the cost at these prices, and LiteLLM's own figure when it has one.
USD_PER_INPUT_TOKEN = 0.15e-6
USD_PER_CACHED_INPUT_TOKEN = 0.003e-6
USD_PER_OUTPUT_TOKEN = 0.60e-6


class ApiStop(RuntimeError):
    """The API refuses every further call until the limit resets: a 402 or a 401."""


# OpenRouter answers 402 when the credits or the key's limit run out, 401 for a missing or disabled key, and 403
# for a key over its limit; none of them passes on retry.
_STOP_ERRORS = (litellm.PaymentRequiredError, litellm.AuthenticationError, litellm.PermissionDeniedError)


class Trace:
    """The API calls of one conversation, in the order they returned."""

    def __init__(self) -> None:
        self.calls: List[Dict[str, Any]] = []
        self._lock = threading.Lock()

    def add(self, record: Dict[str, Any]) -> None:
        with self._lock:
            self.calls.append(record)


_current: Optional[Trace] = None
# eval_abg_coqa.py judges several questions at once, one per thread; a thread's own trace takes precedence.
_local = threading.local()


def open_trace() -> Trace:
    """Start the trace of the next conversation."""
    global _current
    _current = Trace()
    return _current


def close_trace() -> None:
    global _current
    _current = None


def open_thread_trace() -> Trace:
    """Start a trace that only the calling thread writes to."""
    _local.trace = Trace()
    return _local.trace


def close_thread_trace() -> None:
    _local.trace = None


def current_trace() -> Optional[Trace]:
    return getattr(_local, "trace", None) or _current


def _usage(response) -> Dict[str, Any]:
    usage = getattr(response, "usage", None)
    if usage is None:
        return {}
    prompt = getattr(usage, "prompt_tokens", 0) or 0
    output = getattr(usage, "completion_tokens", 0) or 0
    details = getattr(usage, "prompt_tokens_details", None)
    cached = (getattr(details, "cached_tokens", 0) or 0) if details is not None else 0
    out = {
        "input_tokens": prompt,
        "cached_input_tokens": cached,
        "output_tokens": output,
        "cost_usd": round((prompt - cached) * USD_PER_INPUT_TOKEN + cached * USD_PER_CACHED_INPUT_TOKEN
                          + output * USD_PER_OUTPUT_TOKEN, 8),
    }
    hidden = getattr(response, "_hidden_params", None) or {}
    if hidden.get("response_cost") is not None:
        out["litellm_cost_usd"] = hidden["response_cost"]
    return out


def completion(kind: str, record_prompt: bool = True, **kwargs: Any):
    """`litellm.completion(**kwargs)` that records the call in the current trace.

    Returns the response and its record; the caller adds the parsed score to the record.
    `kind` names the caller: user, assistant, extractor, judge:<metric>, helpfulness.
    """
    record: Dict[str, Any] = {
        "kind": kind,
        "model": kwargs.get("model"),
        "params": {k: v for k, v in kwargs.items() if k not in ("messages", "api_key")},
    }
    if record_prompt:
        record["messages"] = kwargs.get("messages")
    trace = current_trace()
    start = time.time()
    try:
        response = litellm.completion(**kwargs)
    except _STOP_ERRORS as e:
        record.update(error=repr(e)[:2000], seconds=round(time.time() - start, 2))
        if trace is not None:
            trace.add(record)
        raise ApiStop(repr(e)[:500]) from e
    except Exception as e:
        record.update(error=repr(e)[:2000], seconds=round(time.time() - start, 2))
        if trace is not None:
            trace.add(record)
        raise
    record["output"] = response.choices[0].message.content
    record["finish_reason"] = getattr(response.choices[0], "finish_reason", None)
    record["seconds"] = round(time.time() - start, 2)
    record.update(_usage(response))
    if trace is not None:
        trace.add(record)
    return response, record
