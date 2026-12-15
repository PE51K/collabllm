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
goes to OpenRouter through LiteLLM; "A run stops when OpenRouter answers 401,
403, or 402 other than its in-flight budget, or when a call fails to connect and
a check of the key through the proxy (GET /api/v1/key) fails 3 times 30 s
apart". The stop raises `ApiStop`, which the callers re-raise in place of
retrying it, writes the stop file of api_check, and fails every later call of
the process at once; the evaluation then exits with code 75 and resumes from its
lines.
"""

from __future__ import annotations

import json
import os
import threading
import time
from typing import Any, Dict, List, Optional

import litellm

from collabllm import api_check

# docs/reproduction.md, CollabLLM: SFT, llm_api_source, to_be: openrouter/deepseek/deepseek-v4.1-flash-1017.
# project.md prices it at $0.15 per 1M input tokens, $0.003 per 1M cached input tokens, and $0.60 per 1M output
# tokens; the trace gives the cost at these prices, and LiteLLM's own figure when it has one.
USD_PER_INPUT_TOKEN = 0.15e-6
USD_PER_CACHED_INPUT_TOKEN = 0.003e-6
USD_PER_OUTPUT_TOKEN = 0.60e-6


class ApiStop(RuntimeError):
    """OpenRouter takes no further call until a person acts: the key, the credits, or the proxy."""


# The reason of the first stop of this process; every later call raises ApiStop without a request.
_stopped: Optional[str] = None
# LiteLLM raises these when no answer comes from OpenRouter: the proxy or the network failed, or the call timed out.
_CONNECTION_ERRORS = (litellm.APIConnectionError, litellm.Timeout)


def _stop_reason(e: Exception) -> Optional[str]:
    """The reason to stop after a failed call, or None for a failure that a retry may pass."""
    if isinstance(e, _CONNECTION_ERRORS):
        # docs/reproduction.md, CollabLLM: SFT, llm_api_source, to_be: a failed connection stops the run only when
        # the check of the key through the proxy fails too.
        return api_check.check_shared()
    status = getattr(e, "status_code", None)
    # fixes: LiteLLM 1.113 maps OpenRouter's 402 and 403 to litellm.APIError with that status code, not to
    # PaymentRequiredError and PermissionDeniedError, so only a 401 stopped the run; the status code decides now.
    # OpenRouter answers 402 when the credits or the key's limit run out, 401 for a missing or disabled key, and 403
    # for a spent budget; a 402 of the in-flight spending budget passes on retry, as OpenRouter's docs say.
    if status in (401, 403) or (status == 402 and "in_flight" not in f"{getattr(e, 'body', '')} {e}"):
        return api_check.redact(f"OpenRouter {status}: {e}")[:500]
    return None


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
    # docs/reproduction.md, CollabLLM: SFT, llm_api_source, to_be: every call goes without reasoning, as the code's
    # models do not reason. DeepSeek V4.1 Flash reasons by default and its reasoning counts against max_tokens: in a
    # 50-task validation, 123 of 255 user calls spent the simulator's 1,024 tokens before any text.
    kwargs["extra_body"] = {"reasoning": {"enabled": False}, **(kwargs.get("extra_body") or {})}
    record: Dict[str, Any] = {
        "kind": kind,
        "model": kwargs.get("model"),
        "params": {k: v for k, v in kwargs.items() if k not in ("messages", "api_key")},
    }
    if record_prompt:
        record["messages"] = kwargs.get("messages")
    global _stopped
    if _stopped is not None:
        raise ApiStop(_stopped)
    trace = current_trace()
    start = time.time()
    try:
        response = litellm.completion(**kwargs)
    except Exception as e:
        record.update(error=api_check.redact(repr(e))[:2000], seconds=round(time.time() - start, 2))
        if trace is not None:
            trace.add(record)
        reason = _stop_reason(e)
        if reason is not None:
            _stopped = reason
            api_check.write_stop(reason)
            raise ApiStop(reason) from e
        raise
    record["output"] = response.choices[0].message.content
    record["finish_reason"] = getattr(response.choices[0], "finish_reason", None)
    record["seconds"] = round(time.time() - start, 2)
    record.update(_usage(response))
    if trace is not None:
        trace.add(record)
    return response, record


def read_jsonl(path: str) -> List[Dict[str, Any]]:
    """The lines of a JSONL file of the run; a line that does not parse is skipped, and its item runs again.

    docs/reproduction.md, CollabLLM: SFT, llm_api_source, to_be: a stopped job is ended by Slurm, which can cut the
    line it was writing.
    """
    rows = []
    with open(path) as f:
        for line in f:
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return rows


def cut_torn_line(path: str) -> None:
    """Removes a last line without its newline, which a stopped job leaves, before the run appends to the file."""
    if not os.path.exists(path):
        return
    with open(path, "rb+") as f:
        f.seek(0, os.SEEK_END)
        end = f.tell()
        if end == 0:
            return
        f.seek(end - 1)
        if f.read(1) == b"\n":
            return
        pos = end
        while pos > 0:
            step = min(1 << 16, pos)
            pos -= step
            f.seek(pos)
            i = f.read(step).rfind(b"\n")
            if i >= 0:
                f.truncate(pos + i + 1)
                return
        f.truncate(0)
