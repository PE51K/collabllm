"""
collabllm.api_check
~~~~~~~~~~~~~~~~~~~
Asks OpenRouter whether the key can still spend, through the proxy that the API calls use.

docs/reproduction.md (envsynth-interactive-agents, experiments/clarification/
underspecified-multi-turn-task), CollabLLM: SFT, llm_api_source, to_be: "A run stops [...] when a call fails to
connect and a check of the key through the proxy (GET /api/v1/key) fails 3 times 30 s apart. A job also stops when
this check fails before it loads its model, or 3 times in a row 2 minutes apart while it runs".

`check()` returns None when OpenRouter answers through the proxy of HTTPS_PROXY, as LiteLLM's calls go, and the key's
limit and budget are not spent; otherwise the reason. GET /api/v1/key costs nothing. trace.completion runs it after
a connection error; reproduction/jobs/api_guard.py of the experiment runs it before and during each API job.
`write_stop(reason)` writes the stop file that API_STOP_FILE names, which holds the jobs until resume.sh.
No reason contains the key or the proxy address.
"""

from __future__ import annotations

import datetime
import json
import os
import socket
import threading
import time
from typing import Any, Dict, Optional, Tuple
from urllib.parse import urlsplit

import httpx

KEY_URL = "https://openrouter.ai/api/v1/key"
# the exit code of a stopped run in inference.py and eval_abg_coqa.py
EXIT_STOP = 75
ATTEMPTS = 3
WAIT_SECONDS = 30
TIMEOUT_SECONDS = 30
_SECRETS = ("OPENROUTER_API_KEY", "OPENROUTER_PROXY", "HTTPS_PROXY", "https_proxy")


def redact(text: str) -> str:
    """The text without the key and the proxy, which live only in the cluster's ~/.bashrc."""
    for name in _SECRETS:
        value = os.environ.get(name)
        if not value:
            continue
        parts = [value]
        if "://" in value:
            url = urlsplit(value)
            parts += [url.netloc, url.hostname or "", url.password or ""]
        for part in sorted(filter(None, parts), key=len, reverse=True):
            if len(part) >= 4:
                text = text.replace(part, f"<{name}>")
    return text


def check_once(timeout: float = TIMEOUT_SECONDS) -> Tuple[Optional[str], bool, Dict[str, Any]]:
    """One request: the reason or None, whether a retry may pass, and the key's data."""
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        return "OPENROUTER_API_KEY is not set", False, {}
    try:
        r = httpx.get(KEY_URL, headers={"Authorization": f"Bearer {key}"}, timeout=timeout)
    except httpx.HTTPError as e:
        return redact(f"proxy or network: {type(e).__name__}: {e}")[:300], True, {}
    if r.status_code in (401, 403):
        return redact(f"OpenRouter rejects the key: {r.status_code} {r.text}")[:300], False, {}
    data = None
    if r.status_code == 200:
        try:
            data = r.json().get("data") or {}
        except ValueError:
            pass
    if data is None:
        return f"OpenRouter answered {r.status_code} without the key's data", True, {}
    if data.get("limit_remaining") is not None and data["limit_remaining"] <= 0:
        return (f"the key's limit is spent: {data.get('limit')} USD, reset {data.get('limit_reset') or 'never'}",
                False, data)
    budget = data.get("effective_budget") or {}
    if budget.get("remaining_usd") is not None and budget["remaining_usd"] <= 0:
        return (f"the {budget.get('scope')} budget is spent: {budget.get('limit_usd')} USD, resets at "
                f"{budget.get('resets_at') or 'never'}", False, data)
    return None, False, data


def check(attempts: int = ATTEMPTS, wait: float = WAIT_SECONDS) -> Optional[str]:
    """check_once until it passes, up to `attempts` times `wait` s apart; a definite answer ends it at once."""
    reason = None
    for i in range(attempts):
        reason, may_pass, _ = check_once()
        if reason is None or not may_pass:
            return reason
        if i + 1 < attempts:
            time.sleep(wait)
    return reason


_lock = threading.Lock()
_last: Tuple[float, Optional[str]] = (0.0, None)


def check_shared(max_age: float = 60.0) -> Optional[str]:
    """check() once for the threads of a process: a result younger than `max_age` s is reused."""
    global _last
    with _lock:
        if time.time() - _last[0] < max_age:
            return _last[1]
        reason = check()
        _last = (time.time(), reason)
        return reason


def read_stop() -> Optional[Dict[str, Any]]:
    """The stop file of API_STOP_FILE, or None when there is none."""
    path = os.environ.get("API_STOP_FILE")
    if not path or not os.path.exists(path):
        return None
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {"reason": f"unreadable stop file {path}"}


def write_stop(reason: str) -> None:
    """The stop file of API_STOP_FILE, if set; the reason of the first stop stays."""
    path = os.environ.get("API_STOP_FILE")
    if not path:
        return
    job = os.environ.get("SLURM_JOB_ID")
    if os.environ.get("SLURM_ARRAY_JOB_ID"):
        job = f"{os.environ['SLURM_ARRAY_JOB_ID']}_{os.environ.get('SLURM_ARRAY_TASK_ID')}"
    entry = {"time": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
             "reason": redact(reason), "job": job, "host": socket.gethostname()}
    try:
        with open(path, "x") as f:
            json.dump(entry, f, indent=2)
    except FileExistsError:
        pass
