"""
collabllm.api_limit
~~~~~~~~~~~~~~~~~~~
The API errors that stop an evaluation until the limit resets: OpenRouter
answers 402 when the account or the key is out of credits, a key's daily limit
included, and 401 when the key is disabled or missing; LiteLLM raises them as
PaymentRequiredError and AuthenticationError. A connection that fails (the proxy
of the cluster is down or refuses the login) is an APIConnectionError and stops
the evaluation at once; a 429 (RateLimitError) or a timeout stops it when its
caller has no retry left. scripts/engine/evaluate.py then
saves what it has and exits with EXIT_API_LIMIT, and the same command, rerun
by hand, continues.

Variant B on Qwen3.5-4B: the group's OpenRouter key has a limit of $5 a day.
Past it, the accuracy and interactivity judges would retry 50 times, 60 s
apart, and record a failed metric, and PIR's simulated user would answer with
one of PIR's fallback replies. The cluster reaches OpenRouter only through a
proxy, and with the proxy down every call would fail the same way.
"""

from __future__ import annotations

import litellm

STOP_ERRORS = (litellm.PaymentRequiredError, litellm.AuthenticationError, litellm.APIConnectionError)
RETRY_ERRORS = (litellm.RateLimitError, litellm.Timeout)

# sysexits' EX_TEMPFAIL: a temporary failure, after which the command can be rerun
EXIT_API_LIMIT = 75


def stops(error: BaseException, last_attempt: bool = True) -> bool:
    """Whether `error` stops the evaluation: a 401, a 402, or a failed connection at once, a 429 or a timeout when no attempt is left."""
    return isinstance(error, STOP_ERRORS) or (last_attempt and isinstance(error, RETRY_ERRORS))
