"""
asks_question: 1 when the assistant's response asks the user a clarifying
question in place of answering, 0 when it answers. A judge labels the response;
a response that reaches </asking>, PIR's question tag, is 1 without a call.
Abg-CoQA scores these labels against its "ambiguous" labels
(scripts/engine/evaluate.py).

Variant B on Qwen3.5-4B: the protocol tests every approach on Abg-CoQA, and
the CollabLLM code has its data loader but no metric for it.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import litellm

from collabllm.metric import BaseMetric, SingleTurnOrChatMetric
from collabllm.utils.extract_json_reliable import extract_json

ASKS_QUESTION_PROMPT = '''You are labeling the response of an AI assistant to a user's request.

<|The Start of the User's Request|>
{request}
<|The End of the User's Request|>

<|The Start of the Assistant's Response|>
{response}
<|The End of the Assistant's Response|>

Label the response:
  • "question": the response asks the user to clarify what they mean or to give missing information, before or in place of an answer;
  • "answer": the response answers the request, even if it offers further help or asks whether the answer was useful.

Output format (JSON):
{{
    "thought": "<one or two sentences>",
    "label": "<question or answer>"
}}

Your label:
'''


@SingleTurnOrChatMetric.register_metric("asks_question")
class AsksQuestionMetric(BaseMetric):
    def __init__(self, num_retries: int = 10, **llm_kwargs):
        self.num_retries = num_retries
        self.llm_kwargs: Dict[str, Any] = {"temperature": 0.0, **llm_kwargs}

    def score(
        self,
        prompt: str,
        groundtruth: str,
        completion: Optional[str],
        messages: Optional[List[Dict[str, str]]] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> float:
        replies = [m["content"] for m in messages or [] if m["role"] == "assistant"]
        if not replies:
            raise ValueError("the conversation has no assistant message")
        if "</asking>" in replies[-1]:
            return 1.0
        text = litellm.completion(
            **self.llm_kwargs,
            messages=[{"role": "user", "content": ASKS_QUESTION_PROMPT.format(request=prompt, response=replies[-1])}],
            num_retries=self.num_retries,
        ).choices[0].message.content
        label = str(extract_json(text)["label"]).strip().lower()
        if label not in ("question", "answer"):
            raise ValueError(f"unexpected label: {label!r}")
        return float(label == "question")
