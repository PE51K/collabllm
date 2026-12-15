from typing import List
import logging
# docs/reproduction.md, CollabLLM: SFT, trace_logging: every user call goes into the conversation's trace.
from collabllm import trace

from collabllm.prompts import USER_SIMULATOR_PROMPT, COLLABLLM_TERMINATION_SIGNAL
from collabllm.utils.template import parse_messages
from collabllm.utils.extract_json_reliable import extract_json
logger = logging.getLogger(__name__)


class UserSimulator(object):
    def __init__(self, task_desc='', single_turn_prompt='', num_retries=10, **llm_kwargs):
        """
        Initialize the UserSimulator model.
        """
        super().__init__()
        self.task_desc = task_desc
        self.single_turn_prompt = single_turn_prompt
        self.num_retries = num_retries

        self.llm_kwargs = {"temperature": 1.0, "max_tokens": 1024, **llm_kwargs}
        
        assert 'model' in self.llm_kwargs, "Model name must be provided in llm_kwargs"

    def __call__(self, messages: List[dict]):
        
        prompt = USER_SIMULATOR_PROMPT.format(
            task_desc=self.task_desc,
            single_turn_prompt=self.single_turn_prompt,
            chat_history=parse_messages(messages, strip_sys_prompt=True),
            terminal_signal=COLLABLLM_TERMINATION_SIGNAL,
        )
        messages = [{"role": "user", "content": prompt}]

        # fixes: after num_retries replies without the 3 keys, `response` was unbound and the call raised
        # UnboundLocalError; it now raises a RuntimeError that names the cause.
        response = None
        for _ in range(self.num_retries):
            # docs/reproduction.md, CollabLLM: SFT, trace_logging: the call is recorded with its prompt, raw output,
            # tokens and cost; llm_api_source: a stop (a 401, 402 or 403, or a failed proxy) raises trace.ApiStop.
            completion, record = trace.completion(
                "user",
                **self.llm_kwargs,
                messages=messages,
                num_retries=self.num_retries,
            )
            full_response = completion.choices[0].message.content
            try:
                if isinstance(full_response, str):
                    full_response = extract_json(full_response)
            except Exception as e:
                logger.error(f"[UserSimulator] Error extracting JSON: {e}")
                record["parse_error"] = repr(e)[:500]
                continue

            if isinstance(full_response, dict):
                keys = full_response.keys()
                if {'current_answer', 'thought', 'response'}.issubset(keys):
                    response = full_response.pop('response')
                    record["parsed"] = response
                    break
                else:
                    logger.error(f"[UserSimulator] Keys {keys} do not match expected keys. Retrying...")
                    record["parse_error"] = f"keys {sorted(keys)}"
                    continue

        if response is None:
            raise RuntimeError(f"[UserSimulator] no reply with the keys current_answer, thought and response "
                               f"in {self.num_retries} calls")
        return response.strip()
