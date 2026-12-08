import time
from openai import OpenAI
from config import settings
from llm.errors import LLMError, LLMRefusalError
from llm.result import LLMResult
from llm.pricing import estimate_cost
from llm.retry import call_with_retry

class LLMClient:
    def __init__(self, sdk=None):
        if sdk is None:
            sdk = OpenAI(
                api_key=settings.require_api_key(),
                timeout=settings.timeout_seconds,
                max_retries=0,
            )
        self._sdk = sdk

    def chat(self, messages):
        response = self._sdk.chat.completions.create(
            model=settings.model,
            messages=messages,
        )
        return response.choices[0].message.content

    def generate(self, messages, schema):
        start = time.perf_counter()
        response, attempts = call_with_retry(
            lambda: self._sdk.chat.completions.parse(
                model=settings.model,
                temperature=settings.temperature,
                messages=messages,
                response_format=schema,
            ),
            max_attempts=settings.max_attempts,
            base_delay=settings.base_delay,
            jitter=settings.jitter,
        )
        latency_ms = (time.perf_counter() - start) * 1000
       
        message = response.choices[0].message
        if message.refusal:
            raise LLMRefusalError(message.refusal)
        if message.parsed is None:
            raise LLMError("The model returned no parsed output.")
        
        return LLMResult(
            parsed=message.parsed,
            model=response.model,
            prompt_tokens=response.usage.prompt_tokens,
            completion_tokens=response.usage.completion_tokens,
            latency_ms=latency_ms,
            cost_usd=estimate_cost(
                response.model, response.usage.prompt_tokens, response.usage.completion_tokens
            ),
            attempts=attempts,
        )