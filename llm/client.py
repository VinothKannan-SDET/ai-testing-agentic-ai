from openai import OpenAI
from config import settings
from llm.errors import LLMError, LLMRefusalError
import time
from llm.result import LLMResult

class LLMClient:
    def __init__(self):
        self._sdk = OpenAI(
            api_key=settings.require_api_key(),
            timeout=settings.timeout_seconds,
        )

    def chat(self, messages):
        response = self._sdk.chat.completions.create(
            model=settings.model,
            messages=messages,
        )
        return response.choices[0].message.content

    def generate(self, messages, schema):
        start = time.perf_counter()
        response = self._sdk.chat.completions.parse(
            model=settings.model,
            temperature=settings.temperature,
            messages=messages,
            response_format=schema,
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
        )