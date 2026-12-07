from llm.client import LLMClient
from typing import Literal
from pydantic import BaseModel
import logging

logging.basicConfig(level=logging.WARNING)

class FailureTriage(BaseModel):
    category: Literal["product_bug", "test_issue", "data_issue", "environment_issue"]
    reason: str 

client = LLMClient()

failure = "NoSuchElementException: Unable to locate element: //button[@id='submit']"

result = client.generate(
    messages=[
        {"role": "system", "content": "You classify automated test failures into exactly one category."},
        {"role": "user", "content": f"Classify this failure: \n{failure}"},
    ],
    schema=FailureTriage,
)

print(type(result.parsed).__name__)
print(result.parsed.category)
print(result.parsed.reason)
print(f"Model  : {result.model}")
print(f"Tokens : {result.prompt_tokens} in, {result.completion_tokens} out, {result.total_tokens} total")
print(f"Latency: {result.latency_ms:.0f} ms")
print(f"Cost   : ${result.cost_usd:.6f}")
print(f"Attempts: {result.attempts}")