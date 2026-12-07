import logging
import httpx
import openai

from llm.retry import call_with_retry

logging.basicConfig(level=logging.INFO)
URL = "https://api.openai.com/v1/chat/completions"

def connection_error():
    return openai.APIConnectionError(request=httpx.Request("POST", URL))

def auth_error():
    response = httpx.Response(401, request=httpx.Request("POST", URL))
    return openai.AuthenticationError("bad key", response=response, body=None)

def make_flaky(failures, error_factory):
    state = {"calls": 0}

    def call():
        state["calls"] += 1
        if state["calls"] <= failures:
            raise error_factory()
        return "OK"

    return call

scenarios = [
    ("Fails twice, then works", make_flaky(2, connection_error)),
    ("Wrong key (401)", make_flaky(99, auth_error)),
    ("Always fails", make_flaky(99, connection_error)),
]

for label, func in scenarios:
    print(f"\n{label}")
    try:
        result, attempts = call_with_retry(func, base_delay=0.1, jitter=0.0)
        print(f"result={result} attempts={attempts}")
    except openai.OpenAIError as exc:
        print(f" raise {type(exc).__name__}")
        