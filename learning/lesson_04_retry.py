import json
import os
from dotenv import load_dotenv
import httpx
from openai import OpenAI
import openai
load_dotenv(override=True)
import random
import time

URL = "https://api.openai.com/v1/chat/completions"
MESSAGES = [
    {
        "role": "user",
        "content": "Say Hello in one sentence"
    }
]

def load_env_variable():
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise SystemExit("OPENAI_API_KEY is missing in .env file.")
    model_name = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    return api_key, model_name

def make_client(api_key, **options):
    return OpenAI(api_key=api_key, **options)

def stage_1_real_failures(api_key, model_name):
    """Trigger four real failures with the SDK's own retries switched off."""
    print("\n--- Stage 1: real failures (SDK retries off) ---")
    cases = [
        ("Wrong Key", make_client("sk-wrong", timeout=30, max_retries=0), model_name),
        ("Bad Model", make_client(api_key, timeout=30, max_retries=0), "gpt-doesn't-exit"),
        ("Tiny time", make_client(api_key, timeout=0.001, max_retries=0), model_name),
        ("Bad Server", make_client(api_key, timeout=30, max_retries=0,
                                   base_url="http://localhost:9/v1"), model_name)
    ]
    collected = []
    for label, client, model in cases:
        try:
            client.chat.completions.create(model=model, messages=MESSAGES)
        except openai.OpenAIError as exc:
            collected.append((label, exc))
            status = getattr(exc, "status_code", None)
            print(f"{label:13} | {type(exc).__name__:22} | {status}")

    print(collected)
    return collected

# ---------------------------------------------------------------- Stage 2
RETRYABLE = (
    openai.APIConnectionError,
    openai.RateLimitError,
    openai.InternalServerError,
)

def is_retryable(exc):
    """Decide whether waiting and trying again could change the outcome."""
    print(exc)
    if not isinstance(exc, RETRYABLE):
        return False
    # Out of credit arrives as a 429, but waiting will not fix it.
    return getattr(exc, "code", None) != "insufficient_quota"


def fake_error(error_class, status, body=None):
    """Build a real SDK exception object for failures we can't trigger on demand."""
    response = httpx.Response(status, request=httpx.Request("POST", URL))
    print(response)
    return error_class("simulated", response=response, body=body)


def stage_2_decide(real_errors):
    print("\n--- Stage 2: which failures are worth retrying? ---")
    simulated = [
        ("Rate limit 429", fake_error(openai.RateLimitError, 429)),
        ("Out of credit", fake_error(openai.RateLimitError, 429, {"code": "insufficient_quota"})),
        ("Server error 500", fake_error(openai.InternalServerError, 500)),
    ]
    for label, exc in real_errors + simulated:
        print(f"{label:17} | {type(exc).__name__:22} | retry? {is_retryable(exc)}")

# ---------------------------------------------------------------- Stage 3 and 4
def call_with_retry(func, max_attempts=3, base_delay=0.0, jitter=0.0):
    """Call func(). On a retryable error, wait and try again, up to max_attempts."""
    attempt = 0
    while True:
        attempt += 1
        try:
            return func()
        except Exception as exc:
            name = type(exc).__name__
            if not is_retryable(exc):
                print(f"  attempt {attempt}: {name} is not retryable, stopping")
                raise
            if attempt >= max_attempts:
                print(f"  attempt {attempt}: {name}, out of attempts, giving up")
                raise
            delay = base_delay * (2 ** (attempt - 1)) + random.uniform(0, jitter)
            print(f"  attempt {attempt}: {name}, waiting {delay:.2f}s then retrying")
            time.sleep(delay)


def make_flaky(failures, error_factory):
    """Return a function that raises `failures` times, then returns 'OK'."""
    state = {"calls": 0}  # a dict, so the inner function can change it

    def call():
        state["calls"] += 1
        if state["calls"] <= failures:
            raise error_factory()
        return "OK"

    return call


def connection_error():
    return openai.APIConnectionError(request=httpx.Request("POST", URL))


def stage_3_retry_loop():
    print("\n--- Stage 3: the retry loop, with no waiting yet ---")
    scenarios = [
        ("Fails twice, then works", make_flaky(2, connection_error)),
        ("Wrong key (401)", make_flaky(99, lambda: fake_error(openai.AuthenticationError, 401))),
        ("Always fails (500)", make_flaky(99, lambda: fake_error(openai.InternalServerError, 500))),
    ]
    for label, func in scenarios:
        print(f"\n{label}:")
        try:
            print("  result:", call_with_retry(func))
        except openai.OpenAIError:
            print("  result: raised to the caller")

def stage_4_backoff():
    print("\n--- Stage 4: waiting between attempts ---")
    print("Delay for attempts 1 to 5 with base_delay=1.0 (no jitter):",
          [1.0 * 2 ** (n - 1) for n in range(1, 6)])

    print("\nSame flaky call, now with exponential backoff and jitter:")
    start = time.perf_counter()
    result = call_with_retry(make_flaky(2, connection_error),
                             max_attempts=4, base_delay=0.5, jitter=0.3)
    print(f"  result: {result} after {time.perf_counter() - start:.1f}s")

# ---------------------------------------------------------------- Stage 5
def stage_5_real_calls(api_key, model):
    print("\n--- Stage 5: real calls ---")
    client = make_client(api_key, timeout=30, max_retries=0)  # we own the retries
    reply = call_with_retry(
        lambda: client.chat.completions.create(model=model, messages=MESSAGES),
        max_attempts=3, base_delay=0.5, jitter=0.3)
    print("Real call through our loop:", reply.choices[0].message.content)

    print("\nSDK built-in retries against a dead server:")
    for retries in (0, 2):
        dead = make_client(api_key, timeout=30, max_retries=retries,
                           base_url="http://localhost:9/v1")
        start = time.perf_counter()
        try:
            dead.chat.completions.create(model=model, messages=MESSAGES)
        except openai.APIConnectionError:
            print(f"  max_retries={retries}: failed after {time.perf_counter() - start:.1f}s")

if __name__ == "__main__":
    api_key, model_name = load_env_variable()
    errors = stage_1_real_failures(api_key, model_name)
    stage_2_decide(errors)
    stage_3_retry_loop()
