import os
from dotenv import load_dotenv
from openai import OpenAI
import openai

load_dotenv(override=True)

def load_env_variable():
    """Read the API Key and Model name from .env"""
    openai_api_key = os.getenv("OPENAI_API_KEY")
    if not openai_api_key:
        raise SystemExit("OPENAI_API_KEY is missing. Check your .env file.")
    model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    return openai_api_key, model

def make_client(api_key):
    """Create an SDK client. Created once and reused for every request."""
    return OpenAI(api_key=api_key, timeout=30)

def first_request(client, model):
    print("\n--- 1. First request ---")
    response = client.chat.completions.create(
        model=model,
        messages= [{
            "role": "user",
            "content": "Explain a smoke test to a 10-year-old using a cricker analogy",
        }]
    )
    print("Answer:", response.choices[0].message.content)
    print("Usage:", response.usage)
    print("Finish Reason:", response.choices[0].finish_reason)
    print("\nThe some JSON you saw in lesson 1:")
    print(response.model_dump_json(indent=2))

def negative_tests(api_key, model):
    print("\n--- 2. Negative tests ---")
    messages = [{
        "role": "user",
        "content": "hello"
    }]
    cases = [
        ("wrong key", make_client("sk-wrong"), model),
        ("Bad model", make_client(api_key), "gpt-does-not-exist")
    ]
    for label, client, model_name in cases:
        try:
            client.chat.completions.create(model=model_name, messages=messages)
        except openai.APIStatusError as exc:
            print(f"{label}: {type(exc).__name__} | status {exc.status_code} | {exc.message}")

if __name__ == "__main__":
    key, model_name = load_env_variable()
    # client = make_client(key)
    # first_request(client, model_name)
    negative_tests(key, model_name)