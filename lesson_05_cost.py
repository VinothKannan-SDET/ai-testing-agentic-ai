import os
import time
import tiktoken
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv(override=True)

# USD per 1 million tokens: (input, output). Check OpenAI's pricing page before trusting these.
PRICES = {"gpt-4o-mini": (0.15, 0.60)}
USD_TO_INR = 90.00

def load_env_variable():
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise SystemExit("OPENAI_API_KEY is missing. Check your .env file.")
    model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    return api_key, model


def make_client(api_key):
    return OpenAI(api_key=api_key, timeout=30)

def get_encoding(model):
    try:
        return tiktoken.encoding_for_model(model)
    except KeyError:
        return tiktoken.get_encoding("o200k_base")

def timed_call(client, model, messages, **options):
    """Make one call and return (response, latency in milliseconds)"""
    start = time.perf_counter()
    response = client.chat.completions.create(model=model, messages=messages, **options)
    latency = time.perf_counter() - start
    return response, latency * 1000

def estimate_cost(model, prompt_tokens, completion_tokens):
    """Estimated cost in USD. Fails loudly if we have no price for the model."""
    for name, (price_in, price_out) in PRICES.items():
        if model.startswith(name):
            return (prompt_tokens * price_in + completion_tokens * price_out) / 1_000_000
    raise ValueError(f"No price configured for model {model}")
    
# ---------------------------------------------------------------- Stage 1
def stage_1_tokens(model):
    print("\n--- Stage 1: what is a token? ---")
    encoding = get_encoding(model)
    samples = [
        ("Single word", "Hello"),
        ("English sentence", "Smoke testing verifies the build is stable."),
        ("HTTP error text", "POST /booking returned 500 Internal Server Error"),
        ("Assertion error", "AssertionError: assert 500 == 200"),
        ("JSON", '{"firstname": "John", "totalprice": 111}'),
        ("Tamil sentence", "இது ஒரு சோதனை"),
    ]
    for label, text in samples:
        tokens = encoding.encode(text)
        print(f"{label:17} | {len(text):3} chars | {len(text.split()):2} words | {len(tokens):3} tokens")

    pieces = [encoding.decode([t]) for t in encoding.encode("Smoke testing verifies the build.")]
    print("\nHow one sentence is split:", pieces)

# ---------------------------------------------------------------- Stage 2
def stage_2_usage(client, model):
    print("\n--- Stage 2: Usage from real calls ---")
    prompts = [
        "Reply with only the word: ready",
        "Explain what a smoke test is in about 40 words.",
    ]
    for prompt in prompts:
        response, _ = timed_call(client, model, [{"role": "user", "content": prompt}])
        u = response.usage
        print(f"prompt={u.prompt_tokens:4} completion={u.completion_tokens:4} total={u.total_tokens:4} | {prompt}")

    local_count = len(get_encoding(model).encode(prompts[0]))
    print(f"\ntiktoken counts the first prompt as {local_count} tokens. The API reported more.")

    print("\nCutting the answer short with max_completion_tokens=20:")
    response, _ = timed_call(client, model,
                             [{"role": "user", "content": prompts[1]}],
                             max_completion_tokens=20)
    print("Answer:", response.choices[0].message.content)
    print("completion_tokens:", response.usage.completion_tokens,
          "| finish_reason:", response.choices[0].finish_reason)

# ---------------------------------------------------------------- Stage 3
def stage_3_cost(model):
    print("\n--- Stage 3: cost, by hand and in code ---")
    prompt_tokens, completion_tokens = 20, 100
    by_hand = (prompt_tokens * 0.15 + completion_tokens * 0.60) / 1_000_000
    print(f"One call ({prompt_tokens} in, {completion_tokens} out): ${by_hand:.6f}")
    print(f"Function agrees: {estimate_cost(model, prompt_tokens, completion_tokens) == by_hand}")

    per_call = estimate_cost(model, prompt_tokens, completion_tokens)
    print(f"1,000 such calls: ${per_call * 1000:.4f} = Rs {per_call * 1000 * USD_TO_INR:.2f}")

    # A made-up agent run: 10 model calls, each with an 800-token prompt and a 150-token answer
    per_run = 10 * estimate_cost(model, 800, 150)
    print(f"\nOne agent run (10 calls x 800 in, 150 out): ${per_run:.5f}")
    print(f"1,000 agent runs: ${per_run * 1000:.2f} = Rs {per_run * 1000 * USD_TO_INR:.2f}")

# ---------------------------------------------------------------- Stage 4
def stage_4_history_growth(client, model):
    print("\n--- Stage 4: a conversation costs more every turn ---")
    messages = [{"role": "system", "content": "You are a QA assistant. Keep every answer under 10 words."}]
    questions = [
        "What is a smoke test?",
        "How is it different from a sanity test?",
        "Give one API example.",
        "And one UI example.",
        "Which should run first in CI?",
    ]
    total_cost = 0.0
    for turn, question in enumerate(questions, start=1):
        messages.append({"role": "user", "content": question})
        response, _ = timed_call(client, model, messages)
        messages.append({"role": "assistant", "content": response.choices[0].message.content})
        u = response.usage
        cost = estimate_cost(model, u.prompt_tokens, u.completion_tokens)
        total_cost += cost
        print(f"turn {turn}: prompt={u.prompt_tokens:4} completion={u.completion_tokens:3} cost=${cost:.6f}")
    print(f"Total for 5 turns: ${total_cost:.6f}")

# ---------------------------------------------------------------- Stage 5
def stage_5_latency(client, model):
    print("\n--- Stage 5: latency ---")
    cases = [
        ("Very short answer", "Reply with only the word: ready"),
        ("About 100 words", "Explain what a smoke test is in about 100 words."),
        ("About 300 words", "Explain what a smoke test is in about 300 words."),
    ]
    for label, prompt in cases:
        times = []
        for _ in range(3):
            response, ms = timed_call(client, model, [{"role": "user", "content": prompt}])
            times.append(round(ms))
        print(f"{label:18} | completion_tokens={response.usage.completion_tokens:4} | ms per run: {times}")

# ---------------------------------------------------------------- Stage 6
def measure_call(client, model, messages):
    """One call, with everything we want to know about it."""
    response, latency_ms = timed_call(client, model, messages)
    u = response.usage
    return {
        "answer": response.choices[0].message.content,
        "prompt_tokens": u.prompt_tokens,
        "completion_tokens": u.completion_tokens,
        "cost_usd": estimate_cost(model, u.prompt_tokens, u.completion_tokens),
        "latency_ms": latency_ms,
    }


def stage_6_measure(client, model):
    print("\n--- Stage 6: everything in one place ---")
    result = measure_call(client, model,
                          [{"role": "user", "content": "Name three kinds of software testing."}])
    print("Answer :", result["answer"])
    print(f"Tokens : {result['prompt_tokens']} in, {result['completion_tokens']} out")
    print(f"Cost   : ${result['cost_usd']:.6f}")
    print(f"Latency: {result['latency_ms']:.0f} ms")

if __name__ == "__main__":
    key, model_name = load_env_variable()
    client = make_client(key)
    # stage_1_tokens(model_name)
    # stage_2_usage(client, model_name)
    # stage_3_cost(model_name)
    # stage_4_history_growth(client, model_name)
    # stage_5_latency(client, model_name)
    stage_6_measure(client, model_name)