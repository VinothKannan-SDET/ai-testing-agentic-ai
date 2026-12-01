import json
import os
from typing import Literal

from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel, ValidationError

load_dotenv(override=True)

CATEGORIES = ["product_bug", "test_issue", "data_issue", "environment_issue"]

FAILURES = [
    "AssertionError: assert 500 == 200 after POST /booking with a valid payload. Response body: Internal Server Error",
    "NoSuchElementException: Unable to locate element: //button[@id='submit'] on the OrangeHRM login page",
    "ConnectionError: HTTPSConnectionPool(host='restful-booker.herokuapp.com'): Max retries exceeded, failed to resolve host",
    "AssertionError: expected firstname 'Jon' but got 'John'. The test data file contains 'Jon'",
]

SYSTEM = (
    "You classify automated test failures into exactly one category: "
    "product_bug, test_issue, data_issue or environment_issue."
)
RUNS = 3


def load_env_variable():
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise SystemExit("OPENAI_API_KEY is missing. Check your .env file.")
    model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    return api_key, model


def make_client(api_key):
    return OpenAI(api_key=api_key, timeout=30)


# ---------------------------------------------------------------- Stage 1
def naive_route(text):
    """Look for the exact category word in the reply. Fragile on purpose."""
    for category in CATEGORIES:
        if category in text:
            return category
    return "NO MATCH"


def stage_1_free_text(client, model):
    print("\n--- Stage 1: free text ---")
    for failure in FAILURES:
        print(f"\nFailure: {failure[:60]}...")
        for run in range(1, RUNS + 1):
            response = client.chat.completions.create(
                model=model,  # no temperature set, so the default (more random) is used
                messages=[
                    {"role": "system", "content": SYSTEM},
                    {"role": "user",
                     "content": f"Classify this failure and give a one-line reason:\n{failure}"},
                ],
            )
            text = response.choices[0].message.content
            print(f"  run {run}: routed={naive_route(text)!r} | reply={text[:80]!r}")


# ---------------------------------------------------------------- Stage 2
def check_json_reply(text):
    """Try to use the reply as JSON and say what went wrong, if anything."""
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return "NOT VALID JSON"
    if not isinstance(data, dict) or "category" not in data:
        return "KEY MISSING"
    if data["category"] not in CATEGORIES:
        return f"BAD VALUE: {data['category']}"
    return data["category"]


def stage_2_json_prompt(client, model):
    print("\n--- Stage 2: asking for JSON in the prompt ---")
    for failure in FAILURES:
        print(f"\nFailure: {failure[:60]}...")
        for run in range(1, RUNS + 1):
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": SYSTEM},
                    {"role": "user",
                     "content": 'Reply with JSON only, using the keys "category" and "reason".\n'
                                f"Failure: {failure}"},
                ],
            )
            text = response.choices[0].message.content
            print(f"  run {run}: {check_json_reply(text)} | reply={text[:70]!r}")


# ---------------------------------------------------------------- Stage 3
class FailureTriage(BaseModel):
    category: Literal["product_bug", "test_issue", "data_issue", "environment_issue"]
    reason: str


def stage_3_pydantic_alone():
    print("\n--- Stage 3: the schema, with no model involved ---")
    good = {"category": "product_bug", "reason": "Server returned 500"}
    print("Good data  :", FailureTriage(**good))

    bad_cases = [
        ("Bad value", {"category": "maybe", "reason": "not sure"}),
        ("Missing field", {"category": "product_bug"}),
    ]
    for label, data in bad_cases:
        try:
            FailureTriage(**data)
        except ValidationError as exc:
            print(f"\n{label}:\n{exc}")


# ---------------------------------------------------------------- Stage 4
ACTIONS = {
    "product_bug": "File a bug for the dev team",
    "test_issue": "Fix the test or locator",
    "data_issue": "Fix the test data",
    "environment_issue": "Check the environment, then re-run",
}


def triage(client, model, failure, schema=FailureTriage, system=SYSTEM):
    response = client.chat.completions.parse(
        model=model,
        temperature=0,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": f"Classify this failure:\n{failure}"},
        ],
        response_format=schema,
    )
    message = response.choices[0].message
    if message.refusal:
        raise SystemExit(f"Model refused: {message.refusal}")
    return message.parsed


def stage_4_parse(client, model):
    print("\n--- Stage 4: structured output with parse ---")
    for failure in FAILURES:
        result = triage(client, model, failure)
        print(f"\nFailure : {failure[:60]}...")
        print(f"Category: {result.category}")
        print(f"Reason  : {result.reason}")
        print(f"Action  : {ACTIONS[result.category]}")


# ---------------------------------------------------------------- Stage 5
class TriageWithEscape(BaseModel):
    category: Literal["product_bug", "test_issue", "data_issue", "environment_issue", "unclear"]
    confidence: Literal["low", "medium", "high"]
    reason: str


def stage_5_break_it(client, model):
    print("\n--- Stage 5: input that does not fit the schema ---")
    odd_input = "Tell me a joke about cricket."

    forced = triage(client, model, odd_input, FailureTriage)
    print("Forced to choose  :", forced)

    escape_system = SYSTEM + " If the text is not a test failure, use the category unclear."
    escaped = triage(client, model, odd_input, TriageWithEscape, escape_system)
    print("With an escape    :", escaped)


if __name__ == "__main__":
    key, model_name = load_env_variable()
    client = make_client(key)

    # stage_1_free_text(client, model_name)
    # stage_2_json_prompt(client, model_name)
    # stage_3_pydantic_alone()
    stage_4_parse(client, model_name)
    stage_5_break_it(client, model_name)