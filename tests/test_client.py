from types import SimpleNamespace

import pytest
from pydantic import BaseModel
import httpx
import openai
from config import Settings, settings
from llm.client import LLMClient
from llm.errors import LLMError, LLMRefusalError
from llm.result import LLMResult

MESSAGES = [{"role": "user", "content": "hi"}]

URL = "https://api.openai.com/v1/chat/completions"


def connection_error():
    return openai.APIConnectionError(request=httpx.Request("POST", URL))


def auth_error():
    response = httpx.Response(401, request=httpx.Request("POST", URL))
    return openai.AuthenticationError("bad key", response=response, body=None)


@pytest.fixture(autouse=True)
def sleeps(monkeypatch):
    """Replace time.sleep so tests never wait, and record the delays."""
    recorded = []
    monkeypatch.setattr("llm.retry.time.sleep", recorded.append)
    return recorded


class Answer(BaseModel):
    verdict: str


def make_response(parsed=None, refusal=None, prompt_tokens=108,
                  completion_tokens=33, model="gpt-4o-mini-2024-07-18"):
    """Build a fake SDK response with only the fields our code reads."""
    message = SimpleNamespace(parsed=parsed, refusal=refusal)
    return SimpleNamespace(
        choices=[SimpleNamespace(message=message)],
        usage=SimpleNamespace(prompt_tokens=prompt_tokens, completion_tokens=completion_tokens),
        model=model,
    )


class FakeSDK:
    """Looks like the SDK client: sdk.chat.completions.parse(...)."""

    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.calls = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(parse=self._parse))

    def _parse(self, **kwargs):
        self.calls.append(kwargs)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def good_response(**options):
    return make_response(parsed=Answer(verdict="pass"), **options)


def test_generate_returns_parsed_answer():
    sdk = FakeSDK([good_response()])
    print(sdk)
    result = LLMClient(sdk=sdk).generate(MESSAGES, Answer)
    assert isinstance(result, LLMResult)
    assert result.parsed.verdict == "pass"


def test_generate_records_tokens_model_and_attempts():
    sdk = FakeSDK([good_response()])
    result = LLMClient(sdk=sdk).generate(MESSAGES, Answer)
    assert result.prompt_tokens == 108
    assert result.completion_tokens == 33
    assert result.total_tokens == 141
    assert result.model == "gpt-4o-mini-2024-07-18"
    assert result.attempts == 1


def test_generate_calculates_cost():
    sdk = FakeSDK([good_response()])
    result = LLMClient(sdk=sdk).generate(MESSAGES, Answer)
    assert result.cost_usd == pytest.approx(0.000036)


def test_unknown_model_gives_no_cost():
    sdk = FakeSDK([good_response(model="some-new-model")])
    result = LLMClient(sdk=sdk).generate(MESSAGES, Answer)
    assert result.cost_usd is None


def test_refusal_raises_refusal_error():
    sdk = FakeSDK([make_response(refusal="I can't help with that")])
    with pytest.raises(LLMRefusalError, match="can't help"):
        LLMClient(sdk=sdk).generate(MESSAGES, Answer)


def test_missing_parsed_output_raises_error():
    sdk = FakeSDK([make_response(parsed=None)])
    with pytest.raises(LLMError, match="no parsed output"):
        LLMClient(sdk=sdk).generate(MESSAGES, Answer)


def test_refusal_is_not_retried():
    sdk = FakeSDK([make_response(refusal="no")])
    with pytest.raises(LLMRefusalError):
        LLMClient(sdk=sdk).generate(MESSAGES, Answer)
    assert len(sdk.calls) == 1


def test_generate_sends_expected_arguments():
    sdk = FakeSDK([good_response()])
    LLMClient(sdk=sdk).generate(MESSAGES, Answer)
    sent = sdk.calls[0]
    assert sent["messages"] == MESSAGES
    assert sent["response_format"] is Answer
    assert sent["model"] == settings.model
    assert sent["temperature"] == settings.temperature


def test_default_client_builds_the_real_sdk(monkeypatch):
    monkeypatch.setattr("llm.client.settings", Settings(openai_api_key="test-key"))
    client = LLMClient()
    assert client._sdk is not None


def test_default_client_needs_an_api_key(monkeypatch):
    monkeypatch.setattr("llm.client.settings", Settings(openai_api_key=""))
    with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
        LLMClient()

def test_generate_retries_then_succeeds():
    sdk = FakeSDK([connection_error(), good_response()])
    result = LLMClient(sdk=sdk).generate(MESSAGES, Answer)
    assert result.parsed.verdict == "pass"
    assert result.attempts == 2
    assert len(sdk.calls) == 2


def test_generate_gives_up_after_max_attempts():
    outcomes = [connection_error() for _ in range(settings.max_attempts)]
    sdk = FakeSDK(outcomes)
    with pytest.raises(openai.APIConnectionError):
        LLMClient(sdk=sdk).generate(MESSAGES, Answer)
    assert len(sdk.calls) == settings.max_attempts


def test_generate_does_not_retry_auth_error():
    sdk = FakeSDK([auth_error()])
    with pytest.raises(openai.AuthenticationError):
        LLMClient(sdk=sdk).generate(MESSAGES, Answer)
    assert len(sdk.calls) == 1


def test_each_retry_sends_the_same_request():
    sdk = FakeSDK([connection_error(), good_response()])
    LLMClient(sdk=sdk).generate(MESSAGES, Answer)
    assert sdk.calls[0] == sdk.calls[1]


def test_configured_max_attempts_is_respected(monkeypatch):
    monkeypatch.setattr("llm.client.settings", Settings(openai_api_key="k", max_attempts=2))
    sdk = FakeSDK([connection_error(), connection_error(), good_response()])
    with pytest.raises(openai.APIConnectionError):
        LLMClient(sdk=sdk).generate(MESSAGES, Answer)
    assert len(sdk.calls) == 2


def test_configured_delays_reach_the_retry(monkeypatch, sleeps):
    monkeypatch.setattr(
        "llm.client.settings",
        Settings(openai_api_key="k", base_delay=2.0, jitter=0.0),
    )
    sdk = FakeSDK([connection_error(), connection_error(), good_response()])
    LLMClient(sdk=sdk).generate(MESSAGES, Answer)
    assert sleeps == [2.0, 4.0]


def test_real_sdk_client_has_its_own_retries_off(monkeypatch):
    monkeypatch.setattr("llm.client.settings", Settings(openai_api_key="test-key"))
    client = LLMClient()
    assert client._sdk.max_retries == 0

