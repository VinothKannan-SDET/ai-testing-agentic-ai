import httpx
import openai
import pytest

from llm.retry import call_with_retry, is_retryable

URL = "https://api.openai.com/v1/chat/completions"


def status_error(error_class, status, body=None):
    response = httpx.Response(status, request=httpx.Request("POST", URL))
    return error_class("simulated", response=response, body=body)


def connection_error():
    return openai.APIConnectionError(request=httpx.Request("POST", URL))


def auth_error():
    return status_error(openai.AuthenticationError, 401)


def quota_error():
    return status_error(openai.RateLimitError, 429, {"code": "insufficient_quota"})


class Flaky:
    """A fake call that raises the error `failures` times, then returns 'OK'."""

    def __init__(self, failures, error_factory):
        self.failures = failures
        self.error_factory = error_factory
        self.calls = 0

    def call(self):
        self.calls += 1
        if self.calls <= self.failures:
            raise self.error_factory()
        return "OK"


@pytest.fixture(autouse=True)
def sleeps(monkeypatch):
    """Replace time.sleep so tests never wait, and record the delays."""
    recorded = []
    monkeypatch.setattr("llm.retry.time.sleep", recorded.append)
    return recorded


def test_first_attempt_success():
    result, attempts = call_with_retry(lambda: "OK")
    assert result == "OK"
    assert attempts == 1


def test_retries_transient_error_then_succeeds():
    flaky = Flaky(2, connection_error)
    result, attempts = call_with_retry(flaky.call, max_attempts=3)
    assert result == "OK"
    assert attempts == 3


def test_gives_up_after_max_attempts(sleeps):
    flaky = Flaky(99, connection_error)
    with pytest.raises(openai.APIConnectionError):
        call_with_retry(flaky.call, max_attempts=3)
    assert flaky.calls == 3
    assert len(sleeps) == 2  # no waiting after the last attempt


def test_auth_error_is_not_retried():
    flaky = Flaky(99, auth_error)
    with pytest.raises(openai.AuthenticationError):
        call_with_retry(flaky.call)
    assert flaky.calls == 1


def test_out_of_credit_is_not_retried():
    flaky = Flaky(99, quota_error)
    with pytest.raises(openai.RateLimitError):
        call_with_retry(flaky.call)
    assert flaky.calls == 1


def test_delay_doubles_each_attempt(sleeps):
    flaky = Flaky(3, connection_error)
    call_with_retry(flaky.call, max_attempts=4, base_delay=1.0, jitter=0)
    assert sleeps == [1.0, 2.0, 4.0]


def test_jitter_stays_within_range(sleeps):
    flaky = Flaky(1, connection_error)
    call_with_retry(flaky.call, base_delay=1.0, jitter=0.5)
    assert 1.0 <= sleeps[0] <= 1.5


@pytest.mark.parametrize("factory, expected", [
    pytest.param(connection_error, True, id="connection"),
    pytest.param(lambda: status_error(openai.RateLimitError, 429), True, id="rate_limit"),
    pytest.param(lambda: status_error(openai.InternalServerError, 500), True, id="server_500"),
    pytest.param(auth_error, False, id="auth_401"),
    pytest.param(quota_error, False, id="out_of_credit"),
    pytest.param(lambda: ValueError("x"), False, id="plain_value_error"),
])
def test_is_retryable(factory, expected):
    assert is_retryable(factory()) is expected