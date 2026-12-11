import pytest

@pytest.fixture(autouse=True)
def sleeps(monkeypatch):
    """Replace time.sleep so tests never wiat, and record the delays."""
    recorded = []
    monkeypatch.setattr("llm.retry.time.sleep", recorded.append)
    return recorded