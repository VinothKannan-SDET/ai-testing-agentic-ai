from dataclasses import FrozenInstanceError
import pytest
from config import Settings

def test_settings_cannot_be_changes():
    settings = Settings(openai_api_key="test-key")
    with pytest.raises(FrozenInstanceError):
        settings.model = "oops"

def test_missing_key_raises_clear_error():
    settings = Settings(openai_api_key="")
    with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
        settings.require_api_key()

def test_require_api_key_returns_key():
    settings = Settings(openai_api_key="abc")
    assert settings.require_api_key() == "abc"

def test_key_is_not_in_the_printout():
    settings = Settings(openai_api_key="secret-123")
    assert "secret-123" not in repr(settings)