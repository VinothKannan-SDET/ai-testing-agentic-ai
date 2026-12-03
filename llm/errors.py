class LLMError(Exception):
    """Base class for errors raised by our llm package."""

class LLMRefusalError(LLMError):
    """The model declined to answer."""