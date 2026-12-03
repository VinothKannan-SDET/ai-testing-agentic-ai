from dataclasses import dataclass

@dataclass
class LLMResult:
    parsed: object
    model: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float

    @property
    def total_tokens(self):
        return self.prompt_tokens + self.completion_tokens
