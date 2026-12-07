from dataclasses import dataclass

@dataclass
class LLMResult:
    parsed: object
    model: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float
    cost_usd: float | None = None
    attempts: int = 1

    @property
    def total_tokens(self):
        return self.prompt_tokens + self.completion_tokens
