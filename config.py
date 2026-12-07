import os
from dataclasses import dataclass, field
from dotenv import load_dotenv

load_dotenv(override=True)

@dataclass(frozen=True)
class Settings:
    openai_api_key: str = field(default=os.getenv("OPENAI_API_KEY", ""), repr=False)
    model: str = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    timeout_seconds: int = 30
    temperature: float = 0.0
    max_attempts: int = 3
    base_delay: float = 1.0
    jitter: float = 0.5

    def require_api_key(self):
        if not self.openai_api_key:
            raise RuntimeError("OPENAI_API_KEY is missing. Check your .env file.")
        return self.openai_api_key

settings = Settings()