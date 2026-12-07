import logging
import random
import time
import openai

logger = logging.getLogger(__name__)

RETRYABLE = (
    openai.APIConnectionError,
    openai.RateLimitError,
    openai.InternalServerError,
)

def is_retryable(exc):
    if not isinstance(exc, RETRYABLE):
        return False
    return getattr(exc, "code", None) != "insufficient_quota"

def call_with_retry(func, max_attempts=2, base_delay=1.0, jitter=0.5):
    attempt = 0
    while True:
        attempt += 1
        try:
            return func(), attempt
        except Exception as exc:
            if not is_retryable(exc) or attempt >= max_attempts:
                raise
            delay = base_delay * (2 ** (attempt - 1)) + random.uniform(0, jitter)
            logger.warning(
                "%s on attempt %d of %d, retrying in %.1fs",
                type(exc).__name__, attempt, max_attempts, delay
            )
            time.sleep(delay)