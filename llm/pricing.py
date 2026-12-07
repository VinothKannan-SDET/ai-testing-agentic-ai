import logging

logger = logging.getLogger(__name__)

# USD per 1 million tokens: (input price, output price)
# Prices from Lesson 5. Confirm them on OpenAI's pricing page before trusting any cost figure.
PRICES = {
    "gpt-4o-mini": (0.15, 0.60),
}

def estimate_cost(model, prompt_tokens, completion_tokens):
    for name, (price_in, price_out) in PRICES.items():
        if model.startswith(name):
            return (prompt_tokens * price_in + completion_tokens * price_out) / 1_000_000
    logger.warning("No price configured for model %s, so cost is unknown", model)
    return None
