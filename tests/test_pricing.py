import pytest
from llm.pricing import estimate_cost

def test_cost_matches_hand_calculation():
    # 108 input and 33 output tokens: (108 x 0.15 + 33 x 0.60) / 1,000,000 = 0.000036
    cost = estimate_cost("gpt-4o-mini", 108, 33)
    assert cost == 0.000036

def test_dated_model_name_uses_the_same_price():
    plain = estimate_cost("gpt-4o-mini", 1000, 1000)
    dated = estimate_cost("gpt-4o-mini-2024-06-01", 1000, 1000)
    assert plain == dated

def test_input_and_output_are_prices_differently():
    input_only = estimate_cost("gpt-4o-mini", 1_000_000, 0)
    output_only = estimate_cost("gpt-4o-mini", 0, 1_000_000)
    assert input_only == pytest.approx(0.15)
    assert output_only == pytest.approx(0.60)

def test_zero_tokens_cost_nothing():
    assert estimate_cost("gpt-4o-mini", 0, 0) == 0

def test_unknown_model_returns_none():
    assert estimate_cost("some-new-model", 100, 50) is None

def test_similar_model_does_not_get_the_mini_price():
    assert estimate_cost("gpt-4o", 100, 50) is None
