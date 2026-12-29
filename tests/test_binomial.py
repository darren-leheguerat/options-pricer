"""Tests for the Cox-Ross-Rubinstein binomial tree."""

import pytest

from src.binomial import (
    binomial_american_call,
    binomial_american_put,
    binomial_european_call,
    binomial_european_put,
)
from src.black_scholes import black_scholes_call, black_scholes_put

SPOT = 100.0
STRIKE = 100.0
TIME_TO_MATURITY = 1.0
RATE = 0.05
VOLATILITY = 0.2

BASE = (SPOT, STRIKE, TIME_TO_MATURITY, RATE, VOLATILITY)


def test_european_call_converges_to_black_scholes():
    assert binomial_european_call(*BASE, 500) == pytest.approx(
        black_scholes_call(*BASE), rel=1e-2
    )


def test_european_put_converges_to_black_scholes():
    assert binomial_european_put(*BASE, 500) == pytest.approx(
        black_scholes_put(*BASE), rel=1e-2
    )


def test_error_shrinks_when_the_number_of_steps_increases():
    exact = black_scholes_call(*BASE)
    coarse_error = abs(binomial_european_call(*BASE, 10) - exact)
    fine_error = abs(binomial_european_call(*BASE, 1000) - exact)
    assert fine_error < coarse_error


def test_american_call_equals_european_call_without_dividends():
    assert binomial_american_call(*BASE, 200) == pytest.approx(
        binomial_european_call(*BASE, 200)
    )


def test_american_put_is_never_worth_less_than_european_put():
    assert binomial_american_put(*BASE, 200) >= binomial_european_put(*BASE, 200)


def test_deep_in_the_money_american_put_is_worth_at_least_its_intrinsic_value():
    spot = 60.0
    strike = 100.0
    intrinsic_value = strike - spot

    american = binomial_american_put(spot, strike, TIME_TO_MATURITY, RATE, VOLATILITY, 500)
    european = binomial_european_put(spot, strike, TIME_TO_MATURITY, RATE, VOLATILITY, 500)

    assert american >= intrinsic_value
    assert european < intrinsic_value
    assert american > european


@pytest.mark.parametrize("n_steps", [0, -5, 10.5])
def test_invalid_step_count_raises_value_error(n_steps):
    with pytest.raises(ValueError):
        binomial_european_call(*BASE, n_steps)