"""Tests for the Monte Carlo pricer."""

import numpy as np
import pytest

from src.black_scholes import black_scholes_call, black_scholes_put
from src.monte_carlo import monte_carlo_call, monte_carlo_put, simulate_terminal_prices

SPOT = 100.0
STRIKE = 100.0
TIME_TO_MATURITY = 1.0
RATE = 0.05
VOLATILITY = 0.2
N_PATHS = 200_000
SEED = 42

BASE = (SPOT, STRIKE, TIME_TO_MATURITY, RATE, VOLATILITY)


def test_call_price_is_within_three_standard_errors_of_black_scholes():
    result = monte_carlo_call(*BASE, N_PATHS, np.random.default_rng(SEED))
    exact = black_scholes_call(*BASE)
    assert abs(result.price - exact) < 3 * result.standard_error


def test_put_price_is_within_three_standard_errors_of_black_scholes():
    result = monte_carlo_put(*BASE, N_PATHS, np.random.default_rng(SEED))
    exact = black_scholes_put(*BASE)
    assert abs(result.price - exact) < 3 * result.standard_error


def test_simulated_mean_equals_the_forward_price():
    terminal_prices = simulate_terminal_prices(
        SPOT, TIME_TO_MATURITY, RATE, VOLATILITY, N_PATHS, np.random.default_rng(SEED)
    )
    forward_price = SPOT * np.exp(RATE * TIME_TO_MATURITY)
    assert terminal_prices.mean() == pytest.approx(forward_price, rel=1e-2)


def test_standard_error_halves_when_paths_are_quadrupled():
    small = monte_carlo_call(*BASE, 50_000, np.random.default_rng(SEED))
    large = monte_carlo_call(*BASE, 200_000, np.random.default_rng(SEED))
    assert large.standard_error == pytest.approx(small.standard_error / 2, rel=0.05)


def test_same_seed_gives_the_same_price():
    first = monte_carlo_call(*BASE, N_PATHS, np.random.default_rng(SEED))
    second = monte_carlo_call(*BASE, N_PATHS, np.random.default_rng(SEED))
    assert first.price == second.price


def test_different_seeds_give_different_prices():
    first = monte_carlo_call(*BASE, N_PATHS, np.random.default_rng(1))
    second = monte_carlo_call(*BASE, N_PATHS, np.random.default_rng(2))
    assert first.price != second.price


def test_put_call_parity_holds_on_common_random_numbers():
    call = monte_carlo_call(*BASE, N_PATHS, np.random.default_rng(SEED))
    put = monte_carlo_put(*BASE, N_PATHS, np.random.default_rng(SEED))
    forward_value = SPOT - STRIKE * np.exp(-RATE * TIME_TO_MATURITY)
    assert call.price - put.price == pytest.approx(forward_value, rel=1e-2)


def test_confidence_interval_brackets_the_price():
    result = monte_carlo_call(*BASE, N_PATHS, np.random.default_rng(SEED))
    lower, upper = result.confidence_interval()
    assert lower < result.price < upper
    assert upper - lower == pytest.approx(2 * 1.96 * result.standard_error)