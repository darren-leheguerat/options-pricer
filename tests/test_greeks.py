"""Tests for the analytical Greeks, mostly against finite differences."""

import pytest

from src.black_scholes import black_scholes_call, black_scholes_put
from src.greeks import delta_call, delta_put, gamma, theta_call, theta_put, vega

SPOT = 100.0
STRIKE = 100.0
TIME_TO_MATURITY = 1.0
RATE = 0.05
VOLATILITY = 0.2

BASE = (SPOT, STRIKE, TIME_TO_MATURITY, RATE, VOLATILITY)


def test_delta_call_matches_reference_value():
    assert delta_call(*BASE) == pytest.approx(0.636831, abs=1e-6)


def test_delta_put_matches_reference_value():
    assert delta_put(*BASE) == pytest.approx(-0.363169, abs=1e-6)


def test_gamma_matches_reference_value():
    assert gamma(*BASE) == pytest.approx(0.018762, abs=1e-6)


def test_vega_matches_reference_value():
    assert vega(*BASE) == pytest.approx(37.5240, abs=1e-4)


def test_theta_call_matches_reference_value():
    assert theta_call(*BASE) == pytest.approx(-6.414, abs=1e-3)


def test_delta_call_matches_finite_difference():
    h = 0.01
    up = black_scholes_call(SPOT + h, STRIKE, TIME_TO_MATURITY, RATE, VOLATILITY)
    down = black_scholes_call(SPOT - h, STRIKE, TIME_TO_MATURITY, RATE, VOLATILITY)
    assert delta_call(*BASE) == pytest.approx((up - down) / (2 * h), rel=1e-6)


def test_delta_put_matches_finite_difference():
    h = 0.01
    up = black_scholes_put(SPOT + h, STRIKE, TIME_TO_MATURITY, RATE, VOLATILITY)
    down = black_scholes_put(SPOT - h, STRIKE, TIME_TO_MATURITY, RATE, VOLATILITY)
    assert delta_put(*BASE) == pytest.approx((up - down) / (2 * h), rel=1e-6)


def test_gamma_matches_finite_difference():
    h = 0.5
    up = black_scholes_call(SPOT + h, STRIKE, TIME_TO_MATURITY, RATE, VOLATILITY)
    mid = black_scholes_call(*BASE)
    down = black_scholes_call(SPOT - h, STRIKE, TIME_TO_MATURITY, RATE, VOLATILITY)
    assert gamma(*BASE) == pytest.approx((up - 2 * mid + down) / h**2, rel=1e-4)


def test_vega_matches_finite_difference():
    h = 1e-4
    up = black_scholes_call(SPOT, STRIKE, TIME_TO_MATURITY, RATE, VOLATILITY + h)
    down = black_scholes_call(SPOT, STRIKE, TIME_TO_MATURITY, RATE, VOLATILITY - h)
    assert vega(*BASE) == pytest.approx((up - down) / (2 * h), rel=1e-6)


def test_theta_call_matches_finite_difference():
    h = 1e-4
    later = black_scholes_call(SPOT, STRIKE, TIME_TO_MATURITY + h, RATE, VOLATILITY)
    earlier = black_scholes_call(SPOT, STRIKE, TIME_TO_MATURITY - h, RATE, VOLATILITY)
    assert theta_call(*BASE) == pytest.approx(-(later - earlier) / (2 * h), rel=1e-5)


def test_theta_put_matches_finite_difference():
    h = 1e-4
    later = black_scholes_put(SPOT, STRIKE, TIME_TO_MATURITY + h, RATE, VOLATILITY)
    earlier = black_scholes_put(SPOT, STRIKE, TIME_TO_MATURITY - h, RATE, VOLATILITY)
    assert theta_put(*BASE) == pytest.approx(-(later - earlier) / (2 * h), rel=1e-5)


@pytest.mark.parametrize("spot", [50.0, 100.0, 150.0])
def test_call_delta_lies_between_zero_and_one(spot):
    assert 0.0 < delta_call(spot, STRIKE, TIME_TO_MATURITY, RATE, VOLATILITY) < 1.0


@pytest.mark.parametrize("spot", [50.0, 100.0, 150.0])
def test_put_delta_lies_between_minus_one_and_zero(spot):
    assert -1.0 < delta_put(spot, STRIKE, TIME_TO_MATURITY, RATE, VOLATILITY) < 0.0


def test_call_delta_minus_put_delta_equals_one():
    assert delta_call(*BASE) - delta_put(*BASE) == pytest.approx(1.0)


def test_gamma_is_positive():
    assert gamma(*BASE) > 0.0


def test_gamma_is_highest_near_the_money():
    at_the_money = gamma(100.0, STRIKE, TIME_TO_MATURITY, RATE, VOLATILITY)
    far_above = gamma(140.0, STRIKE, TIME_TO_MATURITY, RATE, VOLATILITY)
    far_below = gamma(60.0, STRIKE, TIME_TO_MATURITY, RATE, VOLATILITY)
    assert at_the_money > far_above
    assert at_the_money > far_below


def test_vega_equals_gamma_times_spot_squared_times_variance():
    assert vega(*BASE) == pytest.approx(
        gamma(*BASE) * SPOT**2 * VOLATILITY * TIME_TO_MATURITY
    )