"""Tests for the Black-Scholes pricing functions."""

import numpy as np
import pytest

from src.black_scholes import black_scholes_call, black_scholes_put


def test_call_matches_reference_value():
    price = black_scholes_call(100.0, 100.0, 1.0, 0.05, 0.2)
    assert price == pytest.approx(10.4506, abs=1e-4)


def test_put_matches_reference_value():
    price = black_scholes_put(100.0, 100.0, 1.0, 0.05, 0.2)
    assert price == pytest.approx(5.5735, abs=1e-4)


@pytest.mark.parametrize(
    "spot, strike, time_to_maturity, rate, volatility",
    [
        (100.0, 100.0, 1.0, 0.05, 0.20),
        (120.0, 90.0, 0.5, 0.02, 0.35),
        (80.0, 110.0, 2.0, 0.01, 0.15),
    ],
)
def test_put_call_parity(spot, strike, time_to_maturity, rate, volatility):
    call = black_scholes_call(spot, strike, time_to_maturity, rate, volatility)
    put = black_scholes_put(spot, strike, time_to_maturity, rate, volatility)
    forward_value = spot - strike * np.exp(-rate * time_to_maturity)
    assert call - put == pytest.approx(forward_value)


def test_deep_in_the_money_call_behaves_like_a_forward():
    call = black_scholes_call(1000.0, 100.0, 1.0, 0.05, 0.2)
    assert call == pytest.approx(1000.0 - 100.0 * np.exp(-0.05))


def test_deep_out_of_the_money_call_is_worthless():
    call = black_scholes_call(10.0, 100.0, 1.0, 0.05, 0.2)
    assert call == pytest.approx(0.0, abs=1e-6)


def test_call_price_increases_with_volatility():
    low_vol_price = black_scholes_call(100.0, 100.0, 1.0, 0.05, 0.20)
    high_vol_price = black_scholes_call(100.0, 100.0, 1.0, 0.05, 0.30)
    assert high_vol_price > low_vol_price


def test_invalid_inputs_raise_value_error():
    with pytest.raises(ValueError):
        black_scholes_call(100.0, 100.0, 0.0, 0.05, 0.2)
    with pytest.raises(ValueError):
        black_scholes_put(100.0, 100.0, 1.0, 0.05, 0.0) 