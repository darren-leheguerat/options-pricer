"""Tests for the option payoff functions."""

import numpy as np
import pytest

from src.payoffs import call_payoff, put_payoff


@pytest.mark.parametrize(
    "spot, strike, expected",
    [
        (100.0, 90.0, 10.0),   # in the money
        (100.0, 100.0, 0.0),   # at the money
        (100.0, 110.0, 0.0),   # out of the money
    ],
)
def test_call_payoff(spot, strike, expected):
    assert call_payoff(spot, strike) == pytest.approx(expected)


@pytest.mark.parametrize(
    "spot, strike, expected",
    [
        (100.0, 110.0, 10.0),  # in the money
        (100.0, 100.0, 0.0),   # at the money
        (100.0, 90.0, 0.0),    # out of the money
    ],
)
def test_put_payoff(spot, strike, expected):
    assert put_payoff(spot, strike) == pytest.approx(expected)


def test_payoffs_accept_numpy_arrays():
    spots = np.array([80.0, 100.0, 120.0])
    np.testing.assert_allclose(call_payoff(spots, 100.0), [0.0, 0.0, 20.0])
    np.testing.assert_allclose(put_payoff(spots, 100.0), [20.0, 0.0, 0.0])


def test_payoffs_are_never_negative():
    spots = np.linspace(1.0, 200.0, 50)
    assert np.all(call_payoff(spots, 100.0) >= 0.0)
    assert np.all(put_payoff(spots, 100.0) >= 0.0)