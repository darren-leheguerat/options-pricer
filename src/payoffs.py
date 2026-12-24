"""Payoff functions for European call and put options at maturity."""

import numpy as np


def call_payoff(spot, strike):
    """Payoff of a European call option at maturity.

    Parameters
    ----------
    spot : float or numpy.ndarray
        Price of the underlying at maturity.
    strike : float
        Strike price of the option.

    Returns
    -------
    float or numpy.ndarray
        max(spot - strike, 0), with the same shape as `spot`.
    """
    return np.maximum(spot - strike, 0.0)


def put_payoff(spot, strike):
    """Payoff of a European put option at maturity.

    Parameters
    ----------
    spot : float or numpy.ndarray
        Price of the underlying at maturity.
    strike : float
        Strike price of the option.

    Returns
    -------
    float or numpy.ndarray
        max(strike - spot, 0), with the same shape as `spot`.
    """
    return np.maximum(strike - spot, 0.0)