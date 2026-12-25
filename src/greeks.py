"""Analytical Black-Scholes Greeks for European options.

All functions take the same five pricing parameters:

spot : float
    Current price of the underlying asset (S).
strike : float
    Strike price of the option (K).
time_to_maturity : float
    Time to maturity in years (T), strictly positive.
rate : float
    Continuously compounded risk-free rate (r), annualised.
volatility : float
    Volatility of the underlying (sigma), annualised, strictly positive.

Conventions
-----------
Vega is returned per unit of volatility: divide by 100 for the
"per volatility point" figure quoted on trading desks.
Theta is returned per year: divide by 365 for the usual per-day figure.
"""

import numpy as np
from scipy.stats import norm

from src.black_scholes import _d1_d2


def delta_call(spot, strike, time_to_maturity, rate, volatility):
    """Sensitivity of a European call price to the underlying price.

    Returns
    -------
    float
        N(d1), between 0 and 1. Also the number of units of the underlying
        held in the replicating portfolio.
    """
    d1, _ = _d1_d2(spot, strike, time_to_maturity, rate, volatility)
    return norm.cdf(d1)


def delta_put(spot, strike, time_to_maturity, rate, volatility):
    """Sensitivity of a European put price to the underlying price.

    Returns
    -------
    float
        N(d1) - 1, between -1 and 0.
    """
    d1, _ = _d1_d2(spot, strike, time_to_maturity, rate, volatility)
    return norm.cdf(d1) - 1.0


def gamma(spot, strike, time_to_maturity, rate, volatility):
    """Sensitivity of delta to the underlying price.

    Identical for calls and puts: they differ by a forward position, whose
    delta is constant and therefore has no gamma.

    Returns
    -------
    float
        Second derivative of the option price with respect to the spot.
    """
    d1, _ = _d1_d2(spot, strike, time_to_maturity, rate, volatility)
    return norm.pdf(d1) / (spot * volatility * np.sqrt(time_to_maturity))


def vega(spot, strike, time_to_maturity, rate, volatility):
    """Sensitivity of the option price to volatility, per unit of volatility.

    Identical for calls and puts.

    Returns
    -------
    float
        Derivative with respect to sigma. Divide by 100 for the per-point figure.
    """
    d1, _ = _d1_d2(spot, strike, time_to_maturity, rate, volatility)
    return spot * norm.pdf(d1) * np.sqrt(time_to_maturity)


def theta_call(spot, strike, time_to_maturity, rate, volatility):
    """Sensitivity of a European call price to the passage of time, per year.

    Returns
    -------
    float
        Usually negative: a long call loses value as time passes.
    """
    d1, d2 = _d1_d2(spot, strike, time_to_maturity, rate, volatility)
    time_decay = -(spot * norm.pdf(d1) * volatility) / (2.0 * np.sqrt(time_to_maturity))
    rate_effect = -rate * strike * np.exp(-rate * time_to_maturity) * norm.cdf(d2)
    return time_decay + rate_effect


def theta_put(spot, strike, time_to_maturity, rate, volatility):
    """Sensitivity of a European put price to the passage of time, per year.

    Returns
    -------
    float
        The rate term has the opposite sign to the call: holding a put means
        receiving the strike later, which the discounting works in your favour.
    """
    d1, d2 = _d1_d2(spot, strike, time_to_maturity, rate, volatility)
    time_decay = -(spot * norm.pdf(d1) * volatility) / (2.0 * np.sqrt(time_to_maturity))
    rate_effect = rate * strike * np.exp(-rate * time_to_maturity) * norm.cdf(-d2)
    return time_decay + rate_effect