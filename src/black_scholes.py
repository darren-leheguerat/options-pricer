"""Black-Scholes pricing for European call and put options."""

import numpy as np
from scipy.stats import norm


def _d1_d2(spot, strike, time_to_maturity, rate, volatility):
    """Compute the d1 and d2 terms of the Black-Scholes formula.

    Parameters
    ----------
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

    Returns
    -------
    tuple of float
        The pair (d1, d2).

    Raises
    ------
    ValueError
        If `time_to_maturity` or `volatility` is not strictly positive.
    """
    if time_to_maturity <= 0 or volatility <= 0:
        raise ValueError("Time to maturity and volatility must be strictly positive.")

    total_volatility = volatility * np.sqrt(time_to_maturity)
    d1 = (
        np.log(spot / strike) + (rate + 0.5 * volatility**2) * time_to_maturity
    ) / total_volatility
    d2 = d1 - total_volatility
    return d1, d2


def black_scholes_call(spot, strike, time_to_maturity, rate, volatility):
    """Price of a European call option under the Black-Scholes model.

    Parameters
    ----------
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

    Returns
    -------
    float
        Present value of the call option.
    """
    d1, d2 = _d1_d2(spot, strike, time_to_maturity, rate, volatility)
    discount_factor = np.exp(-rate * time_to_maturity)
    return spot * norm.cdf(d1) - strike * discount_factor * norm.cdf(d2)


def black_scholes_put(spot, strike, time_to_maturity, rate, volatility):
    """Price of a European put option under the Black-Scholes model.

    Parameters
    ----------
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

    Returns
    -------
    float
        Present value of the put option.
    """
    d1, d2 = _d1_d2(spot, strike, time_to_maturity, rate, volatility)
    discount_factor = np.exp(-rate * time_to_maturity)
    return strike * discount_factor * norm.cdf(-d2) - spot * norm.cdf(-d1)