"""Cox-Ross-Rubinstein binomial tree pricing for European and American options."""

import numpy as np

from src.payoffs import call_payoff, put_payoff


def _binomial_price(
    spot, strike, time_to_maturity, rate, volatility, n_steps, payoff, allow_early_exercise
):
    """Price an option on a Cox-Ross-Rubinstein tree by backward induction.

    Parameters
    ----------
    spot, strike, time_to_maturity, rate, volatility : float
        Pricing parameters, in the usual project order.
    n_steps : int
        Number of time steps in the tree, strictly positive.
    payoff : callable
        Payoff function taking (prices, strike), such as `call_payoff`.
    allow_early_exercise : bool
        If True, the holder may exercise at any node (American exercise).

    Returns
    -------
    float
        Present value of the option.

    Raises
    ------
    ValueError
        If `n_steps` is not a strictly positive integer.
    """
    if not isinstance(n_steps, (int, np.integer)) or n_steps < 1:
        raise ValueError("n_steps must be a strictly positive integer.")

    dt = time_to_maturity / n_steps
    up = np.exp(volatility * np.sqrt(dt))
    down = 1.0 / up
    risk_neutral_probability = (np.exp(rate * dt) - down) / (up - down)
    discount = np.exp(-rate * dt)

    up_moves = np.arange(n_steps + 1)
    terminal_prices = spot * up**up_moves * down ** (n_steps - up_moves)
    values = payoff(terminal_prices, strike)

    for step in range(n_steps - 1, -1, -1):
        values = discount * (
            risk_neutral_probability * values[1:]
            + (1.0 - risk_neutral_probability) * values[:-1]
        )
        if allow_early_exercise:
            up_moves = np.arange(step + 1)
            prices = spot * up**up_moves * down ** (step - up_moves)
            values = np.maximum(values, payoff(prices, strike))

    return float(values[0])


def binomial_european_call(spot, strike, time_to_maturity, rate, volatility, n_steps):
    """Binomial tree price of a European call option."""
    return _binomial_price(
        spot, strike, time_to_maturity, rate, volatility, n_steps,
        payoff=call_payoff, allow_early_exercise=False,
    )


def binomial_european_put(spot, strike, time_to_maturity, rate, volatility, n_steps):
    """Binomial tree price of a European put option."""
    return _binomial_price(
        spot, strike, time_to_maturity, rate, volatility, n_steps,
        payoff=put_payoff, allow_early_exercise=False,
    )


def binomial_american_call(spot, strike, time_to_maturity, rate, volatility, n_steps):
    """Binomial tree price of an American call option.

    With no dividends this equals the European price: early exercise is never
    optimal, since exercising forfeits both the remaining downside protection
    and the interest earned on the strike until maturity.
    """
    return _binomial_price(
        spot, strike, time_to_maturity, rate, volatility, n_steps,
        payoff=call_payoff, allow_early_exercise=True,
    )


def binomial_american_put(spot, strike, time_to_maturity, rate, volatility, n_steps):
    """Binomial tree price of an American put option."""
    return _binomial_price(
        spot, strike, time_to_maturity, rate, volatility, n_steps,
        payoff=put_payoff, allow_early_exercise=True,
    )