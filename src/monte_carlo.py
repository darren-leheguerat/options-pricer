"""Monte Carlo pricing of European options under the Black-Scholes model."""

from typing import NamedTuple

import numpy as np

from src.payoffs import call_payoff, put_payoff


class MonteCarloResult(NamedTuple):
    """Outcome of a Monte Carlo pricing run.

    Attributes
    ----------
    price : float
        Discounted mean payoff across the simulated paths.
    standard_error : float
        Precision of that estimate: sample standard deviation of the
        discounted payoffs divided by the square root of the path count.
    """

    price: float
    standard_error: float

    def confidence_interval(self, z_score=1.96):
        """Return the (lower, upper) bounds of a confidence interval.

        The default z-score of 1.96 gives a 95% interval.
        """
        margin = z_score * self.standard_error
        return self.price - margin, self.price + margin


def simulate_terminal_prices(spot, time_to_maturity, rate, volatility, n_paths, rng):
    """Simulate terminal prices of the underlying under geometric Brownian motion.

    A single step is enough: the payoff of a European option depends only on
    the terminal price, never on the path taken to reach it.

    Parameters
    ----------
    spot, time_to_maturity, rate, volatility : float
        Pricing parameters, in the same order as elsewhere in the project.
    n_paths : int
        Number of simulated paths.
    rng : numpy.random.Generator
        Generator supplied by the caller, so that runs are reproducible.

    Returns
    -------
    numpy.ndarray
        Array of `n_paths` terminal prices.
    """
    drift = (rate - 0.5 * volatility**2) * time_to_maturity
    diffusion = volatility * np.sqrt(time_to_maturity) * rng.standard_normal(n_paths)
    return spot * np.exp(drift + diffusion)


def _discounted_estimate(payoffs, time_to_maturity, rate):
    """Discount a sample of payoffs and measure the precision of their mean."""
    discounted = np.exp(-rate * time_to_maturity) * payoffs
    price = discounted.mean()
    standard_error = discounted.std(ddof=1) / np.sqrt(discounted.size)
    return MonteCarloResult(price, standard_error)


def monte_carlo_call(spot, strike, time_to_maturity, rate, volatility, n_paths, rng):
    """Monte Carlo estimate of a European call price.

    Returns
    -------
    MonteCarloResult
        The estimated price and its standard error.
    """
    terminal_prices = simulate_terminal_prices(
        spot, time_to_maturity, rate, volatility, n_paths, rng
    )
    return _discounted_estimate(call_payoff(terminal_prices, strike), time_to_maturity, rate)


def monte_carlo_put(spot, strike, time_to_maturity, rate, volatility, n_paths, rng):
    """Monte Carlo estimate of a European put price.

    Returns
    -------
    MonteCarloResult
        The estimated price and its standard error.
    """
    terminal_prices = simulate_terminal_prices(
        spot, time_to_maturity, rate, volatility, n_paths, rng
    )
    return _discounted_estimate(put_payoff(terminal_prices, strike), time_to_maturity, rate)