"""Plot the convergence of the Monte Carlo call price towards Black-Scholes."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from src.black_scholes import black_scholes_call
from src.monte_carlo import monte_carlo_call

SPOT = 100.0
STRIKE = 100.0
TIME_TO_MATURITY = 1.0
RATE = 0.05
VOLATILITY = 0.2
SEED = 42

FIGURES_DIRECTORY = Path("figures")
OUTPUT_FILE = FIGURES_DIRECTORY / "convergence.png"


def main():
    rng = np.random.default_rng(SEED)
    sample_sizes = np.logspace(2, 5.7, 25).astype(int)

    prices = []
    standard_errors = []
    for n_paths in sample_sizes:
        result = monte_carlo_call(
            SPOT, STRIKE, TIME_TO_MATURITY, RATE, VOLATILITY, n_paths, rng
        )
        prices.append(result.price)
        standard_errors.append(result.standard_error)

    prices = np.array(prices)
    standard_errors = np.array(standard_errors)
    exact_price = black_scholes_call(SPOT, STRIKE, TIME_TO_MATURITY, RATE, VOLATILITY)

    plt.figure(figsize=(10, 6))
    plt.plot(sample_sizes, prices, marker="o", markersize=4, label="Monte Carlo estimate")
    plt.fill_between(
        sample_sizes,
        prices - 1.96 * standard_errors,
        prices + 1.96 * standard_errors,
        alpha=0.3,
        label="95% confidence interval",
    )
    plt.axhline(
        exact_price,
        color="red",
        linestyle="--",
        label=f"Black-Scholes price ({exact_price:.4f})",
    )
    plt.xscale("log")
    plt.title("Monte Carlo convergence towards the Black-Scholes call price")
    plt.xlabel("Number of simulated paths (log scale)")
    plt.ylabel("Call price")
    plt.legend()
    plt.grid(alpha=0.3)

    FIGURES_DIRECTORY.mkdir(exist_ok=True)
    plt.savefig(OUTPUT_FILE, dpi=150, bbox_inches="tight")
    print(f"Figure saved to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()