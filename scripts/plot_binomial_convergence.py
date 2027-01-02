"""Plot the convergence of the CRR binomial price towards Black-Scholes."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from src.binomial import binomial_european_call
from src.black_scholes import black_scholes_call

SPOT = 100.0
STRIKE = 100.0
TIME_TO_MATURITY = 1.0
RATE = 0.05
VOLATILITY = 0.2

BASE = (SPOT, STRIKE, TIME_TO_MATURITY, RATE, VOLATILITY)

FIGURES_DIRECTORY = Path("figures")
OUTPUT_FILE = FIGURES_DIRECTORY / "binomial_convergence.png"


def main():
    step_counts = np.arange(10, 301)
    prices = np.array([binomial_european_call(*BASE, int(n)) for n in step_counts])
    averaged_prices = (prices[:-1] + prices[1:]) / 2.0
    exact_price = black_scholes_call(*BASE)

    fig, axis = plt.subplots(figsize=(10, 6))
    axis.plot(step_counts, prices, linewidth=1, label="Binomial price")
    axis.plot(
        step_counts[1:],
        averaged_prices,
        linewidth=1.5,
        label="Average of two consecutive step counts",
    )
    axis.axhline(
        exact_price,
        color="red",
        linestyle="--",
        label=f"Black-Scholes price ({exact_price:.4f})",
    )

    axis.set_title("Convergence of the CRR binomial tree towards Black-Scholes")
    axis.set_xlabel("Number of steps")
    axis.set_ylabel("Call price")
    axis.legend()
    axis.grid(alpha=0.3)

    FIGURES_DIRECTORY.mkdir(exist_ok=True)
    fig.savefig(OUTPUT_FILE, dpi=150, bbox_inches="tight")
    print(f"Figure saved to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()