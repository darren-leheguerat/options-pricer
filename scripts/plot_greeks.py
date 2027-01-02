"""Plot Black-Scholes Greeks against spot, and option prices against volatility."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from src.black_scholes import black_scholes_call, black_scholes_put
from src.greeks import delta_call, delta_put, gamma, theta_call, theta_put, vega

SPOT = 100.0
STRIKE = 100.0
TIME_TO_MATURITY = 1.0
RATE = 0.05
VOLATILITY = 0.2

FIGURES_DIRECTORY = Path("figures")


def plot_greeks_vs_spot():
    """Draw Delta, Gamma, Vega and Theta as functions of the spot price."""
    spots = np.linspace(50.0, 150.0, 300)
    fixed = (STRIKE, TIME_TO_MATURITY, RATE, VOLATILITY)

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))

    axes[0, 0].plot(spots, delta_call(spots, *fixed), label="Call")
    axes[0, 0].plot(spots, delta_put(spots, *fixed), label="Put")
    axes[0, 0].set_title("Delta")
    axes[0, 0].legend()

    axes[0, 1].plot(spots, gamma(spots, *fixed))
    axes[0, 1].set_title("Gamma (identical for calls and puts)")

    axes[1, 0].plot(spots, vega(spots, *fixed))
    axes[1, 0].set_title("Vega (per unit of volatility)")

    axes[1, 1].plot(spots, theta_call(spots, *fixed), label="Call")
    axes[1, 1].plot(spots, theta_put(spots, *fixed), label="Put")
    axes[1, 1].set_title("Theta (per year)")
    axes[1, 1].legend()

    for axis in axes.flat:
        axis.axvline(STRIKE, color="grey", linestyle=":", linewidth=1)
        axis.set_xlabel("Spot price")
        axis.grid(alpha=0.3)

    fig.suptitle(
        f"Black-Scholes Greeks against spot "
        f"(K={STRIKE:.0f}, T={TIME_TO_MATURITY:.0f}y, r={RATE:.0%}, sigma={VOLATILITY:.0%})"
    )
    fig.tight_layout()
    fig.savefig(FIGURES_DIRECTORY / "greeks_vs_spot.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_price_vs_volatility():
    """Draw at-the-money call and put prices as functions of volatility."""
    volatilities = np.linspace(0.01, 0.80, 200)
    call_prices = np.array(
        [black_scholes_call(SPOT, STRIKE, TIME_TO_MATURITY, RATE, v) for v in volatilities]
    )
    put_prices = np.array(
        [black_scholes_put(SPOT, STRIKE, TIME_TO_MATURITY, RATE, v) for v in volatilities]
    )

    fig, axis = plt.subplots(figsize=(10, 6))
    axis.plot(volatilities, call_prices, label="Call")
    axis.plot(volatilities, put_prices, label="Put")

    axis.set_title(
        f"Option prices against volatility "
        f"(S=K={STRIKE:.0f}, T={TIME_TO_MATURITY:.0f}y, r={RATE:.0%})"
    )
    axis.set_xlabel("Volatility")
    axis.set_ylabel("Option price")
    axis.legend()
    axis.grid(alpha=0.3)

    fig.savefig(FIGURES_DIRECTORY / "price_vs_volatility.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    FIGURES_DIRECTORY.mkdir(exist_ok=True)
    plot_greeks_vs_spot()
    plot_price_vs_volatility()
    print(f"Figures saved to {FIGURES_DIRECTORY}/")


if __name__ == "__main__":
    main()