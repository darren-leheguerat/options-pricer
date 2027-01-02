# options-pricer

European and American option pricing in Python: closed-form Black-Scholes,
analytical Greeks, Monte Carlo simulation and Cox-Ross-Rubinstein binomial trees.

## Features

- Black-Scholes prices for European calls and puts
- Analytical Greeks: Delta, Gamma, Vega and Theta, all validated against finite differences
- Monte Carlo pricing with standard error and 95% confidence interval
- Cox-Ross-Rubinstein binomial tree, including American exercise
- Put-call parity verified across all three methods
- 55 tests with pytest, linted with ruff

## Installation

```bash
git clone git@github.com:darren-leheguerat/options-pricer.git
cd options-pricer
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

```python
import numpy as np

from src.binomial import binomial_american_put
from src.black_scholes import black_scholes_call
from src.greeks import delta_call, gamma
from src.monte_carlo import monte_carlo_call

spot, strike, time_to_maturity, rate, volatility = 100.0, 100.0, 1.0, 0.05, 0.20

black_scholes_call(spot, strike, time_to_maturity, rate, volatility)  # 10.4506
delta_call(spot, strike, time_to_maturity, rate, volatility)          # 0.6368
gamma(spot, strike, time_to_maturity, rate, volatility)               # 0.0188

result = monte_carlo_call(
    spot, strike, time_to_maturity, rate, volatility,
    n_paths=500_000, rng=np.random.default_rng(42),
)
result.price                  # 10.4500
result.confidence_interval()  # (10.4092, 10.4909)

binomial_american_put(spot, strike, time_to_maturity, rate, volatility, n_steps=1000)
# 6.0896
```

## Results

Spot 100, strike 100, one year to maturity, 5% risk-free rate, 20% volatility.

| Method | European call | European put | American put |
| --- | --- | --- | --- |
| Black-Scholes (closed form) | 10.4506 | 5.5735 | not available |
| Monte Carlo (500,000 paths) | 10.4500 ± 0.0409 | 5.5793 ± 0.0240 | not available |
| Binomial CRR (1,000 steps) | 10.4486 | 5.5715 | 6.0896 |

The three methods agree to within three cents on the European options. The American
put is worth 0.52 more than its European counterpart: that difference is the value
of the right to exercise early, which neither the closed-form formula nor the Monte
Carlo simulation can capture.

## Figures

![Monte Carlo convergence](figures/convergence.png)

Each point is a Monte Carlo estimate with its 95% confidence interval. With a
hundred paths the interval spans 6 to 13 — the price is essentially unknown. The
band narrows as more paths are simulated, but slowly: the standard error falls as
1/√n, so halving it costs four times the computation.

![Binomial convergence](figures/binomial_convergence.png)

The sawtooth pattern happens because adding a step shifts where the final tree nodes
fall relative to the strike price (K = 100), alternating between odd and even steps.
Averaging two consecutive steps (N and N+1) cancels out this shift and makes the
price converge much faster.

![Greeks against spot](figures/greeks_vs_spot.png)

Delta follows an S-curve from 0 to 1 for a call (and −1 to 0 for a put), while Gamma
and Vega peak slightly below the strike price in a bell shape. Theta is usually
negative because options lose time value, except for a deep in-the-money put where
Theta turns positive (up to +r·K·e^(−rT) ≈ +4.76) since the payoff is already near
its cap K and getting closer to expiry brings the cash payout sooner.

![Option prices against volatility](figures/price_vs_volatility.png)

Both prices increase with volatility. A more volatile underlying is more likely to
reach extreme prices, and because the payoff is floored at zero, the favourable
extremes are kept while the unfavourable ones are discarded. As volatility
approaches zero the call converges to max(S − K·e^(−rT), 0) = 4.88 and the put to
zero: only the discounted intrinsic value is left.

## Project structure

```
options-pricer/
├── figures/                      generated plots
├── scripts/                      plotting scripts
│   ├── plot_binomial_convergence.py
│   ├── plot_convergence.py
│   └── plot_greeks.py
├── src/
│   ├── payoffs.py                call and put payoffs at maturity
│   ├── black_scholes.py          closed-form European prices
│   ├── greeks.py                 analytical Delta, Gamma, Vega, Theta
│   ├── monte_carlo.py            simulation with confidence intervals
│   └── binomial.py               CRR tree, European and American exercise
├── tests/                        55 tests, one module per source module
├── conftest.py
└── requirements.txt
```

Plots are regenerated with:

```bash
python -m scripts.plot_convergence
python -m scripts.plot_greeks
python -m scripts.plot_binomial_convergence
```

## Tests

```bash
pytest        # 55 tests
ruff check .  # linting
```

Each Greek is checked against a central finite difference of the Black-Scholes
price, put-call parity is verified across all three pricing methods, and the Monte
Carlo estimate is required to fall within three standard errors of the closed-form
value.

## What I learned

- **Why the stock's drift disappears.** Because we hedge the option continuously with
  delta, our portfolio is no longer exposed to whether the stock goes up or down. As a
  result, the stock's expected return drops out, and we only need the risk-free rate r
  to price the option.
- **Why volatility scales with √T.** In the model, random price shocks add up over
  time, meaning variance grows linearly with T. Since volatility is the standard
  deviation (the square root of variance), it grows with √T.
- **Why Monte Carlo error falls as 1/√n.** The standard error of an average shrinks
  with the square root of the number of paths. This means cutting the uncertainty in
  half requires four times as many simulations.
- **Why early exercise has value for a put, but not a call.** For a deep
  in-the-money put, the profit is capped at K, so it is better to exercise early and
  earn interest on the cash right away. For a call with no dividends, exercising early
  means paying K too soon and losing your insurance against a market drop.
- **What a finite-difference test actually checks.** By shifting an input by a tiny
  step h and measuring how much the option price moves, it verifies that my analytical
  Greek formulas match the real slope of the pricing function.

## Limitations of the Black-Scholes model

- **Constant volatility.** The model assumes one fixed volatility, but the market
  quotes a different implied volatility for each strike and maturity — the volatility
  smile. The model is used anyway, with the volatility adjusted strike by strike.
- **No jumps.** The underlying follows a continuous path, so overnight gaps and crash
  days are impossible in the model. Real markets jump on macro announcements.
- **Continuous hedging with no frictions.** The replication argument assumes you can
  rebalance at every instant with no transaction costs and no bid-ask spread. In
  practice you rebalance a few times a day and pay for each trade.
- **No dividends.** This implementation ignores dividends, which biases the price of
  options on dividend-paying stocks — and is also why an American call is never
  exercised early here.