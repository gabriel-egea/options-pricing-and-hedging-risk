# Options Pricing & Hedging Risk Engine

A Python library implementing and cross-validating three independent option
pricing methods — closed-form Black-Scholes, a CRR binomial tree, and Monte
Carlo simulation — plus an implied volatility solver, path-dependent
exotics (Asian, barrier options), and a discrete delta-hedging simulation
that quantifies the P&L and risk left over once a priced option actually
has to be hedged in practice.

The goal isn't just to price options correctly (proven by cross-checking
independent methods against each other and against known closed-form
results) — it's to go one step further and quantify what a price doesn't
tell you: the residual risk of hedging it in a discrete, imperfect world.

## Contents

- [What's implemented](#whats-implemented)
- [Project structure](#project-structure)
- [Installation](#installation)
- [Quickstart](#quickstart)
- [Validation results](#validation-results)
- [Beyond pricing: what does delta-hedging actually cost?](#beyond-pricing-what-does-delta-hedging-actually-cost)
- [Running the tests](#running-the-tests)
- [Limitations](#limitations)

## What's implemented

| Module | Method | Covers |
|---|---|---|
| `black_scholes.py` | Closed-form (Black-Scholes-Merton) | European calls/puts, all 5 Greeks |
| `binomial.py` | CRR binomial tree | European **and American** exercise |
| `monte_carlo.py` | Monte Carlo, antithetic variates | European calls/puts with confidence intervals |
| `exotics.py` | Monte Carlo path simulation | Asian (arithmetic/geometric average), barrier (in/out, up/down) |
| `implied_vol.py` | Newton-Raphson + Brent fallback | Recovers volatility from a market price |
| `hedging.py` | Discrete delta-hedging simulation | P&L of selling & hedging an option under realized ≠ implied vol |

## Project structure

```
options-pricing-and-hedging-risk/
├── src/options_pricing/     # the library itself
│   ├── black_scholes.py
│   ├── binomial.py
│   ├── monte_carlo.py
│   ├── exotics.py
│   ├── implied_vol.py
│   └── hedging.py
├── examples/                 # runnable scripts that demo & validate each module
├── tests/                    # pytest unit tests
├── assets/                   # generated plots
└── pyproject.toml
```

## Installation

```bash
git clone https://github.com/gabriel-egea/options-pricing-and-hedging-risk.git
cd options-pricing-and-hedging-risk
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

## Quickstart

```python
from options_pricing.black_scholes import bs_price, greeks
from options_pricing.binomial import binomial_price
from options_pricing.monte_carlo import mc_price_european

S, K, T, r, sigma = 100, 100, 1.0, 0.05, 0.20

bs_price(S, K, T, r, sigma, "call")               # 10.4506 (closed form)
binomial_price(S, K, T, r, sigma, N=1000, exercise="american", option_type="put")
mc_price_european(S, K, T, r, sigma, M=200_000)    # (price, stderr, 95% CI)

greeks(S, K, T, r, sigma, "call")
# {'price': 10.45, 'delta': 0.637, 'gamma': 0.019, 'vega': 37.52, 'theta': -6.41, 'rho': 53.23}
```

Each script in `examples/` is a standalone demo you can run directly, e.g.:

```bash
python examples/demo_compare_methods.py
python examples/demo_exotics.py
```

## Validation results

These are the actual cross-checks the codebase runs on itself (see
`examples/` for the scripts that produce them):

**Three independent methods agree on a European call**, S=100, T=1y, r=5%,
σ=20%, strikes 80–120:

| Strike | Black-Scholes | Binomial (N=1000) | Monte Carlo (M=500k) |
|---|---|---|---|
| 80 | 24.5888 | 24.5892 | 24.5809 |
| 90 | 16.6994 | 16.7004 | 16.6862 |
| 100 | 10.4506 | 10.4486 | 10.4314 |
| 110 | 6.0401 | 6.0416 | 6.0223 |
| 120 | 3.2475 | 3.2482 | 3.2373 |

Largest disagreement across all strikes: **0.0192** (≈ 0.18% of the option
price at that strike).

**Binomial tree ↔ Black-Scholes convergence:** European price converges to
the closed-form value as the number of steps grows; at N=2000 the gap is
below 5×10⁻³ (verified in `tests/test_binomial.py`).

**Monte Carlo ↔ Black-Scholes:** with M=200,000 paths, the MC estimate falls
within 3 standard errors of the closed-form price (deterministic, fixed
seed). Antithetic variates cut the standard error by **~29%** at equal
sample size.

**Exotics, internal consistency checks:**
- Geometric Asian option: Monte Carlo price matches its exact closed-form
  solution (log-normality of the geometric average) within 3 standard
  errors.
- Ordering holds: geometric Asian ≤ arithmetic Asian ≤ vanilla call (the
  averaging effect lowers volatility, hence the price).
- Barrier in-out parity: `up-and-out + up-and-in == vanilla`, exact to 6
  significant figures when computed on the same simulated paths.

**Implied volatility solver:** recovers an imposed volatility skew with a
maximum error of **4.8×10⁻¹⁰** — i.e. it is numerically exact given the
prices it's inverting.

## Running the tests

```bash
pytest tests/ -v
```

28 tests covering put-call parity, Greeks vs. finite-difference derivatives,
binomial/MC convergence to Black-Scholes, and the exotic-option consistency
checks described above, and the hedging P&L results below.

## Beyond pricing: what does delta-hedging actually cost?

A closed-form price alone doesn't tell you what happens once you have to
live with the position. `hedging.py` simulates the other half of the
problem: sell an option, delta-hedge it discretely against a stock whose
*realized* volatility need not match the *implied* volatility you priced
and hedged it with, and measure what's left over.

**1. Selling implied vol is a bet on realized vol undershooting it.**
Delta-hedging a short call (priced & hedged at 25% vol) and varying the
underlying's true realized volatility:

| Realized vol | Mean hedge P&L | std |
|---|---|---|
| 15% (≪ 25% sold) | **+3.92** | 1.17 |
| 20% (< 25% sold) | **+1.98** | 0.80 |
| 25% (= 25% sold) | +0.01 | 0.54 |
| 35% (≫ 25% sold) | **−3.94** | 1.90 |

The sign flips exactly where the textbook short-gamma intuition says it
should, and the magnitude lines up with the standard first-order
approximation `-0.5·Γ·S²·(σ²_realized − σ²_hedge)·dt` (correlation
**0.997** between the exact simulated P&L and this approximation across
300 independent paths, see `tests/test_hedging.py`).

**2. Rebalancing more often reduces risk, but only down to a floor, and
that floor comes from the vol mismatch.** Hedge vol is 25%, 5000 paths:

| Rebalances/year | std(P&L), realized 20% | std(P&L), realized 25% |
|---|---|---|
| 12 (monthly) | 2.07 | 2.45 |
| 52 (weekly) | 1.15 | 1.17 |
| 252 (daily) | 0.80 | 0.55 |
| 1000 (~hourly) | 0.71 | 0.28 |
| 4000 | 0.68 | 0.14 |

Over each rebalancing step, the hedged short option earns
`0.5·Γ·S²·(σ²_hedge·dt − R²)`, where `R` is the stock return over the step.
Writing `R² = σ²_realized·dt + noise` splits the total P&L into two terms:

- **Discretization noise.** Its standard deviation shrinks like 1/√N. When
  realized vol equals hedge vol, this is the only term left, and the right
  column falls by a factor of about 2 every time N is multiplied by 4.
- **Vol mismatch weighted by dollar gamma**,
  `0.5·(σ²_hedge − σ²_realized)·∫ e^{r(T−t)}·Γ·S²·dt`. Its sign is known in
  advance, but its size depends on how long the spot stays near the strike,
  where gamma is concentrated. That changes from one path to the next and
  does not depend on N, so the left column levels off near 0.68.

Rebalancing faster removes the first term, never the second. The second is
diversified across many option positions with different strikes and
maturities, which is why options desks manage gamma and vega limits across
a whole book rather than per trade. The test `test_plateau_comes_from_vol_mismatch`
checks both behaviours.

Run it yourself: `python examples/demo_hedging_pnl.py`

## Limitations

- Barrier options are monitored only at discrete simulation steps. Paths
  that cross the barrier between two steps are missed, so knock-out prices
  are biased upward (and knock-in prices downward) versus continuous
  monitoring. The bias shrinks like √dt; no continuity correction is
  applied yet.
- The implied volatility solver assumes European Black-Scholes dynamics; it
  will not correctly invert American option prices or prices generated
  under a different model (e.g. local/stochastic vol).
- No transaction costs, bid-ask spread, or discrete dividends are modeled.
  A continuous dividend yield `q` is supported everywhere, including the
  hedging simulation.

## License

© 2026 Gabriel Egea. All rights reserved. This code is shared publicly for
portfolio/review purposes; no reuse, redistribution, or modification is
authorized without permission.

---
Author: Gabriel Egea — [linkedin.com/in/gabriel-egea-352846380](https://www.linkedin.com/in/gabriel-egea-352846380/)
