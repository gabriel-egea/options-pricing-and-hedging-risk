"""
options_pricing
================
A small, self-contained options pricing library covering:

- Black-Scholes closed-form pricing and Greeks       (black_scholes.py)
- CRR binomial tree (European & American exercise)   (binomial.py)
- Monte Carlo pricing of European options             (monte_carlo.py)
- Path-dependent exotics: Asian & barrier options      (exotics.py)
- Implied volatility solver (Newton-Raphson + Brent)   (implied_vol.py)

Author: Gabriel Egea
"""

from . import black_scholes
from . import binomial
from . import monte_carlo
from . import exotics
from . import implied_vol
from . import hedging

__all__ = [
    "black_scholes",
    "binomial",
    "monte_carlo",
    "exotics",
    "implied_vol",
    "hedging",
]
