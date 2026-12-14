"""
hedging.py
----------
Discrete delta-hedging P&L simulation.

Black-Scholes assumes the option seller can delta-hedge *continuously*,
which makes the position instantaneously riskless. In reality nobody
rebalances continuously, and the hedge is built using an assumed
("implied"/quoted) volatility that need not match the volatility the
underlying actually realizes. Two sources of residual risk follow:

  1. Volatility mismatch: selling an option and delta-hedging it is,
     economically, a bet that realized volatility will be LOWER than the
     implied volatility used to price and hedge it. The classic first-order
     result for a hedged SHORT option position is

         hedge P&L  ~  -0.5 * Gamma * S^2 * (sigma_realized^2 - sigma_hedge^2) * dt

     summed over the life of the option (short gamma -> profits when
     realized vol undershoots the vol that was sold).

  2. Discretization error: hedging at a finite frequency N leaves a
     residual tracking error whose variance shrinks like 1/N as N grows.

When sigma_realized != sigma_hedge, the first term does not vanish as N
grows: its size is proportional to the dollar gamma accumulated along the
path, which varies from path to path. This creates a floor in std(P&L).
When sigma_realized == sigma_hedge the first term is zero and std(P&L)
falls like 1/sqrt(N) with no floor.

This is the risk a flow options desk actually prices and manages; the
closed-form price alone says nothing about it.

Author: Gabriel Egea
"""
from math import exp, log, sqrt

import numpy as np

from .black_scholes import bs_price, delta as bs_delta, gamma as bs_gamma


def simulate_hedge_pnl(S0, K, T, r, sigma_real, sigma_hedge, n_steps,
                        option_type="call", seed=None, return_path=False,
                        q=0.0):
    """Simulate ONE realization of a sold, delta-hedged option.

    The option is sold at inception for the Black-Scholes premium computed
    with `sigma_hedge` (the vol used for pricing/hedging decisions). The
    underlying then evolves with TRUE volatility `sigma_real`, which the
    hedger does not know and does not use. The hedge is rebalanced to the
    Black-Scholes delta (still computed with `sigma_hedge`) at each of the
    `n_steps` equally spaced dates.

    Returns
    -------
    pnl : float
        Terminal hedging P&L: (cash + shares held) valued at maturity,
        minus the option payoff owed to the buyer. Zero would mean a
        perfect replication.
    path : np.ndarray, optional
        The simulated underlying price path (if return_path=True).
    """
    if option_type not in ("call", "put"):
        raise ValueError("option_type must be 'call' or 'put'.")

    dt = T / n_steps
    rng = np.random.default_rng(seed)
    Z = rng.standard_normal(n_steps)

    S = np.empty(n_steps + 1)
    S[0] = S0
    for i in range(n_steps):
        S[i + 1] = S[i] * exp((r - q - 0.5 * sigma_real ** 2) * dt
                               + sigma_real * sqrt(dt) * Z[i])

    # --- t = 0: sell the option, set up the initial hedge -----------------
    premium = bs_price(S0, K, T, r, sigma_hedge, option_type, q)
    shares = bs_delta(S0, K, T, r, sigma_hedge, option_type, q)
    cash = premium - shares * S0     # buy `shares` stock, fund with premium
                                       # (borrow/lend the rest at r)

    # --- rebalance at each step -------------------------------------------
    for i in range(1, n_steps + 1):
        tau = T - i * dt
        cash *= exp(r * dt)          # cash account accrues at the risk-free rate
        cash += shares * S[i - 1] * (exp(q * dt) - 1.0) * exp(r * dt)

        if tau > 1e-10:
            new_shares = bs_delta(S[i], K, tau, r, sigma_hedge, option_type, q)
        else:
            # at maturity, delta is 0 or 1 (call) / 0 or -1 (put)
            if option_type == "call":
                new_shares = 1.0 if S[i] > K else 0.0
            else:
                new_shares = -1.0 if S[i] < K else 0.0

        cash -= (new_shares - shares) * S[i]   # buy/sell the delta adjustment
        shares = new_shares

    portfolio_value = cash + shares * S[-1]
    payoff = max(S[-1] - K, 0.0) if option_type == "call" else max(K - S[-1], 0.0)
    pnl = portfolio_value - payoff       # what the hedger is left with

    if return_path:
        return pnl, S
    return pnl


def _vectorized_bs_delta(S, K, tau, r, sigma, option_type, q=0.0):
    """Vectorized Black-Scholes delta, same formula as black_scholes.delta
    but accepting a numpy array for S (used internally for speed in the
    Monte Carlo hedge simulation, where delta must be evaluated for
    thousands of paths at every rebalancing date)."""
    from scipy.stats import norm
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma ** 2) * tau) / (sigma * np.sqrt(tau))
    if option_type == "call":
        return np.exp(-q * tau) * norm.cdf(d1)
    return -np.exp(-q * tau) * norm.cdf(-d1)


def simulate_hedge_pnl_distribution(S0, K, T, r, sigma_real, sigma_hedge,
                                     n_steps, n_paths, option_type="call",
                                     seed=None, q=0.0):
    """Run `n_paths` independent hedge simulations and return the array of
    terminal P&Ls (vectorized re-implementation of simulate_hedge_pnl for
    speed at scale)."""
    if option_type not in ("call", "put"):
        raise ValueError("option_type must be 'call' or 'put'.")

    dt = T / n_steps
    rng = np.random.default_rng(seed)
    Z = rng.standard_normal((n_paths, n_steps))

    S = np.empty((n_paths, n_steps + 1))
    S[:, 0] = S0
    log_incr = (r - q - 0.5 * sigma_real ** 2) * dt + sigma_real * sqrt(dt) * Z
    S[:, 1:] = S0 * np.exp(np.cumsum(log_incr, axis=1))

    premium = bs_price(S0, K, T, r, sigma_hedge, option_type, q)
    shares = np.full(n_paths, bs_delta(S0, K, T, r, sigma_hedge, option_type, q))
    cash = np.full(n_paths, premium) - shares * S0

    for i in range(1, n_steps + 1):
        tau = T - i * dt
        cash *= exp(r * dt)
        cash += shares * S[:, i - 1] * (exp(q * dt) - 1.0) * exp(r * dt)
        St = S[:, i]

        if tau > 1e-10:
            new_shares = _vectorized_bs_delta(St, K, tau, r, sigma_hedge, option_type, q)
        else:
            if option_type == "call":
                new_shares = (St > K).astype(float)
            else:
                new_shares = -(St < K).astype(float)

        cash -= (new_shares - shares) * St
        shares = new_shares

    portfolio_value = cash + shares * S[:, -1]
    if option_type == "call":
        payoff = np.maximum(S[:, -1] - K, 0.0)
    else:
        payoff = np.maximum(K - S[:, -1], 0.0)

    return portfolio_value - payoff


def gamma_pnl_approx(S_path, K, T, r, sigma_hedge, n_steps, option_type="call"):
    """First-order theoretical approximation of the SHORT option hedge P&L,
    evaluated along an already-simulated path, for comparison against the
    exact simulated P&L from simulate_hedge_pnl.

        step P&L  ~  -0.5 * Gamma_t * S_t^2 * (realized_var_rate - sigma_hedge^2) * dt

    accumulated and compounded forward to maturity at the risk-free rate.
    This is an approximation (it ignores theta/rate P&L cross-terms and
    discretization effects beyond first order), used here purely to confirm
    that the sign and rough magnitude of the simulated P&L match the
    textbook intuition.
    """
    dt = T / n_steps
    total = 0.0
    for i in range(n_steps):
        tau = T - i * dt
        if tau <= 1e-10:
            break
        g = bs_gamma(S_path[i], K, tau, r, sigma_hedge)
        realized_var_rate = (log(S_path[i + 1] / S_path[i])) ** 2 / dt
        step_pnl = -0.5 * g * S_path[i] ** 2 * (realized_var_rate - sigma_hedge ** 2) * dt
        total += step_pnl * exp(r * (T - i * dt - dt))   # compound to maturity
    return total
