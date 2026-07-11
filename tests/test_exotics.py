"""
Tests for exotics.py

Checks:
  - geometric Asian: Monte Carlo matches its exact closed form
  - averaging effect: geometric <= arithmetic Asian <= vanilla call
  - barrier in-out parity: up-and-out + up-and-in == vanilla (same paths)
"""
import pytest
import numpy as np

from options_pricing.exotics import (
    simulate_paths, asian_option, geometric_asian_closed_form, barrier_option,
)
from options_pricing.black_scholes import bs_price

S, K, T, r, sigma, q = 100.0, 100.0, 1.0, 0.05, 0.20, 0.0


def test_geometric_asian_matches_closed_form():
    n_steps = 50
    mc_price, stderr, _ = asian_option(S, K, T, r, sigma, n_steps=n_steps,
                                        n_paths=200_000, option_type="call",
                                        average="geometric", q=q, seed=3)
    closed_form = geometric_asian_closed_form(S, K, T, r, sigma, n_steps,
                                               option_type="call", q=q)
    assert abs(mc_price - closed_form) < 3 * stderr


def test_averaging_lowers_the_price():
    kwargs = dict(S=S, K=K, T=T, r=r, sigma=sigma, n_steps=100,
                  n_paths=100_000, option_type="call", q=q, seed=11)
    geo_price, _, _ = asian_option(average="geometric", **kwargs)
    arith_price, _, _ = asian_option(average="arithmetic", **kwargs)
    vanilla = bs_price(S, K, T, r, sigma, "call", q)
    assert geo_price <= arith_price <= vanilla + 1e-6


def test_barrier_in_out_parity():
    # antithetic=False everywhere so all three calls consume the RNG
    # identically and reuse the exact same simulated paths
    rng_seed = 5
    paths = simulate_paths(S, T, r, sigma, n_steps=100, n_paths=100_000,
                            q=q, antithetic=False, seed=rng_seed)
    out_price, _, _ = barrier_option(S, K, T, r, sigma, B=130,
                                      n_steps=100, n_paths=100_000,
                                      option_type="call",
                                      barrier_type="up-and-out",
                                      q=q, antithetic=False, seed=rng_seed)
    in_price, _, _ = barrier_option(S, K, T, r, sigma, B=130,
                                     n_steps=100, n_paths=100_000,
                                     option_type="call",
                                     barrier_type="up-and-in",
                                     q=q, antithetic=False, seed=rng_seed)
    vanilla_mc = np.maximum(paths[:, -1] - K, 0.0).mean() * np.exp(-r * T)
    assert (out_price + in_price) == pytest.approx(vanilla_mc, rel=1e-6)


def test_invalid_barrier_type_raises():
    with pytest.raises(ValueError):
        barrier_option(S, K, T, r, sigma, B=130, barrier_type="sideways-out")
