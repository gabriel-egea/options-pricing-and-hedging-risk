"""
Tests for monte_carlo.py

Checks:
  - MC price is within the Black-Scholes value's 99.7% band (3-sigma)
    using a fixed seed so the test is deterministic
  - antithetic variates reduce the standard error vs plain MC
"""
import pytest

from options_pricing.black_scholes import bs_price
from options_pricing.monte_carlo import mc_price_european

S, K, T, r, sigma, q = 100.0, 100.0, 1.0, 0.05, 0.20, 0.0


def test_matches_black_scholes_within_confidence_band():
    bs = bs_price(S, K, T, r, sigma, "call", q)
    price, stderr, _ = mc_price_european(S, K, T, r, sigma, M=200_000,
                                          option_type="call", q=q, seed=42)
    assert abs(price - bs) < 3 * stderr


def test_antithetic_reduces_standard_error():
    _, stderr_plain, _ = mc_price_european(S, K, T, r, sigma, M=50_000,
                                            option_type="call", q=q,
                                            antithetic=False, seed=1)
    _, stderr_anti, _ = mc_price_european(S, K, T, r, sigma, M=50_000,
                                           option_type="call", q=q,
                                           antithetic=True, seed=1)
    assert stderr_anti < stderr_plain


def test_confidence_interval_contains_price():
    price, _, (lo, hi) = mc_price_european(S, K, T, r, sigma, M=50_000,
                                            option_type="put", q=q, seed=7)
    assert lo <= price <= hi
