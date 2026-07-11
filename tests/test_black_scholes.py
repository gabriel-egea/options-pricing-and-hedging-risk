"""
Tests for black_scholes.py

Checks:
  - put-call parity: C - P == S e^{-qT} - K e^{-rT}
  - known reference price (S=K=100, T=1, r=5%, sigma=20%)
  - Greeks against finite-difference approximations
"""
import pytest

from options_pricing.black_scholes import bs_price, delta, gamma, vega, theta, rho

S, K, T, r, sigma, q = 100.0, 100.0, 1.0, 0.05, 0.20, 0.0


def test_put_call_parity():
    call = bs_price(S, K, T, r, sigma, "call", q)
    put = bs_price(S, K, T, r, sigma, "put", q)
    import math
    lhs = call - put
    rhs = S * math.exp(-q * T) - K * math.exp(-r * T)
    assert lhs == pytest.approx(rhs, abs=1e-9)


def test_reference_price():
    # Well-known reference value for ATM call, S=K=100, T=1, r=5%, sigma=20%
    price = bs_price(S, K, T, r, sigma, "call", q)
    assert price == pytest.approx(10.4506, abs=1e-3)


@pytest.mark.parametrize("option_type", ["call", "put"])
def test_delta_matches_finite_difference(option_type):
    h = 1e-4
    fd = (bs_price(S + h, K, T, r, sigma, option_type, q)
          - bs_price(S - h, K, T, r, sigma, option_type, q)) / (2 * h)
    analytic = delta(S, K, T, r, sigma, option_type, q)
    assert analytic == pytest.approx(fd, abs=1e-4)


def test_gamma_matches_finite_difference():
    h = 1e-3
    fd = (bs_price(S + h, K, T, r, sigma, "call", q)
          - 2 * bs_price(S, K, T, r, sigma, "call", q)
          + bs_price(S - h, K, T, r, sigma, "call", q)) / h ** 2
    analytic = gamma(S, K, T, r, sigma, q)
    assert analytic == pytest.approx(fd, abs=1e-3)


def test_vega_matches_finite_difference():
    h = 1e-4
    fd = (bs_price(S, K, T, r, sigma + h, "call", q)
          - bs_price(S, K, T, r, sigma - h, "call", q)) / (2 * h)
    analytic = vega(S, K, T, r, sigma, q)
    assert analytic == pytest.approx(fd, abs=1e-3)


def test_invalid_option_type_raises():
    with pytest.raises(ValueError):
        bs_price(S, K, T, r, sigma, "straddle", q)


def test_invalid_maturity_raises():
    with pytest.raises(ValueError):
        bs_price(S, K, 0.0, r, sigma, "call", q)
