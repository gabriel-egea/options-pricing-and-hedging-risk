"""
Tests for binomial.py

Checks:
  - European binomial price converges to Black-Scholes as N grows
  - American put >= European put (early exercise premium is non-negative)
  - American call == European call when there is no dividend
    (never optimal to exercise early on a non-dividend-paying call)
"""
import pytest

from options_pricing.black_scholes import bs_price
from options_pricing.binomial import binomial_price

S, K, T, r, sigma, q = 100.0, 100.0, 1.0, 0.05, 0.20, 0.0


@pytest.mark.parametrize("option_type", ["call", "put"])
def test_converges_to_black_scholes(option_type):
    bs = bs_price(S, K, T, r, sigma, option_type, q)
    tree = binomial_price(S, K, T, r, sigma, N=2000,
                           option_type=option_type, exercise="european", q=q)
    assert tree == pytest.approx(bs, abs=5e-3)


def test_american_put_at_least_as_valuable_as_european():
    euro = binomial_price(S, K, T, r, sigma, N=500, option_type="put",
                           exercise="european", q=q)
    amer = binomial_price(S, K, T, r, sigma, N=500, option_type="put",
                           exercise="american", q=q)
    assert amer >= euro - 1e-9


def test_american_call_equals_european_without_dividend():
    euro = binomial_price(S, K, T, r, sigma, N=500, option_type="call",
                           exercise="european", q=0.0)
    amer = binomial_price(S, K, T, r, sigma, N=500, option_type="call",
                           exercise="american", q=0.0)
    assert amer == pytest.approx(euro, abs=1e-6)


def test_invalid_exercise_style_raises():
    with pytest.raises(ValueError):
        binomial_price(S, K, T, r, sigma, N=100, exercise="bermudan")
