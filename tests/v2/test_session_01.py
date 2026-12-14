import itertools

import numpy as np
import pytest

from derivatives.methods import analytic
from derivatives.models.gbm import GBM
from derivatives.products.vanilla import EuropeanOption
from options_pricing import black_scholes as legacy

REF = GBM(spot=100.0, rate=0.05, vol=0.20)
ATM_CALL = EuropeanOption(strike=100.0, maturity=1.0, kind="call")
ATM_PUT = EuropeanOption(strike=100.0, maturity=1.0, kind="put")

GRID = list(itertools.product(
    (80.0, 100.0, 120.0),
    (90.0, 100.0, 110.0),
    (0.1, 1.0, 3.0),
    (0.0, 0.05),
    (0.1, 0.4),
    (0.0, 0.03),
    ("call", "put"),
))


def test_call_payoff():
    spots = np.array([80.0, 100.0, 120.0])
    assert np.allclose(ATM_CALL.payoff(spots), [0.0, 0.0, 20.0])


def test_put_payoff():
    spots = np.array([80.0, 100.0, 120.0])
    assert np.allclose(ATM_PUT.payoff(spots), [20.0, 0.0, 0.0])


def test_unknown_kind_raises():
    with pytest.raises(ValueError):
        EuropeanOption(strike=100.0, maturity=1.0, kind="straddle").payoff(np.array([100.0]))


def test_forward_and_discount():
    m = GBM(spot=100.0, rate=0.05, vol=0.2, div=0.02)
    assert m.forward(2.0) == pytest.approx(100.0 * np.exp(0.06))
    assert m.discount(2.0) == pytest.approx(np.exp(-0.10))


def test_terminal_with_zero_shock_contains_ito_correction():
    m = GBM(spot=100.0, rate=0.05, vol=0.2, div=0.01)
    assert m.terminal(1.0, np.array([0.0]))[0] == pytest.approx(100.0 * np.exp(0.05 - 0.01 - 0.02))


def test_terminal_is_a_martingale_after_discounting():
    m = GBM(spot=100.0, rate=0.05, vol=0.3, div=0.02)
    z = np.random.default_rng(0).standard_normal(400_000)
    discounted = m.discount(2.0) * m.terminal(2.0, z)
    se = discounted.std() / np.sqrt(z.size)
    assert abs(discounted.mean() - 100.0 * np.exp(-0.02 * 2.0)) < 3 * se


def test_reference_price():
    assert analytic.price(ATM_CALL, REF) == pytest.approx(10.4506, abs=1e-4)
    assert analytic.price(ATM_PUT, REF) == pytest.approx(5.5735, abs=1e-4)


@pytest.mark.parametrize("S,K,T,r,sigma,q,kind", GRID)
def test_price_matches_legacy_code(S, K, T, r, sigma, q, kind):
    m = GBM(spot=S, rate=r, vol=sigma, div=q)
    o = EuropeanOption(strike=K, maturity=T, kind=kind)
    assert analytic.price(o, m) == pytest.approx(legacy.bs_price(S, K, T, r, sigma, kind, q), abs=1e-12)


@pytest.mark.parametrize("S,K,T,r,sigma,q,kind", [g for g in GRID if g[-1] == "call"])
def test_put_call_parity(S, K, T, r, sigma, q, kind):
    m = GBM(spot=S, rate=r, vol=sigma, div=q)
    c = analytic.price(EuropeanOption(K, T, "call"), m)
    p = analytic.price(EuropeanOption(K, T, "put"), m)
    assert c - p == pytest.approx(S * np.exp(-q * T) - K * np.exp(-r * T), abs=1e-12)


@pytest.mark.parametrize("S,K,T,r,sigma,q,kind", GRID)
def test_greeks_match_legacy_code(S, K, T, r, sigma, q, kind):
    m = GBM(spot=S, rate=r, vol=sigma, div=q)
    o = EuropeanOption(strike=K, maturity=T, kind=kind)
    g = analytic.greeks(o, m)
    ref = legacy.greeks(S, K, T, r, sigma, kind, q)
    for name in ("price", "delta", "gamma", "vega", "theta", "rho"):
        assert g[name] == pytest.approx(ref[name], rel=1e-10, abs=1e-12), name


def test_greeks_match_finite_differences():
    o = EuropeanOption(strike=105.0, maturity=0.7, kind="call")
    m = GBM(spot=100.0, rate=0.03, vol=0.25, div=0.01)
    g = analytic.greeks(o, m)
    h = 1e-4

    def p(**kw):
        return analytic.price(EuropeanOption(105.0, kw.get("T", 0.7), "call"),
                              GBM(kw.get("S", 100.0), kw.get("r", 0.03), kw.get("sigma", 0.25), 0.01))

    assert g["delta"] == pytest.approx((p(S=100 + h) - p(S=100 - h)) / (2 * h), rel=1e-6)
    assert g["gamma"] == pytest.approx((p(S=100 + h) - 2 * p() + p(S=100 - h)) / h ** 2, rel=1e-4)
    assert g["vega"] == pytest.approx((p(sigma=0.25 + h) - p(sigma=0.25 - h)) / (2 * h), rel=1e-6)
    assert g["rho"] == pytest.approx((p(r=0.03 + h) - p(r=0.03 - h)) / (2 * h), rel=1e-6)
    assert g["theta"] == pytest.approx(-(p(T=0.7 + h) - p(T=0.7 - h)) / (2 * h), rel=1e-6)
