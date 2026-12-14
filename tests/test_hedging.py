"""
Tests for hedging.py

Checks:
  - a delta-hedged option seller profits, on average, when realized vol
    is BELOW the vol used to price/hedge (short gamma wins)
  - ... and loses, on average, when realized vol is ABOVE it
  - the first-order gamma P&L approximation tracks the exact simulated
    P&L closely (high correlation, ~zero mean bias)
  - hedge P&L variance decreases as rebalancing frequency increases, but
    plateaus when realized vol differs from hedge vol: the vol mismatch is
    weighted by the dollar gamma accumulated along each path, which varies
    from path to path and does not shrink with N
  - the plateau disappears when realized vol equals hedge vol: std(P&L)
    then falls like 1/sqrt(N)
  - with a continuous dividend yield q, a correctly hedged option still has
    a mean P&L of zero when realized vol equals hedge vol
"""
import numpy as np
import pytest

from options_pricing.hedging import (
    simulate_hedge_pnl, simulate_hedge_pnl_distribution, gamma_pnl_approx,
)

S0, K, T, r, sigma_hedge = 100.0, 100.0, 1.0, 0.05, 0.25


def test_seller_profits_when_realized_vol_below_hedge_vol():
    pnls = simulate_hedge_pnl_distribution(S0, K, T, r, sigma_real=0.15,
                                            sigma_hedge=sigma_hedge,
                                            n_steps=252, n_paths=3000, seed=1)
    assert pnls.mean() > 0


def test_seller_loses_when_realized_vol_above_hedge_vol():
    pnls = simulate_hedge_pnl_distribution(S0, K, T, r, sigma_real=0.35,
                                            sigma_hedge=sigma_hedge,
                                            n_steps=252, n_paths=3000, seed=1)
    assert pnls.mean() < 0


def test_gamma_approximation_tracks_exact_pnl():
    exact, approx = [], []
    for i in range(300):
        pnl, path = simulate_hedge_pnl(S0, K, T, r, sigma_real=0.20,
                                        sigma_hedge=sigma_hedge, n_steps=252,
                                        seed=i, return_path=True)
        exact.append(pnl)
        approx.append(gamma_pnl_approx(path, K, T, r, sigma_hedge, 252))
    exact, approx = np.array(exact), np.array(approx)
    corr = np.corrcoef(exact, approx)[0, 1]
    assert corr > 0.95
    assert abs((exact - approx).mean()) < 0.1


def test_variance_decreases_with_rebalancing_frequency():
    stds = {}
    for N in (12, 52, 252):
        pnls = simulate_hedge_pnl_distribution(S0, K, T, r, sigma_real=0.20,
                                                sigma_hedge=sigma_hedge,
                                                n_steps=N, n_paths=1500, seed=2)
        stds[N] = pnls.std()
    assert stds[12] > stds[52] > stds[252]


def test_variance_plateaus_rather_than_vanishing():
    std_weekly = simulate_hedge_pnl_distribution(
        S0, K, T, r, 0.20, sigma_hedge, n_steps=52, n_paths=1500, seed=3).std()
    std_daily = simulate_hedge_pnl_distribution(
        S0, K, T, r, 0.20, sigma_hedge, n_steps=252, n_paths=1500, seed=3).std()
    std_intraday = simulate_hedge_pnl_distribution(
        S0, K, T, r, 0.20, sigma_hedge, n_steps=1000, n_paths=1500, seed=3).std()

    big_gain = std_weekly - std_daily
    small_gain = std_daily - std_intraday
    assert small_gain < 0.5 * big_gain


def test_plateau_comes_from_vol_mismatch():
    ratios = {}
    for sigma_real in (0.20, 0.25):
        std_daily = simulate_hedge_pnl_distribution(
            S0, K, T, r, sigma_real, sigma_hedge, n_steps=252, n_paths=2000, seed=4).std()
        std_fine = simulate_hedge_pnl_distribution(
            S0, K, T, r, sigma_real, sigma_hedge, n_steps=2016, n_paths=2000, seed=4).std()
        ratios[sigma_real] = std_fine / std_daily
    assert ratios[0.25] < 0.5
    assert ratios[0.20] > 0.75


def test_dividend_yield_is_hedged_correctly():
    pnls = simulate_hedge_pnl_distribution(S0, K, T, r, sigma_hedge, sigma_hedge,
                                            n_steps=1000, n_paths=2000, seed=5, q=0.03)
    assert abs(pnls.mean()) < 0.05


def test_invalid_option_type_raises():
    with pytest.raises(ValueError):
        simulate_hedge_pnl(S0, K, T, r, 0.2, sigma_hedge, 50, option_type="straddle")
