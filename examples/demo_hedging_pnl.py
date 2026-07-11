"""
demo_hedging_pnl.py
--------------------
The point of this script: Black-Scholes gives you a price. It does not
tell you what happens if the world doesn't cooperate with the assumptions
behind that price. This demo quantifies the two things that actually
matter to a desk that sells options and delta-hedges them:

  1. Volatility risk: selling an option and delta-hedging it is a bet
     that realized vol will undershoot the vol you sold it at. We show
     the hedge P&L distribution flips sign depending on which side of
     that bet you're on.
  2. Hedging-frequency risk: rebalancing more often shrinks the P&L
     variance, but NOT to zero -- it plateaus. The residual is realized-
     variance risk (a property of the single path you happen to draw),
     not a discretization artifact that disappears if you just hedge
     faster.

Run with: python demo_hedging_pnl.py
"""
import numpy as np
import matplotlib.pyplot as plt

from options_pricing.hedging import simulate_hedge_pnl_distribution

S0, K, T, r = 100.0, 100.0, 1.0, 0.05
SIGMA_HEDGE = 0.25          # vol implied by the price we sold the option at
N_PATHS = 5000
N_STEPS_DAILY = 252

# ----------------------------------------------------------------------
# 1) Vol mismatch: does the P&L sign match the textbook prediction?
# ----------------------------------------------------------------------
print("=" * 70)
print("1) Selling & delta-hedging a call priced at sigma_hedge = 25%")
print("=" * 70)

scenarios = {
    "realized 15% (<< 25% sold)": 0.15,
    "realized 20% (< 25% sold)": 0.20,
    "realized 25% (= 25% sold)": 0.25,
    "realized 35% (>> 25% sold)": 0.35,
}

results = {}
for label, sigma_real in scenarios.items():
    pnls = simulate_hedge_pnl_distribution(S0, K, T, r, sigma_real, SIGMA_HEDGE,
                                            N_STEPS_DAILY, N_PATHS, seed=1)
    results[label] = pnls
    print(f"  {label:32s}  mean P&L = {pnls.mean():+7.3f}   "
          f"std = {pnls.std():6.3f}")

print("\n-> Selling implied vol and having realized vol undershoot it is "
      "profitable, on average, for the hedged position -- exactly the "
      "gamma trading intuition every options desk uses to decide whether "
      "an option is 'cheap' or 'expensive'.\n")

fig, ax = plt.subplots(figsize=(9, 5))
for label, pnls in results.items():
    ax.hist(pnls, bins=60, alpha=0.5, label=label, density=True)
ax.axvline(0, color="black", linestyle=":")
ax.set_title("Delta-hedged short-call P&L distribution vs. realized vol\n"
             "(priced & hedged at sigma = 25%, daily rebalancing)")
ax.set_xlabel("Terminal hedge P&L")
ax.set_ylabel("Density")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig("../assets/hedge_pnl_vol_mismatch.png", dpi=120)
print("Saved figure: hedge_pnl_vol_mismatch.png")

# ----------------------------------------------------------------------
# 2) Rebalancing frequency: variance shrinks then plateaus
# ----------------------------------------------------------------------
print("\n" + "=" * 70)
print("2) Hedge P&L variance vs. rebalancing frequency")
print("   (realized vol = 20%, hedge vol = 25% -- a *mismatched* case,")
print("    which is the realistic one: nobody hedges with the exactly")
print("    correct future realized vol)")
print("=" * 70)

SIGMA_REAL_FOR_FREQ_STUDY = 0.20   # deliberately != SIGMA_HEDGE
freqs = [4, 12, 26, 52, 104, 252, 500, 1000]
stds = []
for N in freqs:
    pnls = simulate_hedge_pnl_distribution(S0, K, T, r,
                                            sigma_real=SIGMA_REAL_FOR_FREQ_STUDY,
                                            sigma_hedge=SIGMA_HEDGE,
                                            n_steps=N, n_paths=N_PATHS, seed=2)
    stds.append(pnls.std())
    print(f"  N={N:5d} rebalances/year   std(P&L) = {pnls.std():.4f}")

gain_12_to_52 = stds[freqs.index(12)] - stds[freqs.index(52)]
gain_252_to_1000 = stds[freqs.index(252)] - stds[freqs.index(1000)]
print(f"\n  std reduction going 12 -> 52 rebalances/yr:   {gain_12_to_52:.4f}")
print(f"  std reduction going 252 -> 1000 rebalances/yr: {gain_252_to_1000:.4f}")
print("-> going from monthly to weekly hedging meaningfully cuts risk;\n"
      "   going from daily to hourly barely moves it. The residual isn't\n"
      "   'not hedging often enough' -- it's the irreducible variance of\n"
      "   realized volatility itself over a single path.\n")

fig2, ax2 = plt.subplots(figsize=(9, 5))
ax2.plot(freqs, stds, "o-")
ax2.set_xscale("log")
ax2.set_title("Hedge P&L std vs. rebalancing frequency\n"
              "(shrinks, then plateaus -- doesn't vanish)")
ax2.set_xlabel("Rebalances per year (log scale)")
ax2.set_ylabel("std(hedge P&L)")
ax2.grid(alpha=0.3)
fig2.tight_layout()
fig2.savefig("../assets/hedge_pnl_vs_frequency.png", dpi=120)
print("Saved figure: hedge_pnl_vs_frequency.png")
