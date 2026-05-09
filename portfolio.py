import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.cluster.hierarchy import linkage, leaves_list
from scipy.spatial.distance import squareform
import warnings
warnings.filterwarnings("ignore")

# ── 1. ASSETS ──────────────────────────────────────────────────────────────────
TECH   = ["NVDA", "AVGO", "PLTR", "NOW", "AMD"]
ENERGY = ["CEG", "GEV", "VST", "ETN", "CAT"]
ALL    = TECH + ENERGY

VOLATILITY_THRESHOLD = 0.25
MAX_WEIGHT           = 0.15

# ── 2. DOWNLOAD DATA ───────────────────────────────────────────────────────────
print("📥 Downloading price data...")
raw = yf.download(ALL, start="2023-01-01", end="2025-01-01", auto_adjust=True)["Close"]
raw = raw.dropna()
print(f"✅ Got {len(raw)} trading days\n")

returns = raw.pct_change().dropna()

# ── 3. HRP ─────────────────────────────────────────────────────────────────────
def get_cluster_var(cov, items):
    cov_slice = cov.loc[items, items]
    w = 1 / np.diag(cov_slice.values)
    w /= w.sum()
    return float(w @ cov_slice.values @ w)

def hrp_weights(returns):
    cov  = returns.cov()
    corr = returns.corr()
    dist = np.sqrt((1 - corr) / 2).fillna(0)
    link = linkage(squareform(dist.values), method="single")
    order = leaves_list(link)
    tickers = list(returns.columns[order])
    weights = pd.Series(1.0, index=tickers)
    clusters = [tickers]
    while clusters:
        clusters = [c for c in clusters if len(c) > 1]
        if not clusters:
            break
        new_clusters = []
        for cluster in clusters:
            mid   = len(cluster) // 2
            left  = cluster[:mid]
            right = cluster[mid:]
            var_l = get_cluster_var(cov, left)
            var_r = get_cluster_var(cov, right)
            alpha = 1 - var_l / (var_l + var_r)
            weights[left]  *= alpha
            weights[right] *= (1 - alpha)
            if len(left)  > 1: new_clusters.append(left)
            if len(right) > 1: new_clusters.append(right)
        clusters = new_clusters
    return weights / weights.sum()

# ── 4. APPLY 15% CAP (iterative — fixes the bug) ──────────────────────────────
def apply_cap(weights, cap=0.15):
    weights = weights.copy().astype(float)
    for _ in range(100):                      # repeat until stable
        exceeded = weights > cap
        if not exceeded.any():
            break
        weights[exceeded] = cap               # clip
        remaining = ~exceeded
        leftover = 1.0 - weights[exceeded].sum()
        if weights[remaining].sum() > 0:
            weights[remaining] = (
                weights[remaining] / weights[remaining].sum() * leftover
            )
    return weights / weights.sum()

# ── 5. VOLATILITY TRIGGER ──────────────────────────────────────────────────────
tech_vol   = returns[TECH].rolling(21).std().mean(axis=1) * np.sqrt(252)
latest_vol = tech_vol.iloc[-1]
vol_regime = "HIGH" if latest_vol > VOLATILITY_THRESHOLD else "NORMAL"

print(f"📊 Tech Volatility (latest): {latest_vol:.1%}")
print(f"🔔 Regime: {vol_regime}\n")

# ── 6. COMPUTE WEIGHTS ─────────────────────────────────────────────────────────
weights = hrp_weights(returns)
weights = apply_cap(weights, MAX_WEIGHT)      # fixed cap

if vol_regime == "HIGH":
    for t in TECH:
        weights[t] = max(0, weights[t] - 0.02)
    for e in ENERGY:
        weights[e] = weights[e] + 0.02
    weights = apply_cap(weights, MAX_WEIGHT)  # re-apply cap after adjustment

# ── 7. PORTFOLIO STATS ─────────────────────────────────────────────────────────
cov      = returns.cov() * 252
mu       = returns.mean() * 252
w_arr    = weights.reindex(ALL).values
port_ret = float(mu.reindex(ALL).values @ w_arr)
port_vol = float(np.sqrt(w_arr @ cov.reindex(ALL).reindex(ALL, axis=1).values @ w_arr))
sharpe   = port_ret / port_vol

print("=" * 50)
print("📈 PORTFOLIO RESULTS")
print("=" * 50)
print(f"Expected Annual Return : {port_ret:.2%}")
print(f"Annual Volatility      : {port_vol:.2%}")
print(f"Sharpe Ratio           : {sharpe:.2f}\n")
print("📌 Final Weights:")
for ticker, w in weights.sort_values(ascending=False).items():
    side  = "🔵 TECH" if ticker in TECH else "🟢 ENERGY"
    check = "⚠️ OVER CAP" if w > MAX_WEIGHT + 0.001 else ""
    print(f"  {side}  {ticker:<6} {w:.1%}  {check}")

print(f"\n  Total Tech   : {sum(weights[t] for t in TECH):.1%}")
print(f"  Total Energy : {sum(weights[e] for e in ENERGY):.1%}")
print(f"  Max weight   : {weights.max():.1%} (cap: {MAX_WEIGHT:.0%})")

# ── 8. BACKTEST ────────────────────────────────────────────────────────────────
print("\n⏳ Running backtest...")

# Portfolio
port_daily  = (returns.reindex(columns=ALL) @ weights.reindex(ALL))
port_value  = (1 + port_daily).cumprod() * 10000

# SPY — fixed: align index properly
print("📥 Downloading SPY...")
spy_raw     = yf.download("SPY", start="2023-01-01", end="2025-01-01",
                           auto_adjust=True)["Close"]
spy_returns = spy_raw.pct_change().dropna()
spy_value   = (1 + spy_returns).cumprod() * 10000

# Align both to same dates
common_idx  = port_value.index.intersection(spy_value.index)
port_value  = port_value.loc[common_idx]
spy_value   = spy_value.loc[common_idx]

final_port  = port_value.iloc[-1]
final_spy   = spy_value.iloc[-1]
print(f"\n  Portfolio final value : ${final_port:,.0f} ({(final_port/10000-1):.1%})")
print(f"  SPY final value       : ${final_spy:,.0f} ({(final_spy/10000-1):.1%})")

# ── 9. PLOTS ───────────────────────────────────────────────────────────────────
fig = plt.figure(figsize=(16, 12))
gs  = gridspec.GridSpec(2, 2, figure=fig)

# (a) Portfolio vs SPY — fixed
ax1 = fig.add_subplot(gs[0, :])
ax1.plot(port_value,  label=f"Barbell HRP  (final: ${final_port:,.0f})",
         color="royalblue", linewidth=2)
ax1.plot(spy_value,   label=f"SPY Benchmark (final: ${final_spy:,.0f})",
         color="gray", linewidth=1.5, linestyle="--")
ax1.axhline(10000, color="black", linestyle=":", linewidth=0.8, label="Starting $10,000")
ax1.set_title("Portfolio vs S&P 500 (Starting $10,000)", fontsize=14, fontweight="bold")
ax1.set_ylabel("Portfolio Value ($)")
ax1.legend(); ax1.grid(True, alpha=0.3)

# (b) Weights — all should be ≤ 15% now
ax2 = fig.add_subplot(gs[1, 0])
tickers = list(weights.sort_values(ascending=False).index)
w_vals  = [weights[t] for t in tickers]
colors  = ["royalblue" if t in TECH else "seagreen" for t in tickers]
bars    = ax2.bar(tickers, w_vals, color=colors, edgecolor="white")
ax2.axhline(MAX_WEIGHT, color="red", linestyle="--", linewidth=1.5, label="15% Cap")
ax2.set_title("HRP Allocation Weights (15% Cap Fixed)", fontsize=12, fontweight="bold")
ax2.set_ylabel("Weight"); ax2.set_ylim(0, 0.20); ax2.legend()
ax2.tick_params(axis="x", rotation=45)
for bar, val in zip(bars, w_vals):
    ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.002,
             f"{val:.1%}", ha="center", va="bottom", fontsize=8)

# (c) Volatility trigger
ax3 = fig.add_subplot(gs[1, 1])
ax3.plot(tech_vol, color="darkorange", linewidth=1.5, label="Tech Vol (21d rolling)")
ax3.axhline(VOLATILITY_THRESHOLD, color="red", linestyle="--",
            linewidth=1.5, label="25% Threshold")
ax3.fill_between(tech_vol.index, tech_vol, VOLATILITY_THRESHOLD,
                 where=(tech_vol > VOLATILITY_THRESHOLD),
                 alpha=0.2, color="red", label="High Vol Zone")
ax3.set_title("Tech Sector Volatility Trigger", fontsize=12, fontweight="bold")
ax3.set_ylabel("Annualized Volatility")
ax3.legend(fontsize=8); ax3.grid(True, alpha=0.3)

from matplotlib.patches import Patch
fig.legend(handles=[Patch(facecolor="royalblue", label="Tech (AI Enablers)"),
                    Patch(facecolor="seagreen",  label="Energy & Industrials")],
           loc="upper right", fontsize=10)

plt.suptitle("AI Infrastructure & Energy Barbell Strategy (HRP)",
             fontsize=16, fontweight="bold")
plt.tight_layout()
plt.savefig("barbell_strategy.png", dpi=150, bbox_inches="tight")
plt.show()
print("\n✅ Done! Chart saved as barbell_strategy.png")
