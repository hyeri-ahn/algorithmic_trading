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
print("📥 Downloading stock data...")
raw = yf.download(ALL, start="2023-01-01", end="2025-01-01", auto_adjust=True, progress=False)

# Fix: flatten MultiIndex columns if needed
if isinstance(raw.columns, pd.MultiIndex):
    raw = raw["Close"]
else:
    raw = raw["Close"]

raw.columns = [str(c) for c in raw.columns]
raw.index   = pd.to_datetime(raw.index).tz_localize(None)
raw         = raw[ALL].dropna()
print(f"✅ Got {len(raw)} trading days\n")

returns = raw.pct_change().dropna()

# ── 3. HRP (no external library needed) ────────────────────────────────────────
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

# ── 4. CAP FUNCTION (iterative — guaranteed ≤ 15%) ────────────────────────────
def apply_cap(weights, cap):
    w = weights.copy().astype(float)
    for _ in range(1000):
        over  = w[w > cap + 1e-9].index
        if len(over) == 0:
            break
        under = w[w < cap].index
        excess = (w[over] - cap).sum()
        w[over] = cap
        if len(under) > 0:
            w[under] += excess * (w[under] / w[under].sum())
    return w / w.sum()

# ── 5. VOLATILITY TRIGGER ──────────────────────────────────────────────────────
tech_vol   = returns[TECH].rolling(21).std().mean(axis=1) * np.sqrt(252)
latest_vol = float(tech_vol.iloc[-1])
vol_regime = "HIGH" if latest_vol > VOLATILITY_THRESHOLD else "NORMAL"

print(f"📊 Tech Volatility (latest): {latest_vol:.1%}")
print(f"🔔 Regime: {vol_regime}\n")

# ── 6. COMPUTE WEIGHTS ─────────────────────────────────────────────────────────
weights = hrp_weights(returns)
weights = apply_cap(weights, MAX_WEIGHT)

if vol_regime == "HIGH":
    for t in TECH:
        weights[t] = max(0, weights[t] - 0.02)
    for e in ENERGY:
        weights[e] = weights[e] + 0.02
    weights = apply_cap(weights, MAX_WEIGHT)

weights = weights.reindex(ALL)

print("📌 Final Weights:")
for ticker, w in weights.sort_values(ascending=False).items():
    side = "🔵 TECH" if ticker in TECH else "🟢 ENERGY"
    print(f"  {side}  {ticker:<6} {w:.1%}")
print(f"\n  Max weight   : {weights.max():.1%}  (cap = {MAX_WEIGHT:.0%})")
print(f"  Total Tech   : {weights[TECH].sum():.1%}")
print(f"  Total Energy : {weights[ENERGY].sum():.1%}")

# ── 7. PORTFOLIO STATS ─────────────────────────────────────────────────────────
cov      = returns.cov() * 252
mu       = returns.mean() * 252
w_arr    = weights.values
port_ret = float(mu.values @ w_arr)
port_vol = float(np.sqrt(w_arr @ cov.values @ w_arr))
sharpe   = port_ret / port_vol

print(f"\n{'='*50}")
print(f"Expected Annual Return : {port_ret:.2%}")
print(f"Annual Volatility      : {port_vol:.2%}")
print(f"Sharpe Ratio           : {sharpe:.2f}")

# ── 8. BACKTEST ────────────────────────────────────────────────────────────────
print("\n⏳ Running backtest...")

# HRP portfolio
port_daily = returns @ weights
port_value = (1 + port_daily).cumprod() * 10000

# Equal weight portfolio (5% each — same stocks, different allocation)
eq_weights = pd.Series(1 / len(ALL), index=ALL)
eq_daily   = returns @ eq_weights
eq_value   = (1 + eq_daily).cumprod() * 10000

# SPY benchmark
print("📥 Downloading SPY and QQQ...")
def get_benchmark(ticker):
    raw = yf.download(ticker, start="2023-01-01", end="2025-01-01",
                      auto_adjust=True, progress=False)["Close"]
    if isinstance(raw, pd.DataFrame):
        raw = raw.iloc[:, 0]
    raw.index = pd.to_datetime(raw.index).tz_localize(None)
    return (1 + raw.pct_change().dropna()).cumprod() * 10000

spy_value = get_benchmark("SPY")
qqq_value = get_benchmark("QQQ")

# Align all on common dates
common    = port_value.index.intersection(spy_value.index).intersection(
            eq_value.index).intersection(qqq_value.index)
port_plot = port_value.loc[common]
eq_plot   = eq_value.loc[common]
spy_plot  = spy_value.loc[common]
qqq_plot  = qqq_value.loc[common]

port_gain = port_plot.iloc[-1] / 10000 - 1
eq_gain   = eq_plot.iloc[-1]   / 10000 - 1
spy_gain  = spy_plot.iloc[-1]  / 10000 - 1
qqq_gain  = qqq_plot.iloc[-1]  / 10000 - 1

print(f"\n  HRP Portfolio  : $10,000 → ${port_plot.iloc[-1]:,.0f}  ({port_gain:+.1%})")
print(f"  Equal Weight   : $10,000 → ${eq_plot.iloc[-1]:,.0f}  ({eq_gain:+.1%})")
print(f"  QQQ Benchmark  : $10,000 → ${qqq_plot.iloc[-1]:,.0f}  ({qqq_gain:+.1%})")
print(f"  SPY Benchmark  : $10,000 → ${spy_plot.iloc[-1]:,.0f}  ({spy_gain:+.1%})")

# Volatility comparison
port_vol_daily = port_daily.std() * np.sqrt(252)
eq_vol_daily   = eq_daily.std()   * np.sqrt(252)
print(f"\n  HRP Volatility        : {port_vol_daily:.1%}")
print(f"  Equal Weight Volatility: {eq_vol_daily:.1%}")

# ── 9. PLOTS ───────────────────────────────────────────────────────────────────
fig = plt.figure(figsize=(16, 12))
gs  = gridspec.GridSpec(2, 2, figure=fig)

# (a) Portfolio vs Equal Weight vs QQQ vs SPY
ax1 = fig.add_subplot(gs[0, :])
ax1.plot(port_plot, color="royalblue",  linewidth=2.5,
         label=f"HRP Barbell Portfolio  ({port_gain:+.1%})")
ax1.plot(eq_plot,   color="darkorange", linewidth=2,   linestyle="-.",
         label=f"Equal Weight (5% each) ({eq_gain:+.1%})")
ax1.plot(qqq_plot,  color="purple",     linewidth=1.5, linestyle="--",
         label=f"QQQ (NASDAQ 100)       ({qqq_gain:+.1%})")
ax1.plot(spy_plot,  color="gray",       linewidth=1.5, linestyle=":",
         label=f"SPY (S&P 500)          ({spy_gain:+.1%})")
ax1.axhline(10000, color="black", linestyle=":", linewidth=0.8)
ax1.set_title("HRP vs Equal Weight vs QQQ vs SPY (Starting $10,000)",
              fontsize=14, fontweight="bold")
ax1.set_ylabel("Portfolio Value ($)")
ax1.legend(fontsize=11)
ax1.grid(True, alpha=0.3)

# (b) Weights
ax2 = fig.add_subplot(gs[1, 0])
sorted_w = weights.sort_values(ascending=False)
tickers  = list(sorted_w.index)
w_vals   = list(sorted_w.values)
colors   = ["royalblue" if t in TECH else "seagreen" for t in tickers]
bars     = ax2.bar(tickers, w_vals, color=colors, edgecolor="white")
ax2.axhline(MAX_WEIGHT, color="red", linestyle="--", linewidth=1.5, label="15% Cap")
ax2.set_title("HRP Allocation Weights (All ≤ 15%)", fontsize=12, fontweight="bold")
ax2.set_ylabel("Weight")
ax2.set_ylim(0, 0.20)
ax2.legend()
ax2.tick_params(axis="x", rotation=45)
for bar, val in zip(bars, w_vals):
    ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.002,
             f"{val:.1%}", ha="center", va="bottom", fontsize=8)

# (c) Volatility trigger
ax3 = fig.add_subplot(gs[1, 1])
tech_vol.index = pd.to_datetime(tech_vol.index).tz_localize(None)
ax3.plot(tech_vol, color="darkorange", linewidth=1.5, label="Tech Vol (21d rolling)")
ax3.axhline(VOLATILITY_THRESHOLD, color="red", linestyle="--",
            linewidth=1.5, label="25% Threshold")
ax3.fill_between(tech_vol.index, tech_vol, VOLATILITY_THRESHOLD,
                 where=(tech_vol > VOLATILITY_THRESHOLD),
                 alpha=0.2, color="red", label="High Vol Zone")
ax3.set_title("Tech Sector Volatility Trigger", fontsize=12, fontweight="bold")
ax3.set_ylabel("Annualized Volatility")
ax3.legend(fontsize=8)
ax3.grid(True, alpha=0.3)

from matplotlib.patches import Patch
fig.legend(handles=[Patch(facecolor="royalblue", label="Tech (AI Enablers)"),
                    Patch(facecolor="seagreen",  label="Energy & Industrials")],
           loc="upper right", fontsize=10)

plt.suptitle("AI Infrastructure & Energy Barbell Strategy (HRP)",
             fontsize=16, fontweight="bold")
plt.tight_layout()
plt.savefig("barbell_strategy.png", dpi=150, bbox_inches="tight")
plt.show()
print("\n✅ Done! Saved as barbell_strategy.png")
