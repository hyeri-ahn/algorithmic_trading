import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from scipy.cluster.hierarchy import linkage, leaves_list
from scipy.spatial.distance import squareform
from matplotlib.patches import Patch
import warnings
warnings.filterwarnings("ignore")

# ── 1. ASSETS & CONSTANTS ──────────────────────────────────────────────────────
TECH   = ["NVDA", "AVGO", "PLTR", "NOW", "AMD"]
ENERGY = ["CEG", "PWR", "VST", "ETN", "CAT"]
ALL    = TECH + ENERGY

START_DATE           = "2022-01-01"   # PWR 교체 → 2022부터 확장
END_DATE             = "2025-12-31"
VOLATILITY_THRESHOLD = 0.50           # AI주 구조적 고변동성 반영
MAX_WEIGHT           = 0.15
LOOKBACK_MONTHS      = 6              # 월별 리밸런싱 훈련 기간
RISK_FREE_RATE       = 0.045          # 샤프 비율 계산용 무위험 수익률

# ── 2. DOWNLOAD DATA ───────────────────────────────────────────────────────────
print("📥 Downloading price data...")
raw = yf.download(ALL, start=START_DATE, end=END_DATE, auto_adjust=True, progress=False)

if isinstance(raw.columns, pd.MultiIndex):
    raw = raw["Close"]
else:
    raw = raw["Close"]

raw.columns = [str(c) for c in raw.columns]
raw.index   = pd.to_datetime(raw.index).tz_localize(None)
raw         = raw[ALL].dropna()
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

# ── 4. APPLY 15% CAP (iterative) ──────────────────────────────────────────────
def apply_cap(weights, cap=0.15):
    weights = weights.copy().astype(float)
    for _ in range(100):
        exceeded = weights > cap
        if not exceeded.any():
            break
        weights[exceeded] = cap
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

# ── 6. COMPUTE WEIGHTS (snapshot — for reference) ─────────────────────────────
weights = hrp_weights(returns)
weights = apply_cap(weights, MAX_WEIGHT)

if vol_regime == "HIGH":
    for t in TECH:
        weights[t] = max(0, weights[t] - 0.02)
    for e in ENERGY:
        weights[e] = weights[e] + 0.02
    weights = apply_cap(weights, MAX_WEIGHT)

# ── 7. PORTFOLIO STATS (snapshot) ─────────────────────────────────────────────
cov      = returns.cov() * 252
mu       = returns.mean() * 252
w_arr    = weights.reindex(ALL).values
port_ret = float(mu.reindex(ALL).values @ w_arr)
port_vol = float(np.sqrt(w_arr @ cov.reindex(ALL).reindex(ALL, axis=1).values @ w_arr))
sharpe   = (port_ret - RISK_FREE_RATE) / port_vol

print("=" * 50)
print("📈 PORTFOLIO RESULTS (snapshot)")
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

# ── 8. MONTHLY REBALANCING BACKTEST ───────────────────────────────────────────
print("\n⏳ Running monthly rebalancing backtest...")

def monthly_rebalance_backtest(returns):
    """
    매월 첫 거래일마다 직전 LOOKBACK_MONTHS개월 returns로
    HRP 재산출 → 해당 월 비중 적용. Look-ahead bias 없음.
    반환: port_daily (Series), weights_history (DataFrame)
    """
    from pandas.tseries.offsets import BMonthBegin
    rebal_dates = pd.date_range(
        start=returns.index[LOOKBACK_MONTHS * 21],
        end=returns.index[-1],
        freq=BMonthBegin()
    )
    port_returns  = []
    weights_hist  = {}
    trigger_count = 0

    for i, rebal_date in enumerate(rebal_dates):
        train = returns.loc[:rebal_date].iloc[-(LOOKBACK_MONTHS * 21):]
        if len(train) < 60:
            continue

        w = hrp_weights(train)
        w = apply_cap(w, MAX_WEIGHT)

        latest_tech_vol = float(
            train[TECH].rolling(21).std().mean(axis=1).iloc[-1] * np.sqrt(252)
        )
        if latest_tech_vol > VOLATILITY_THRESHOLD:
            trigger_count += 1
            for t in TECH:
                w[t] = max(0, w[t] - 0.02)
            for e in ENERGY:
                w[e] = w[e] + 0.02
            w = apply_cap(w, MAX_WEIGHT)

        next_date = rebal_dates[i + 1] if i + 1 < len(rebal_dates) else returns.index[-1]
        period    = returns.loc[rebal_date:next_date]
        port_returns.append((period @ w.reindex(ALL)).rename("ret"))
        weights_hist[rebal_date] = w

    port_daily      = pd.concat(port_returns).sort_index()
    port_daily      = port_daily[~port_daily.index.duplicated(keep="first")]
    weights_history = pd.DataFrame(weights_hist).T

    print(f"\n  Rebalancing periods : {len(rebal_dates)}")
    print(f"  Trigger fired       : {trigger_count} times "
          f"({trigger_count/len(rebal_dates):.0%} of periods)")
    return port_daily, weights_history

port_daily, weights_history = monthly_rebalance_backtest(returns)
port_value = (1 + port_daily).cumprod() * 10000

# ── 벤치마크 ──────────────────────────────────────────────────────────────────
print("\n📥 Downloading benchmarks (QQQ, SPY)...")

def get_bm_value(ticker):
    r = yf.download(ticker, start=START_DATE, end=END_DATE,
                    auto_adjust=True, progress=False)["Close"]
    if isinstance(r, pd.DataFrame):
        r = r.iloc[:, 0]
    r.index = pd.to_datetime(r.index).tz_localize(None)
    return (1 + r.pct_change().dropna()).cumprod() * 10000

qqq_value = get_bm_value("QQQ")
spy_value = get_bm_value("SPY")
eq_weights = pd.Series(1 / len(ALL), index=ALL)
eq_daily   = returns @ eq_weights.reindex(ALL)
eq_value   = (1 + eq_daily).cumprod() * 10000

common = (port_value.index
          .intersection(spy_value.index)
          .intersection(qqq_value.index)
          .intersection(eq_value.index))
port_plot = port_value.loc[common]
spy_plot  = spy_value.loc[common]
qqq_plot  = qqq_value.loc[common]
eq_plot   = eq_value.loc[common]

# ── 성과 지표 테이블 ───────────────────────────────────────────────────────────
def calc_stats(daily_ret, label):
    ann_r  = daily_ret.mean() * 252
    ann_v  = daily_ret.std()  * np.sqrt(252)
    sharpe = (ann_r - RISK_FREE_RATE) / ann_v
    cum    = (1 + daily_ret).cumprod()
    dd     = (cum - cum.cummax()) / cum.cummax()
    mdd    = dd.min()
    calmar = ann_r / abs(mdd) if mdd != 0 else 0
    return {"Strategy": label, "Ann.Ret": f"{ann_r:.1%}",
            "Ann.Vol": f"{ann_v:.1%}", "Sharpe": f"{sharpe:.2f}",
            "MDD": f"{mdd:.1%}", "Calmar": f"{calmar:.2f}"}

qqq_daily = qqq_value.pct_change().dropna()
spy_daily = spy_value.pct_change().dropna()

rows = [
    calc_stats(port_daily,                            "HRP Barbell"),
    calc_stats(eq_daily.loc[common],                  "Equal Weight"),
    calc_stats(qqq_daily.loc[common],                 "QQQ"),
    calc_stats(spy_daily.loc[common],                 "SPY"),
]

print(f"\n  HRP Portfolio  : $10,000 → ${port_plot.iloc[-1]:,.0f}  ({(port_plot.iloc[-1]/10000-1):+.1%})")
print(f"  Equal Weight   : $10,000 → ${eq_plot.iloc[-1]:,.0f}  ({(eq_plot.iloc[-1]/10000-1):+.1%})")
print(f"  QQQ Benchmark  : $10,000 → ${qqq_plot.iloc[-1]:,.0f}  ({(qqq_plot.iloc[-1]/10000-1):+.1%})")
print(f"  SPY Benchmark  : $10,000 → ${spy_plot.iloc[-1]:,.0f}  ({(spy_plot.iloc[-1]/10000-1):+.1%})")

try:
    from tabulate import tabulate
    print("\n" + tabulate(rows, headers="keys", tablefmt="rounded_outline"))
except ImportError:
    for r in rows:
        print("  " + "  ".join(f"{k}: {v}" for k, v in r.items()))

# ── 9. PLOTS ───────────────────────────────────────────────────────────────────
hrp_stats  = rows[0]
energy_vol = returns[ENERGY].rolling(21).std().mean(axis=1) * np.sqrt(252)

fig = plt.figure(figsize=(18, 16))
plt.rcParams['figure.facecolor'] = 'white'
gs  = gridspec.GridSpec(3, 2, figure=fig,
                        height_ratios=[3, 2.5, 1.8],
                        hspace=0.38, wspace=0.3)

# ── 행 1 (전체 폭) — 누적 수익률 ──────────────────────────────────────────────
ax1a = fig.add_subplot(gs[0, :])
ax1a.plot(port_plot, color="royalblue", linewidth=2.5, zorder=5,
    label=f"HRP Barbell  Ret:{hrp_stats['Ann.Ret']} | Sharpe:{hrp_stats['Sharpe']} | MDD:{hrp_stats['MDD']}")
ax1a.plot(eq_plot,  color="darkorange", linewidth=1.8, linestyle="-.",
    label=f"Equal Weight ({(eq_plot.iloc[-1]/10000-1):+.1%})")
ax1a.plot(qqq_plot, color="purple",     linewidth=1.5, linestyle="--",
    label=f"QQQ  ({(qqq_plot.iloc[-1]/10000-1):+.1%})")
ax1a.plot(spy_plot, color="gray",       linewidth=1.2, linestyle=":",
    label=f"SPY  ({(spy_plot.iloc[-1]/10000-1):+.1%})")
ax1a.axhline(10000, color="black", linewidth=0.6, linestyle=":")

sharpe_text = "\n".join([f"{r['Strategy']:<14} {r['Sharpe']}" for r in rows])
ax1a.text(0.01, 0.97, f"Sharpe Ratios\n{sharpe_text}",
    transform=ax1a.transAxes, fontsize=9, verticalalignment='top',
    bbox=dict(boxstyle='round', facecolor='white', alpha=0.85, edgecolor='lightgray'))
ax1a.set_title("HRP vs Equal Weight vs QQQ vs SPY (Starting $10,000)",
    fontsize=13, fontweight="bold")
ax1a.set_ylabel("Portfolio Value ($)")
ax1a.legend(fontsize=9)
ax1a.grid(True, alpha=0.3)

# ── 행 2 좌 — 비중 수평 막대 (최신 리밸런싱) ──────────────────────────────────
ax2 = fig.add_subplot(gs[1, 0])
sorted_w   = weights_history.iloc[-1].sort_values(ascending=True)
bar_colors = ["royalblue" if t in TECH else "seagreen" for t in sorted_w.index]
ax2.barh(sorted_w.index, sorted_w.values, color=bar_colors, edgecolor="white")
ax2.axvline(MAX_WEIGHT, color="red", linestyle="--", linewidth=1.2, label="15% Cap")
for i, (t, v) in enumerate(sorted_w.items()):
    ax2.text(v + 0.003, i, f"{v:.1%}", va="center", fontsize=8)
ax2.set_title("HRP Allocation Weights (Latest Rebalancing)", fontsize=11, fontweight="bold")
ax2.set_xlabel("Weight")
ax2.legend(fontsize=8)
ax2.grid(axis="x", alpha=0.3)

# ── 행 2 우 — Tech + Energy 롤링 변동성 비교 ──────────────────────────────────
ax3 = fig.add_subplot(gs[1, 1])
ax3.plot(tech_vol,   color="darkorange", linewidth=1.8,
    label=f"Tech Vol (latest: {tech_vol.iloc[-1]:.0%})")
ax3.plot(energy_vol, color="seagreen",   linewidth=1.5, linestyle="--",
    label=f"Energy Vol (latest: {energy_vol.iloc[-1]:.0%})")
ax3.axhline(VOLATILITY_THRESHOLD, color="red", linestyle="--",
    linewidth=1.2, label=f"Threshold {VOLATILITY_THRESHOLD:.0%}")
ax3.fill_between(tech_vol.index, tech_vol, VOLATILITY_THRESHOLD,
    where=(tech_vol > VOLATILITY_THRESHOLD), alpha=0.15, color="red")
ax3.set_title("Tech vs Energy Rolling Volatility (21d)", fontsize=11, fontweight="bold")
ax3.set_ylabel("Annualized Volatility")
ax3.legend(fontsize=8)
ax3.grid(True, alpha=0.3)

# ── 행 3 (전체 폭) — 월별 수익률 히트맵 ──────────────────────────────────────
ax4 = fig.add_subplot(gs[2, :])
monthly = port_daily.resample("ME").apply(lambda x: (1 + x).prod() - 1)
df_m = monthly.to_frame("ret")
df_m["year"]  = df_m.index.year
df_m["month"] = df_m.index.month
pivot = df_m.pivot(index="year", columns="month", values="ret")
pivot.columns = ["Jan","Feb","Mar","Apr","May","Jun",
                 "Jul","Aug","Sep","Oct","Nov","Dec"][:len(pivot.columns)]
sns.heatmap(pivot, annot=True, fmt=".1%", center=0,
    cmap="RdYlGn", ax=ax4, linewidths=0.5, linecolor="white",
    cbar_kws={"shrink": 0.4, "label": "Monthly Return"})
ax4.set_title("Monthly Returns — HRP Barbell Portfolio", fontsize=11, fontweight="bold")
ax4.set_xlabel("")
ax4.set_ylabel("")

fig.legend(handles=[Patch(facecolor="royalblue", label="Tech (AI Enablers)"),
                    Patch(facecolor="seagreen",  label="Energy & Industrials")],
           loc="upper right", fontsize=10)

plt.suptitle(
    "AI Infrastructure & Energy Barbell Strategy (HRP)\n"
    "Hierarchical Risk Parity | Monthly Rebalancing | 15% Single-Asset Cap | Vol Threshold 50%",
    fontsize=14, fontweight="bold")
plt.savefig("barbell_strategy_v3.png", dpi=200, bbox_inches="tight")
plt.show()
print("\n✅ Saved: barbell_strategy_v3.png")
