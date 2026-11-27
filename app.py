"""
Streamlit app: Conservative ETF portfolio for young professionals (Group L, 2270 Financial Modeling).

The user can change the portfolio weights, the rebalancing frequency, the transaction cost,
the main benchmark and the start of the sample, and immediately see the effect on
cumulative performance and on the performance measures.

All calculations (data preparation, backtest, performance measures) are copied from the
group notebook so that, with the default settings, the app reproduces the notebook's numbers.
"""

import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf

# ----------------------------------------------------------------------------------------
# Settings (identical to the notebook, Part 1 and Part 2)
# ----------------------------------------------------------------------------------------
START = "2011-10-01"
END = "2026-11-01"  # exclusive -> last full month is October 2026

ASSETS = {
    "ACWI": "Global equity (growth core)",
    "ACWV": "Global minimum-volatility equity (defensive equity)",
    "AGG": "US investment-grade bonds (stability)",
    "SHY": "1-3 year US Treasuries (low-risk ballast)",
    "IAU": "Physical gold (diversifier)",
}
BENCHMARKS = {
    "AOM": "AOM: iShares Core Moderate Allocation (40/60 fund)",
    "ACWI": "ACWI: 100% global equity",
    "AOK": "AOK: iShares Core Conservative Allocation (30/70 fund)",
}
DEFAULT_WEIGHTS = {"ACWI": 25, "ACWV": 15, "AGG": 35, "SHY": 15, "IAU": 10}  # in %
RF_TICKER = "^IRX"
TICKERS = list(ASSETS) + [b for b in BENCHMARKS if b not in ASSETS]
PERIODS_PER_YEAR = 12

REBALANCE_OPTIONS = {
    "Quarterly (our strategy)": "Q",
    "Monthly": "M",
    "Annually (December)": "A",
    "Never (buy and hold)": "none",
}

COLORS = {"Portfolio": "#257de0", "AOM": "#00b894", "ACWI": "#f47230", "AOK": "#8e44ad"}


# ----------------------------------------------------------------------------------------
# Data (notebook Part 1, sections 3-7)
# ----------------------------------------------------------------------------------------
def download_close(tickers, start, end, retries=3):
    """Download adjusted daily closing prices; one column per ticker."""
    for attempt in range(1, retries + 1):
        raw = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)
        if not raw.empty:
            close = raw["Close"]
            if isinstance(close, pd.Series):
                close = close.to_frame(tickers[0])
            missing = [t for t in tickers if t not in close.columns or close[t].dropna().empty]
            if not missing:
                return close[tickers]
        time.sleep(5 * attempt)
    raise RuntimeError("Download from Yahoo Finance failed. Please reload the page in a minute.")


@st.cache_data(ttl=24 * 3600, show_spinner="Downloading prices from Yahoo Finance...")
def load_data():
    prices_daily = download_close(TICKERS, START, END)
    rf_daily = download_close([RF_TICKER], START, END)[RF_TICKER]

    prices_monthly = prices_daily.resample("ME").last()
    returns_monthly = prices_monthly.pct_change().iloc[1:]

    # Risk-free rate known at the start of the month (lagged one month, no look-ahead)
    rf_monthly = (rf_daily.resample("ME").last() / 100 / 12).shift(1)
    rf_monthly.name = "RF"

    return returns_monthly.join(rf_monthly, how="left").dropna()


# ----------------------------------------------------------------------------------------
# Backtest (notebook Part 2, section 10)
# ----------------------------------------------------------------------------------------
def is_rebalance_month(date, freq):
    if freq == "M":
        return True
    if freq == "Q":
        return date.month in (3, 6, 9, 12)
    if freq == "A":
        return date.month == 12
    return False


def backtest(returns, target_weights, rebalance="Q", cost_bps=0.0):
    tickers = list(target_weights)
    target = pd.Series(target_weights, dtype=float)
    r = returns[tickers]
    cost_rate = cost_bps / 10_000

    w = target.copy()
    rows = []
    for date, r_t in r.iterrows():
        r_p = (w * r_t).sum()
        w_drift = w * (1 + r_t) / (1 + r_p)
        if is_rebalance_month(date, rebalance):
            turnover = (target - w_drift).abs().sum()
            cost = turnover * cost_rate
            w = target.copy()
        else:
            turnover, cost = 0.0, 0.0
            w = w_drift
        r_net = (1 + r_p) * (1 - cost) - 1
        rows.append({"Date": date, "Portfolio": r_net, "Turnover": turnover, "Cost": cost})
    return pd.DataFrame(rows).set_index("Date")


# ----------------------------------------------------------------------------------------
# Performance measures (notebook Part 3, section 14)
# ----------------------------------------------------------------------------------------
def growth_of_one(returns):
    returns = returns.to_frame() if isinstance(returns, pd.Series) else returns
    growth = (1 + returns).cumprod()
    start = pd.DataFrame(1.0, index=[returns.index[0] - pd.offsets.MonthEnd(1)], columns=returns.columns)
    return pd.concat([start, growth])


def drawdowns(returns):
    g = growth_of_one(returns)
    return g / g.cummax() - 1


def capm_regression(r, b, rf):
    y, x = r - rf, b - rf
    beta = y.cov(x) / x.var()
    alpha = y.mean() - beta * x.mean()
    resid = y - alpha - beta * x
    n = len(y)
    s = np.sqrt((resid ** 2).sum() / (n - 2))
    se_alpha = s * np.sqrt(1 / n + x.mean() ** 2 / ((x - x.mean()) ** 2).sum())
    return {"alpha": alpha, "beta": beta, "t_alpha": alpha / se_alpha}


def absolute_metrics(r, rf, periods=PERIODS_PER_YEAR):
    ex = r - rf
    years = len(r) / periods
    return pd.Series({
        "Annualized average return": r.mean() * periods,
        "Annualized compound return (CAGR)": (1 + r).prod() ** (1 / years) - 1,
        "Annualized volatility": r.std() * np.sqrt(periods),
        "Sharpe ratio": ex.mean() * periods / (ex.std() * np.sqrt(periods)),
        "Maximum drawdown": drawdowns(r).iloc[:, 0].min(),
    })


def relative_metrics(r, b, rf, periods=PERIODS_PER_YEAR):
    reg = capm_regression(r, b, rf)
    active = r - b
    te = active.std() * np.sqrt(periods)
    return pd.Series({
        "Beta (not annualized)": reg["beta"],
        "Alpha (annualized)": reg["alpha"] * periods,
        "Alpha t-statistic": reg["t_alpha"],
        "Tracking error (annualized)": te,
        "Information ratio": active.mean() * periods / te,
    })


PCT_ROWS = {"Annualized average return", "Annualized compound return (CAGR)", "Annualized volatility",
            "Maximum drawdown", "Alpha (annualized)", "Tracking error (annualized)"}


def fmt(row, v):
    return f"{v:.2%}" if row in PCT_ROWS else f"{v:.2f}"


# ----------------------------------------------------------------------------------------
# Page
# ----------------------------------------------------------------------------------------
st.set_page_config(page_title="Conservative ETF Portfolio Backtest", layout="wide")
st.title("Conservative ETF portfolio for young professionals")
st.caption("2270 Financial Modeling, Nova SBE, Group L. Monthly total returns in USD from Yahoo Finance "
           "(yfinance). Calculations are identical to the group notebook.")

data = load_data()

# ---- Sidebar: assumptions the user can change ----
st.sidebar.header("Change the assumptions")

st.sidebar.subheader("1. Target weights (%)")
raw_w = {t: st.sidebar.slider(f"{t}: {desc}", 0, 100, DEFAULT_WEIGHTS[t], 5) for t, desc in ASSETS.items()}
total = sum(raw_w.values())
if total == 0:
    st.error("At least one weight must be above 0%.")
    st.stop()
weights = {t: v / total for t, v in raw_w.items() if v > 0}
if total != 100:
    st.sidebar.warning(f"Weights add up to {total}%. They are rescaled to 100%.")

st.sidebar.subheader("2. Rebalancing and costs")
rebalance_label = st.sidebar.selectbox("Rebalancing frequency", list(REBALANCE_OPTIONS))
rebalance = REBALANCE_OPTIONS[rebalance_label]
cost_bps = st.sidebar.slider("Transaction cost (bps of amount traded)", 0, 50, 10, 5)

st.sidebar.subheader("3. Benchmark and sample")
main_bm = st.sidebar.selectbox("Main benchmark", list(BENCHMARKS), format_func=lambda b: BENCHMARKS[b])
years = sorted(set(data.index.year))
start_year = st.sidebar.select_slider("Start of evaluation (January of)", options=years, value=years[0])

if st.sidebar.button("Reset to our strategy"):
    st.session_state.clear()
    st.rerun()

# ---- Calculations ----
sample = data[data.index.year >= start_year]
bt = backtest(sample, weights, rebalance, cost_bps)
results = pd.concat([bt["Portfolio"], sample[[main_bm]], sample["RF"]], axis=1)
rf = results["RF"]

abs_table = pd.DataFrame({c: absolute_metrics(results[c], rf) for c in ["Portfolio", main_bm]})
rel = relative_metrics(results["Portfolio"], results[main_bm], rf)

# ---- Headline numbers ----
st.subheader(f"Results, {results.index[0]:%b %Y} to {results.index[-1]:%b %Y} ({len(results)} months)")
c1, c2, c3, c4 = st.columns(4)
p, b = abs_table["Portfolio"], abs_table[main_bm]
c1.metric("Annualized average return", f"{p['Annualized average return']:.2%}",
          f"{p['Annualized average return'] - b['Annualized average return']:+.2%} vs {main_bm}")
c2.metric("Annualized volatility", f"{p['Annualized volatility']:.2%}",
          f"{p['Annualized volatility'] - b['Annualized volatility']:+.2%} vs {main_bm}", delta_color="inverse")
c3.metric("Sharpe ratio", f"{p['Sharpe ratio']:.2f}", f"{p['Sharpe ratio'] - b['Sharpe ratio']:+.2f} vs {main_bm}")
c4.metric("Maximum drawdown", f"{p['Maximum drawdown']:.2%}",
          f"{p['Maximum drawdown'] - b['Maximum drawdown']:+.2%} vs {main_bm}")

# ---- Figure: growth of 1 and drawdowns ----
cols = ["Portfolio", main_bm]
g = growth_of_one(results[cols])
dd = drawdowns(results[cols])
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True,
                               gridspec_kw={"height_ratios": [2.2, 1], "hspace": 0.08})
for c in cols:
    label = "Your portfolio" if c == "Portfolio" else BENCHMARKS[c]
    ax1.plot(g.index, g[c], color=COLORS[c], lw=2.2 if c == "Portfolio" else 1.6, label=label)
    ax2.plot(dd.index, dd[c], color=COLORS[c], lw=1.5)
ax1.axhline(1, color="#666666", lw=0.8, ls="--")
ax1.set_ylabel("Value of 1 invested")
ax1.legend(frameon=False, loc="upper left")
ax2.set_ylabel("Drawdown")
ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
for ax in (ax1, ax2):
    ax.grid(axis="y", color="#e5e5e5")
    ax.spines[["top", "right"]].set_visible(False)
st.pyplot(fig)

# ---- Tables ----
left, right = st.columns(2)
with left:
    st.markdown("**Absolute performance**")
    shown = abs_table.rename(columns={"Portfolio": "Your portfolio"})
    st.table(pd.DataFrame({c: [fmt(r, shown.loc[r, c]) for r in shown.index] for c in shown}, index=shown.index))
with right:
    st.markdown(f"**Relative to {main_bm}**")
    st.table(pd.DataFrame({f"vs {main_bm}": [fmt(r, v) for r, v in rel.items()]}, index=rel.index))

turnover = bt["Turnover"].sum() / (len(bt) / PERIODS_PER_YEAR)
st.caption(f"Weights used: " + ", ".join(f"{t} {w:.0%}" for t, w in weights.items())
           + f" | Rebalancing: {rebalance_label} | Cost: {cost_bps} bps | Average annual turnover: {turnover:.1%}")

with st.expander("Calculation assumptions"):
    st.markdown(
        "- Monthly simple total returns from month-end adjusted closing prices (dividends reinvested), USD.\n"
        "- Portfolio returns are net of transaction costs, charged on the amount traded at each rebalance.\n"
        "- Risk-free rate: 13-week US T-bill (^IRX), ÷100 ÷12, lagged one month (known at the start of the month).\n"
        "- Average return and alpha ×12; volatility and tracking error ×√12. Beta is **not** annualized.\n"
        "- Alpha and beta: OLS of portfolio excess returns on benchmark excess returns.\n"
        "- Information ratio: annualized average return difference ÷ tracking error.\n"
        "- Weights are fixed in advance, so no look-ahead. Past performance does not guarantee future results."
    )
