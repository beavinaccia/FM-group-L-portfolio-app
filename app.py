import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
import yfinance as yf

APP_NAME = "SteadyStart Portfolio"
TEAM = ["Rimi Masai", "Lotta Carola Orban", "Kristof Johannes Weiblen", "Joris Adema", "Beatrice Vinaccia"]

START = "2011-10-01"
END = "2026-11-01"
RF_TICKER = "^IRX"

OUR_WEIGHTS = {"ACWI": 0.25, "ACWV": 0.15, "AGG": 0.35, "SHY": 0.15, "IAU": 0.10}
OUR_REBALANCE = "Q"
OUR_COST_BPS = 10.0

HOLDINGS = {
    "ACWI": ("Global shares", "iShares MSCI ACWI", "Shares"),
    "ACWV": ("Calmer global shares", "iShares MSCI Global Min Vol Factor", "Shares"),
    "AGG": ("US bonds", "iShares Core US Aggregate Bond", "Bonds"),
    "SHY": ("Short-term Treasuries", "iShares 1-3 Year Treasury Bond", "Bonds"),
    "IAU": ("Gold", "iShares Gold Trust", "Gold"),
}
BENCHMARKS = {"AOM": "40/60 fund (AOM)", "AOK": "30/70 fund (AOK)", "ACWI": "100% global shares (ACWI)"}
TICKERS = ["ACWI", "ACWV", "AGG", "SHY", "IAU", "AOM", "AOK"]

PRESETS = {"Safer": (20, 70, 10), "Ours": (40, 50, 10), "Growth": (60, 30, 10)}
REBALANCE_OPTIONS = {"Quarterly": "Q", "Monthly": "M", "Yearly": "A", "Never": "none"}
PERIODS = {"Since 2011": None, "10 years": 10, "5 years": 5}


def download_close(tickers):
    for _ in range(3):
        close = yf.download(tickers, start=START, end=END, auto_adjust=True, progress=False)["Close"]
        if not close.empty:
            return close
        time.sleep(5)
    raise RuntimeError("Download from Yahoo Finance failed. Please reload the page in a minute.")


@st.cache_data(ttl=24 * 3600, show_spinner="Downloading prices from Yahoo Finance...")
def load_data():
    prices = download_close(TICKERS)[TICKERS]
    rf = download_close([RF_TICKER])[RF_TICKER]
    returns = prices.resample("ME").last().pct_change().iloc[1:]
    returns["RF"] = (rf.resample("ME").last() / 100 / 12).shift(1)
    return returns.dropna()


def is_rebalance_month(date, freq):
    if freq == "M":
        return True
    if freq == "Q":
        return date.month in (3, 6, 9, 12)
    if freq == "A":
        return date.month == 12
    return False


def backtest(returns, weights, rebalance, cost_bps):
    target = pd.Series(weights)
    w = target.copy()
    result = []
    for date, r in returns[target.index].iterrows():
        r_p = (w * r).sum()
        w_drift = w * (1 + r) / (1 + r_p)
        cost = 0.0
        if is_rebalance_month(date, rebalance):
            cost = (target - w_drift).abs().sum() * cost_bps / 10_000
            w = target.copy()
        else:
            w = w_drift
        result.append((1 + r_p) * (1 - cost) - 1)
    return pd.Series(result, index=returns.index)


def metrics(r, rf):
    excess = r - rf
    growth = (1 + r).cumprod()
    growth = pd.concat([pd.Series([1.0]), growth.reset_index(drop=True)])
    return {
        "cagr": growth.iloc[-1] ** (12 / len(r)) - 1,
        "vol": r.std() * np.sqrt(12),
        "sharpe": excess.mean() * 12 / (excess.std() * np.sqrt(12)),
        "mdd": (growth / growth.cummax() - 1).min(),
    }


def pct(v):
    return f"{v:.1%}".replace("-", "−")


st.set_page_config(page_title=APP_NAME, layout="wide")

data = load_data()
start_txt, end_txt = f"{data.index[0]:%b %Y}", f"{data.index[-1]:%b %Y}"


ours = backtest(data, OUR_WEIGHTS, OUR_REBALANCE, OUR_COST_BPS)
ref = metrics(ours, data["RF"])
ref_bench = metrics(data["AOM"], data["RF"])
ref_value = 10_000 * (1 + ours).prod()

st.html("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');
html, body, .stApp { color-scheme: light; }
.stApp { background: radial-gradient(1200px 500px at 85% -10%, #e0e7ff 0%, transparent 60%),
                     radial-gradient(900px 500px at -10% 30%, #d1fae5 0%, transparent 55%), #f6f7fb; }
.stApp, .stApp p, .stApp div { font-family: 'Inter', sans-serif; color: #0f172a; }
header[data-testid="stHeader"] { background: transparent; }
.block-container { max-width: 1200px; padding-top: 1.2rem; padding-bottom: 3rem; }
.gt { font-family: 'Space Grotesk', 'Inter', sans-serif !important; font-weight: 700; letter-spacing: -0.02em; }
.hero-band { position: relative; overflow: hidden; border-radius: 28px; padding: 34px 38px 30px; color: #fff;
  background: linear-gradient(120deg, #1e1b4b 0%, #4338ca 48%, #0d9488 100%);
  box-shadow: 0 24px 50px -24px rgba(67,56,202,.6); }
.hero-band::before { content: ""; position: absolute; width: 360px; height: 360px; right: -90px; top: -160px; border-radius: 50%;
  background: radial-gradient(circle, rgba(255,255,255,.22), transparent 70%); }
.hero-band::after { content: ""; position: absolute; width: 260px; height: 260px; left: 40%; bottom: -170px; border-radius: 50%;
  background: radial-gradient(circle, rgba(52,211,153,.45), transparent 70%); }
.hero-band * { color: #fff !important; position: relative; }
.hero-band h1 { font-size: 44px; margin: 0; line-height: 1.05; }
.hero-band .tag { font-size: 16px; opacity: .9; margin-top: 10px; max-width: 680px; line-height: 1.5; }
.badges { display: flex; gap: 8px; flex-wrap: wrap; margin-top: 18px; }
.badges span { font-size: 12px; font-weight: 600; padding: 6px 12px; border-radius: 999px; background: rgba(255,255,255,.14);
  border: 1px solid rgba(255,255,255,.22); backdrop-filter: blur(4px); }
.sec { margin-top: 34px; }
.sec h2 { font-size: 30px; margin: 0; color: #0f172a; }
.sec .lead { font-size: 15px; color: #475569 !important; margin-top: 6px; max-width: 760px; line-height: 1.55; }
.steps { display: grid; grid-template-columns: repeat(4, 1fr); gap: 16px; margin-top: 20px; }
.step { background: #fff; border-radius: 22px; padding: 22px 22px 20px; position: relative;
  box-shadow: 0 1px 2px rgba(15,23,42,.04), 0 14px 30px -16px rgba(15,23,42,.18); border-top: 5px solid var(--c); }
.step .num { width: 40px; height: 40px; border-radius: 13px; display: flex; align-items: center; justify-content: center;
  font-family: 'Space Grotesk', sans-serif; font-weight: 700; font-size: 18px; color: #fff !important; background: var(--c);
  box-shadow: 0 10px 18px -8px var(--c); }
.step h3 { font-size: 19px; margin: 14px 0 6px; }
.step p { font-size: 14px; color: #475569 !important; line-height: 1.5; margin: 0; }
.step .tech { font-size: 12px; color: #64748b !important; background: #f6f7fb; border-radius: 10px; padding: 8px 10px; margin-top: 12px; line-height: 1.45; }
.gloss { display: grid; grid-template-columns: repeat(3, 1fr); gap: 16px; margin-top: 18px; }
.g { background: #fff; border-radius: 20px; padding: 20px 22px; box-shadow: 0 1px 2px rgba(15,23,42,.04), 0 12px 26px -18px rgba(15,23,42,.2); }
.g .top { display: flex; align-items: center; gap: 10px; }
.g .ic { width: 12px; height: 12px; border-radius: 4px; background: var(--c); box-shadow: 0 0 0 4px color-mix(in srgb, var(--c) 18%, transparent); }
.g h4 { font-size: 17px; margin: 0; }
.g .q { font-size: 14px; color: #334155 !important; margin-top: 8px; line-height: 1.5; }
.g .f { font-family: ui-monospace, SFMono-Regular, Menlo, monospace !important; font-size: 12px; color: #4338ca !important;
  background: #eef2ff; border-radius: 9px; padding: 7px 10px; margin-top: 10px; }
.check { margin-top: 20px; border-radius: 22px; padding: 22px 26px; background: linear-gradient(120deg, #ecfdf5, #eef2ff);
  display: flex; gap: 26px; align-items: center; flex-wrap: wrap; border: 1px solid #dbeafe; }
.check .t { flex: 1 1 260px; }
.check .t h3 { font-size: 19px; margin: 0; }
.check .t p { font-size: 13.5px; color: #475569 !important; margin: 6px 0 0; line-height: 1.5; }
.check .m { text-align: center; min-width: 110px; }
.check .m .v { font-family: 'Space Grotesk', sans-serif; font-size: 26px; font-weight: 700; color: #312e81 !important; }
.check .m .l { font-size: 12px; color: #64748b !important; }
.team { display: grid; grid-template-columns: repeat(5, 1fr); gap: 16px; margin-top: 18px; }
.member { background: #fff; border-radius: 22px; padding: 22px 16px; text-align: center;
  box-shadow: 0 1px 2px rgba(15,23,42,.04), 0 14px 30px -18px rgba(15,23,42,.22); transition: transform .2s; }
.member:hover { transform: translateY(-4px); }
.avatar { width: 64px; height: 64px; border-radius: 50%; margin: 0 auto; display: flex; align-items: center; justify-content: center;
  font-family: 'Space Grotesk', sans-serif; font-weight: 700; font-size: 22px; color: #fff !important; background: var(--c);
  box-shadow: inset 0 2px 0 rgba(255,255,255,.35), 0 12px 22px -10px var(--s); }
.member .n { font-weight: 600; font-size: 15px; margin-top: 12px; line-height: 1.3; }
.member .r { font-size: 12.5px; color: #64748b !important; margin-top: 3px; }
.disclaimer { margin-top: 30px; font-size: 12px; color: #64748b !important; text-align: center; line-height: 1.6; }
@media (max-width: 900px) { .steps, .gloss { grid-template-columns: 1fr 1fr; } .team { grid-template-columns: 1fr 1fr; } .hero-band h1 { font-size: 34px; } }
</style>
""")

st.html(f"""
<div class="hero-band">
  <h1 class="gt">{APP_NAME}</h1>
  <div class="tag">A calm, diversified portfolio for young professionals who want their savings to grow
  with fewer sharp drops. Explore 15 years of history, then build your own mix and see the difference instantly.</div>
  <div class="badges">
    <span>5 low-cost ETFs</span><span>Shares · Bonds · Gold</span><span>Rebalanced every quarter</span>
    <span>Monthly data · {start_txt} – {end_txt}</span><span>Hypothetical backtest</span>
  </div>
</div>
""")
st.write("")

period_start = {"Since 2011": 0}
for label in ["10 years", "5 years"]:
    cutoff = data.index[-1] - pd.DateOffset(years=PERIODS[label])
    period_start[label] = int((data.index <= cutoff).sum())

payload = {
    "dates": [f"{d:%Y-%m-%d}" for d in data.index],
    "date0": f"{data.index[0] - pd.offsets.MonthEnd(1):%Y-%m-%d}",
    "returns": {t: data[t].tolist() for t in TICKERS},
    "rf": data["RF"].tolist(),
    "periods": period_start,
    "ours": OUR_WEIGHTS,
    "ourRebalance": OUR_REBALANCE,
    "ourCost": OUR_COST_BPS,
    "holdings": HOLDINGS,
    "benchmarks": BENCHMARKS,
    "presets": PRESETS,
    "rebalance": [[v, k] for k, v in REBALANCE_OPTIONS.items()],
}
html = (Path(__file__).parent / "dashboard.html").read_text(encoding="utf-8")
components.html(html.replace("__PAYLOAD__", json.dumps(payload)), height=1560, scrolling=False)

STEPS = [
    ("#4f46e5", "The data", "Prices of the five funds and the benchmarks, with dividends and coupons reinvested, "
     "turned into monthly returns.", f"Yahoo Finance (yfinance) · adjusted closes · USD · {start_txt} – {end_txt} · {len(data)} months"),
    ("#0ea5e9", "The portfolio", "40% shares, 50% bonds and 10% gold, spread over five ETFs. Your mix keeps the same split "
     "inside each group.", "25% ACWI · 15% ACWV · 35% AGG · 15% SHY · 10% IAU"),
    ("#10b981", "Rebalancing and costs", "Every quarter we sell what has grown and buy what has fallen, back to the "
     "target weights. Each trade pays a small cost.", "Weights drift between rebalances · 10 bps on the amount traded"),
    ("#f59e0b", "The scorecard", "We measure growth, how much the value swings, the worst fall and the reward for each "
     "unit of risk, and compare with a benchmark fund.", "Risk-free rate: 13-week US T-bill (^IRX), lagged one month"),
]
GLOSSARY = [
    ("#4f46e5", "Average return", "What the portfolio earned in a typical year.", "mean monthly return × 12"),
    ("#6366f1", "Compound return (CAGR)", "The steady yearly growth rate that turns $10,000 into the final value.",
     "(final ÷ start)^(1 / years) − 1"),
    ("#0ea5e9", "Volatility", "How much the value swings around in a typical year. Lower means a smoother ride.",
     "std. dev. of monthly returns × √12"),
    ("#e11d48", "Maximum drawdown", "The worst fall from a previous high: the biggest loss you would have seen on your statement.",
     "min( value ÷ previous peak − 1 )"),
    ("#10b981", "Sharpe ratio", "Reward per unit of risk: the return above a savings account for each unit of volatility.",
     "mean(r − rf) × 12 ÷ (std(r − rf) × √12)"),
    ("#f59e0b", "Positive years", "In how many full calendar years the portfolio ended above where it started.",
     "count of years with return > 0"),
    ("#8b5cf6", "Beta", "How strongly the portfolio moves with the benchmark. 1 = moves one-for-one.",
     "slope of (r − rf) on (r_bench − rf)"),
    ("#14b8a6", "Alpha", "Return earned beyond what the benchmark exposure explains.",
     "intercept of the same regression × 12"),
    ("#64748b", "Tracking error and information ratio", "How far returns stray from the benchmark, and the extra "
     "return per unit of that difference.", "TE = std(r − r_bench) × √12 · IR = mean(r − r_bench) × 12 ÷ TE"),
]
steps_html = "".join(
    f"<div class='step' style='--c:{c}'><div class='num'>{i}</div><h3 class='gt'>{t}</h3><p>{p}</p>"
    f"<div class='tech'>{tech}</div></div>"
    for i, (c, t, p, tech) in enumerate(STEPS, 1))
gloss_html = "".join(
    f"<div class='g' style='--c:{c}'><div class='top'><span class='ic'></span><h4 class='gt'>{t}</h4></div>"
    f"<div class='q'>{q}</div><div class='f'>{f}</div></div>"
    for c, t, q, f in GLOSSARY)

st.html(f"""
<div class="sec">
  <h2 class="gt">How the numbers are calculated</h2>
  <div class="lead">Four steps from raw prices to the scorecard. The same steps and formulas are used in our
  prospectus, and the weights are fixed in advance, so no future information is used.</div>
  <div class="steps">{steps_html}</div>
</div>
<div class="sec">
  <h2 class="gt" style="font-size:24px">What each number means</h2>
  <div class="gloss">{gloss_html}</div>
  <div class="check">
    <div class="t"><h3 class="gt">Matches the prospectus</h3>
      <p>Our portfolio over the full period ({start_txt} – {end_txt}). The dashboard above uses the same formulas.</p></div>
    <div class="m"><div class="v">${ref_value:,.0f}</div><div class="l">$10,000 grew to</div></div>
    <div class="m"><div class="v">{pct(ref['cagr'])}</div><div class="l">CAGR · AOM {pct(ref_bench['cagr'])}</div></div>
    <div class="m"><div class="v">{pct(ref['vol'])}</div><div class="l">Volatility · AOM {pct(ref_bench['vol'])}</div></div>
    <div class="m"><div class="v">{pct(ref['mdd'])}</div><div class="l">Worst drop · AOM {pct(ref_bench['mdd'])}</div></div>
  </div>
</div>
""")

COLORS = [("linear-gradient(135deg,#6366f1,#4338ca)", "#4338ca"), ("linear-gradient(135deg,#38bdf8,#0284c7)", "#0284c7"),
          ("linear-gradient(135deg,#34d399,#047857)", "#047857"), ("linear-gradient(135deg,#fbbf24,#ea580c)", "#ea580c"),
          ("linear-gradient(135deg,#fb7185,#e11d48)", "#e11d48")]
team_html = "".join(
    f"<div class='member'><div class='avatar' style='--c:{c};--s:{s}'>{''.join(p[0] for p in (n.split()[0], n.split()[-1]))}</div>"
    f"<div class='n'>{n}</div><div class='r'>Portfolio advisor</div></div>"
    for n, (c, s) in zip(TEAM, COLORS))
st.html(f"""
<div class="sec">
  <h2 class="gt">The team behind the portfolio</h2>
  <div class="lead">Five Nova School of Business and Economics students who designed the strategy, tested it on
  15 years of data and built this app.</div>
  <div class="team">{team_html}</div>
  <div class="disclaimer">Hypothetical backtest based on monthly total returns in USD. Past performance does not
  guarantee future results. This app is for educational purposes and is not an offer or investment advice.</div>
</div>
""")
