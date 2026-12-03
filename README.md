# SteadyStart Portfolio – Backtest App

Interactive companion to our investor prospectus. The portfolio holds five iShares ETFs
(25% ACWI, 15% ACWV, 35% AGG, 15% SHY, 10% IAU), rebalanced quarterly with 10 bps transaction costs,
and is compared with the iShares Core Moderate Allocation fund (AOM, 40/60).

**Live app:** https://financialmodellinggroupl-qu6ixuxmusuwxqz3cndmmw.streamlit.app/](https://fm-group-l-portfolio-app-pavreoredz2phoattxhwce.streamlit.app/

## What you can change
- "Your mix": the split between shares, bonds and gold (presets Safer / Ours / Growth, or sliders).
  Within each group the money is split like our strategy (shares ACWI:ACWV 25:15, bonds AGG:SHY 35:15).
- Rebalancing frequency (monthly, quarterly, annually, never)
- Trading cost (bps of the amount traded) and benchmark (AOM, AOK or ACWI)
- Period: since 2011, last 10 years or last 5 years

The app compares "Your mix" with our strategy (fixed, as in the prospectus) and the benchmark: growth of
$1 and of $10,000, annualized average return, CAGR, volatility, Sharpe ratio, maximum drawdown,
positive calendar years, beta (not annualized), alpha, tracking error and information ratio.

## Data and calculations
Daily adjusted closing prices from Yahoo Finance via `yfinance`, 1 Oct 2011 to 31 Oct 2026, converted
to monthly total returns. Risk-free rate: 13-week US T-bill (^IRX), lagged one month. All formulas are
copied from the group notebook (in `app.py`), so the app reproduces the prospectus numbers.

`dashboard.html` repeats the same formulas in JavaScript so that the charts and numbers update in real
time while the sliders move. Both versions were tested against each other and give identical results.

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Files
- `app.py` – the app: data download, calculations, page layout
- `dashboard.html` – the interactive dashboard (must be in the same folder as `app.py`)
- `requirements.txt` – Python packages needed
- `.streamlit/config.toml` – colour theme

## Team
Rimi Masai · Lotta Carola Orban · Kristof Johannes Weiblen · Joris Adema · Beatrice Vinaccia
