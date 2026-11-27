# Conservative ETF Portfolio – Backtest App

2270 Financial Modeling, Nova SBE – Group L

Interactive companion to our investor prospectus. The portfolio holds five iShares ETFs
(25% ACWI, 15% ACWV, 35% AGG, 15% SHY, 10% IAU), rebalanced quarterly with 10 bps transaction costs,
and is compared with the iShares Core Moderate Allocation fund (AOM, 40/60).

**Live app:** <paste your Streamlit URL here>

## What you can change
- Target weights of the five ETFs
- Rebalancing frequency (monthly, quarterly, annually, never)
- Transaction cost (bps of the amount traded)
- Main benchmark (AOM, ACWI or AOK)
- Start year of the evaluation period

The app shows the growth of 1 invested and drawdowns for the portfolio and the benchmark, plus
annualized average return, CAGR, volatility, Sharpe ratio, maximum drawdown, beta, alpha,
tracking error and information ratio.

## Data and calculations
Daily adjusted closing prices from Yahoo Finance via `yfinance`, 1 Oct 2011 to 31 Oct 2026, converted
to monthly total returns. Risk-free rate: 13-week US T-bill (^IRX), lagged one month. All formulas are
copied from the group notebook, so with the default settings the app reproduces the prospectus numbers.

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Files
- `app.py` – the app
- `requirements.txt` – Python packages needed
