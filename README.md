# 📈 Option Desk Simulator: delta-hedging & P&L explain

An interactive tool that puts you in a derivatives trader's seat: **sell or buy an option, delta-hedge it
day after day, and see exactly where the P&L comes from** (gamma, theta, vega, carry, costs).

Built with **Python (NumPy, SciPy, pandas), Plotly and Streamlit**.

**▶ Live demo: [LIEN_STREAMLIT](LIEN_STREAMLIT)**

![One scenario](docs/scenario.png)

## The question it answers

A delta-hedged option book has no exposure to the direction of the market, yet it still makes or loses
money. Why? Because the option was priced at an **implied** volatility and the market moves with a
**realised** volatility. A short option hedged continuously earns approximately

$$\sum \tfrac12\,\Gamma S^2\,(\sigma_{implied}^2-\sigma_{realised}^2)\,dt$$

so it wins when the market moves less than the price assumed and loses when it moves more.
The simulator makes this visible, path by path and on average.

## Features

| Tab | What you see |
|---|---|
| **One scenario, day by day** | Underlying path, cumulative P&L explain by Greeks, waterfall of any single day, downloadable daily book |
| **Monte Carlo** | Distribution of final P&L over many simulated markets, VaR 95%, P&L vs realised vol of each path, average explain |
| **Hedging frequency** | Risk left and transaction costs when rebalancing every 1, 2, 5, 10 or 21 days |
| **How it works** | Formulas and assumptions |

Inputs: long/short, call/put, strike, maturity, implied vs realised vol, rate, vol of vol (to create
vega P&L), hedging frequency and transaction costs.

## Daily P&L explain

With $q$ the number of options (negative when short) and $h$ the hedge in units of the underlying:

- **Delta** $= (q\Delta + h)\,dS$, zero on rebalancing days
- **Gamma** $= q\cdot\tfrac12\Gamma\,dS^2$
- **Theta** $= q\,\Theta\,dt$
- **Vega** $= q\,\nu\,d\sigma_{implied}$
- **Carry**: interest on the cash account (premium, hedge financing)
- **Costs**: transaction costs on hedge trades
- **Residual**: higher-order terms; the explain adds up exactly to the book P&L

![Monte Carlo](docs/monte_carlo.png)

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py
python -m pytest -q   # tests: Black-Scholes reference values, put-call parity,
                      # Greeks vs finite differences, exact explain, sign of the vol edge
```

## Limits

Black-Scholes world: geometric Brownian motion, no dividends, no volatility smile, constant rate, hedging at
daily closes. A learning tool, not a pricing model.

## Author

Safa Chenguel, MSc student, SKEMA Business School (Finance & Quants track).
