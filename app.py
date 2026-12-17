"""Option Desk Simulator: delta-hedging and daily P&L explain by Greeks.

Run locally:  streamlit run app.py
"""

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from desk.pricing import greeks, price
from desk.simulator import BookSetup, path_table, simulate, summary

st.set_page_config(page_title="Option Desk Simulator", page_icon="📈", layout="wide")

EXPLAIN_COLS = ["delta", "gamma", "theta", "vega", "carry", "costs", "residual"]
COLOURS = {"delta": "#7f7f7f", "gamma": "#d62728", "theta": "#2ca02c", "vega": "#9467bd",
           "carry": "#8c564b", "costs": "#e377c2", "residual": "#bcbd22"}


@st.cache_data(show_spinner="Simulating markets...")
def run(setup_kwargs: dict, n_paths: int, seed: int):
    setup = BookSetup(**setup_kwargs)
    one = simulate(setup, n_paths=1, seed=seed)
    return one, path_table(one), summary(simulate(setup, n_paths=n_paths, seed=seed + 1))


@st.cache_data(show_spinner="Comparing hedging frequencies...")
def run_frequencies(setup_kwargs: dict, n_paths: int, seed: int) -> pd.DataFrame:
    rows = []
    for every in [1, 2, 5, 10, 21]:
        if every > setup_kwargs["maturity_days"]:
            continue
        m = summary(simulate(BookSetup(**{**setup_kwargs, "hedge_every": every}), n_paths=n_paths, seed=seed + 1))
        rows.append({"rebalance every (days)": every, "average P&L": m["total_pnl"].mean(),
                     "std deviation": m["total_pnl"].std(), "average costs": m["costs"].mean()})
    return pd.DataFrame(rows)


def eur(x: float) -> str:
    x = round(float(x))
    return f"-€{abs(x):,.0f}" if x < 0 else f"€{x:,.0f}"


# ---------------------------------------------------------------- sidebar
st.sidebar.header("Trade")
side = st.sidebar.radio("Position", ["Short (sell options)", "Long (buy options)"])
kind = st.sidebar.radio("Option", ["call", "put"], horizontal=True)
n_options = st.sidebar.number_input("Number of options", 100, 1_000_000, 10_000, step=1_000)
spot = st.sidebar.number_input("Spot", 1.0, 100_000.0, 100.0, step=1.0)
strike_pct = st.sidebar.slider("Strike (% of spot)", 70, 130, 100, 5)
maturity = st.sidebar.slider("Maturity (trading days)", 5, 252, 63, 1, help="21 ≈ 1 month, 63 ≈ 3 months")

st.sidebar.header("Market")
implied = st.sidebar.slider("Implied vol (price and hedge at)", 0.05, 0.80, 0.20, 0.01)
realised = st.sidebar.slider("Realised vol (what the market does)", 0.05, 0.80, 0.25, 0.01)
rate = st.sidebar.slider("Interest rate", 0.0, 0.08, 0.025, 0.0025, format="%.4f")
vol_of_vol = st.sidebar.slider("Vol of vol (implied vol moves)", 0.0, 2.0, 0.0, 0.1,
                               help="0 keeps implied vol flat. Above 0, implied vol moves and vega P&L appears.")

st.sidebar.header("Hedging")
hedge_every = st.sidebar.select_slider("Rebalance every", options=[1, 2, 5, 10, 21], value=1,
                                       format_func=lambda d: f"{d} day" + ("s" if d > 1 else ""))
cost_bps = st.sidebar.slider("Transaction cost (bp of notional traded)", 0.0, 10.0, 1.0, 0.5)
seed = st.sidebar.number_input("Random seed (scenario)", 0, 10_000, 7)
n_paths = st.sidebar.select_slider("Monte Carlo paths", options=[200, 500, 1000, 2000], value=500)

q = -float(n_options) if side.startswith("Short") else float(n_options)
setup = BookSetup(spot=spot, strike_pct=strike_pct, maturity_days=maturity, kind=kind, quantity=q,
                  implied_vol=implied, realised_vol=realised, rate=rate, vol_of_vol=vol_of_vol,
                  hedge_every=hedge_every, cost_bps=cost_bps)
setup_kwargs = dict(setup.__dict__)

one, book, mc = run(setup_kwargs, int(n_paths), int(seed))

T0 = maturity / 252
p0 = float(price(spot, setup.strike, T0, rate, implied, kind))
d0, g0, th0, v0 = (float(x) for x in greeks(spot, setup.strike, T0, rate, implied, kind))

# ---------------------------------------------------------------- header
st.title("📈 Option Desk Simulator")
st.caption("Sell or buy an option, delta-hedge it like a trader, and see where the P&L comes from: "
           "gamma, theta, vega, carry and costs. Simulated markets (geometric Brownian motion), "
           "Black-Scholes pricing.")

c = st.columns(6)
c[0].metric("Option price", f"{p0:.2f}")
c[1].metric("Premium " + ("received" if q < 0 else "paid"), eur(abs(q) * p0))
c[2].metric("Delta", f"{d0:.2f}")
c[3].metric("Gamma", f"{g0:.4f}")
c[4].metric("Theta / day", f"{th0 / 252:.3f}")
c[5].metric("Vega / vol pt", f"{v0 / 100:.3f}")

spread = implied - realised
if q < 0:
    msg = ("Implied vol is **above** realised: the short option should earn money on average (you sold "
           "volatility expensive)." if spread > 0 else
           "Realised vol is **above** implied: the market moves more than the price assumed, so the short "
           "option should **lose** money on average, even though it is delta-hedged." if spread < 0 else
           "Implied = realised: the hedged book should break even on average, apart from costs and carry.")
else:
    msg = ("Realised vol is **above** implied: the long option should earn money on average (gamma pays "
           "more than theta costs)." if spread < 0 else
           "Implied vol is **above** realised: the long option should lose money on average (theta costs "
           "more than gamma pays)." if spread > 0 else
           "Implied = realised: the hedged book should break even on average, apart from costs and carry.")
st.info(msg)

tab_path, tab_mc, tab_hedge, tab_how = st.tabs(
    ["One scenario, day by day", "Monte Carlo", "Hedging frequency", "How it works"])

# ---------------------------------------------------------------- one path
with tab_path:
    final = book["pnl"].sum()
    a, b, c2, d = st.columns(4)
    a.metric("Final P&L of the hedged book", eur(final))
    b.metric("Gamma P&L", eur(book["gamma_pnl"].sum()))
    c2.metric("Theta P&L", eur(book["theta_pnl"].sum()))
    d.metric("Realised vol on this path", f"{np.diff(np.log(one['S'][0])).std(ddof=1) * np.sqrt(252):.1%}")

    left, right = st.columns(2)
    fig = go.Figure()
    fig.add_scatter(x=np.arange(maturity + 1), y=one["S"][0], name="Spot")
    fig.add_hline(y=setup.strike, line_dash="dash", annotation_text="Strike")
    fig.update_layout(title="Underlying path", height=360, xaxis_title="Trading day")
    left.plotly_chart(fig, width="stretch")

    cum = book[[f"{k}_pnl" for k in EXPLAIN_COLS]].cumsum()
    fig = go.Figure()
    for k in EXPLAIN_COLS:
        fig.add_scatter(x=cum.index, y=cum[f"{k}_pnl"], name=k.capitalize(), line=dict(color=COLOURS[k]))
    fig.add_scatter(x=book.index, y=book["cumulative_pnl"], name="Total", line=dict(color="black", width=3))
    fig.update_layout(title="Cumulative P&L explain (€)", height=360, xaxis_title="Trading day")
    right.plotly_chart(fig, width="stretch")

    day = st.slider("Explain one day", 1, int(maturity), int(book["pnl"].abs().idxmax()))
    row = book.loc[day]
    labels = ["Delta", "Gamma", "Theta", "Vega", "Carry", "Costs", "Residual", "Day P&L"]
    values = [row[f"{k}_pnl"] for k in EXPLAIN_COLS]
    fig = go.Figure(go.Waterfall(measure=["relative"] * 7 + ["total"], x=labels, y=values + [row["pnl"]],
                                 text=[eur(v) for v in values + [row["pnl"]]], textposition="outside"))
    fig.update_layout(title=f"Day {day}: spot {row['spot']:.2f}, P&L {eur(row['pnl'])}", height=380, showlegend=False)
    st.plotly_chart(fig, width="stretch")

    with st.expander("Daily book (table)"):
        st.dataframe(book.style.format("{:,.2f}"), width="stretch", height=360)
        st.download_button("Download CSV", book.to_csv(), "daily_book.csv", "text/csv")

# ---------------------------------------------------------------- Monte Carlo
with tab_mc:
    st.markdown("The same trade on many simulated markets. The **average** tells you whether the trade "
                "has an edge; the **spread** tells you how much risk is left after delta-hedging.")
    a, b, c2, d = st.columns(4)
    a.metric("Average P&L", eur(mc["total_pnl"].mean()))
    b.metric("Std deviation", eur(mc["total_pnl"].std()))
    c2.metric("5% worst case (VaR 95%)", eur(mc["total_pnl"].quantile(0.05)))
    d.metric("Share of winning paths", f"{(mc['total_pnl'] > 0).mean():.0%}")

    left, right = st.columns(2)
    fig = px.histogram(mc, x="total_pnl", nbins=60, title="Distribution of final P&L (€)")
    fig.add_vline(x=0, line_dash="dash")
    fig.update_layout(height=380, xaxis_title=None, yaxis_title="Paths")
    left.plotly_chart(fig, width="stretch")

    fig = px.scatter(mc, x="realised_vol", y="total_pnl", opacity=0.45,
                     title="Final P&L vs realised volatility of each path")
    fig.add_vline(x=implied, line_dash="dash", annotation_text="Implied vol")
    fig.update_layout(height=380, xaxis_tickformat=".0%", xaxis_title="Realised vol", yaxis_title="P&L (€)")
    right.plotly_chart(fig, width="stretch")

    avg = mc[EXPLAIN_COLS].mean()
    fig = px.bar(x=[k.capitalize() for k in EXPLAIN_COLS], y=avg.values, title="Average P&L explain (€)",
                 color=EXPLAIN_COLS, color_discrete_map=COLOURS)
    fig.update_layout(height=360, showlegend=False, xaxis_title=None, yaxis_title=None)
    st.plotly_chart(fig, width="stretch")

# ---------------------------------------------------------------- hedge frequency
with tab_hedge:
    st.markdown("Hedging more often removes more risk but costs more. This compares rebalancing "
                "frequencies on the same simulated markets.")
    if st.toggle("Run the comparison", value=False):
        freq = run_frequencies(setup_kwargs, int(n_paths), int(seed))
        left, right = st.columns(2)
        fig = px.bar(freq, x="rebalance every (days)", y="std deviation", title="Risk left after hedging (std, €)")
        fig.update_layout(height=360, xaxis_type="category")
        left.plotly_chart(fig, width="stretch")
        fig = px.bar(freq, x="rebalance every (days)", y="average costs", title="Average transaction costs (€)")
        fig.update_layout(height=360, xaxis_type="category")
        right.plotly_chart(fig, width="stretch")
        st.dataframe(freq.style.format({"average P&L": "{:,.0f}", "std deviation": "{:,.0f}",
                                        "average costs": "{:,.0f}"}), width="stretch", hide_index=True)

# ---------------------------------------------------------------- method
with tab_how:
    st.markdown(r"""
**The trade.** The trader sells (or buys) options, priced with Black-Scholes at the **implied** volatility,
and hedges the delta by trading the underlying on each rebalancing date. The underlying actually moves with
the **realised** volatility (geometric Brownian motion). Cash earns the interest rate.

**Daily P&L explain.** With $q$ the number of options (negative when short) and a second-order expansion
of the option value:

- **Delta P&L** $= (q\,\Delta + h)\,dS$, where $h$ is the hedge: zero on days the book is rebalanced
- **Gamma P&L** $= q\cdot\tfrac12\,\Gamma\,dS^2$: always negative for a short option, it is the cost of big moves
- **Theta P&L** $= q\,\Theta\,dt$: what the short option earns from the passage of time
- **Vega P&L** $= q\,\nu\,d\sigma_{impl}$: appears when implied vol moves (vol of vol > 0)
- **Carry**: interest on the cash account (premium and hedge financing)
- **Costs**: transaction costs of the hedge trades
- **Residual**: higher-order terms not captured by the expansion

**The key result.** For a short option hedged continuously, gamma and theta offset each other on average
when realised vol equals implied vol. The book earns approximately
$\sum \tfrac12\,\Gamma S^2\,(\sigma_{impl}^2-\sigma_{real}^2)\,dt$:
it wins when the market moves less than the option price assumed, and loses when it moves more,
even though it is delta-hedged.

**Limits.** No dividends, no volatility smile, constant interest rate, hedging at close prices.
This is a learning tool, not a pricing model.
""")
