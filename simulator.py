"""Delta-hedged option book: simulation and daily P&L explain by Greeks.

The trader holds `quantity` options (negative = short) priced and hedged at the
*implied* volatility, while the underlying moves with a different *realised*
volatility. Each hedge date the trader buys or sells the underlying to be
delta-neutral; cash earns the risk-free rate.

Daily P&L of the book = option P&L + hedge P&L + cash carry - transaction costs.
It is explained with a second-order Taylor expansion of the option value:

    dV ~ delta*dS + 1/2*gamma*dS^2 + theta*dt + vega*d(sigma_implied)

    delta P&L   = (q*delta + hedge) * dS        zero on days the book is rebalanced
    gamma P&L   = q * 1/2 * gamma * dS^2
    theta P&L   = q * theta * dt
    vega P&L    = q * vega * d(sigma_implied)
    carry       = interest on the cash account
    costs       = transaction costs on hedge trades
    residual    = what the expansion does not capture (higher-order terms)

A short option hedged continuously earns roughly
    sum of 1/2 * gamma * S^2 * (sigma_implied^2 - sigma_realised^2) * dt
so it makes money when realised volatility is below implied, and loses
when the market moves more than the option price assumed.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from desk.pricing import greeks, price

DAYS_PER_YEAR = 252


@dataclass(frozen=True)
class BookSetup:
    spot: float = 100.0
    strike_pct: float = 100.0         # strike as % of spot
    maturity_days: int = 63           # trading days (63 ~ 3 months)
    kind: str = "call"
    quantity: float = -10_000.0       # negative = short options
    implied_vol: float = 0.20
    realised_vol: float = 0.20
    rate: float = 0.025
    drift: float = 0.0                # annual drift of the underlying
    vol_of_vol: float = 0.0           # randomness of the implied vol path
    hedge_every: int = 1              # rebalance every n trading days
    cost_bps: float = 0.0             # cost per hedge trade, in bp of notional traded

    @property
    def strike(self) -> float:
        return self.spot * self.strike_pct / 100.0


def simulate(setup: BookSetup, n_paths: int = 1, seed: int = 7) -> dict:
    """Simulate n_paths and return arrays of shape (n_paths, n_steps) or (n_paths, n_steps+1)."""
    rng = np.random.default_rng(seed)
    n = int(setup.maturity_days)
    dt = 1.0 / DAYS_PER_YEAR
    q = float(setup.quantity)
    K, r = setup.strike, setup.rate

    # Underlying: geometric Brownian motion with the realised volatility.
    z = rng.standard_normal((n_paths, n))
    log_ret = (setup.drift - 0.5 * setup.realised_vol**2) * dt + setup.realised_vol * np.sqrt(dt) * z
    S = setup.spot * np.exp(np.concatenate([np.zeros((n_paths, 1)), np.cumsum(log_ret, axis=1)], axis=1))

    # Implied volatility: constant, or a driftless lognormal walk if vol_of_vol > 0.
    if setup.vol_of_vol > 0:
        w = rng.standard_normal((n_paths, n))
        lv = -0.5 * setup.vol_of_vol**2 * dt + setup.vol_of_vol * np.sqrt(dt) * w
        iv = setup.implied_vol * np.exp(np.concatenate([np.zeros((n_paths, 1)), np.cumsum(lv, axis=1)], axis=1))
        iv = np.clip(iv, 0.02, 2.0)
    else:
        iv = np.full((n_paths, n + 1), setup.implied_vol)

    T = (n - np.arange(n + 1)) * dt                       # time to maturity at each date
    V = price(S, K, T, r, iv, setup.kind)
    delta, gamma, theta, vega = greeks(S, K, T, r, iv, setup.kind)

    # Hedge: rebalance to -q*delta on hedge dates, hold in between.
    hedge = np.zeros((n_paths, n + 1))
    trades = np.zeros((n_paths, n + 1))
    cash = np.zeros((n_paths, n + 1))
    costs = np.zeros((n_paths, n + 1))
    hedge_now = np.zeros(n_paths)
    for t in range(n + 1):
        rebalance = (t % setup.hedge_every == 0) and t < n
        target = -q * delta[:, t] if rebalance else hedge_now
        if t == n:
            target = np.zeros(n_paths)                    # unwind at expiry
        trades[:, t] = target - hedge_now
        costs[:, t] = np.abs(trades[:, t]) * S[:, t] * setup.cost_bps / 1e4
        hedge_now = target
        hedge[:, t] = hedge_now

    # Cash account: premium received/paid at t=0, hedge trades, costs, interest.
    growth = np.exp(r * dt)
    cash[:, 0] = -q * V[:, 0] - trades[:, 0] * S[:, 0] - costs[:, 0]
    carry = np.zeros((n_paths, n))
    for t in range(1, n + 1):
        carry[:, t - 1] = cash[:, t - 1] * (growth - 1.0)
        cash[:, t] = cash[:, t - 1] * growth - trades[:, t] * S[:, t] - costs[:, t]

    dS = np.diff(S, axis=1)
    dIV = np.diff(iv, axis=1)
    held = hedge[:, :-1]
    option_pnl = q * np.diff(V, axis=1)
    hedge_pnl = held * dS
    cost_pnl = -costs[:, 1:]
    total = option_pnl + hedge_pnl + carry + cost_pnl
    # Costs of the very first hedge trade are paid on day 0: book them on day 1.
    total[:, 0] -= costs[:, 0]
    cost_pnl[:, 0] -= costs[:, 0]

    explain = {
        "delta": (q * delta[:, :-1] + held) * dS,
        "gamma": q * 0.5 * gamma[:, :-1] * dS**2,
        "theta": q * theta[:, :-1] * dt,
        "vega": q * vega[:, :-1] * dIV,
        "carry": carry,
        "costs": cost_pnl,
    }
    explain["residual"] = total - sum(explain.values())

    return {"S": S, "iv": iv, "V": V, "delta": delta, "gamma": gamma, "hedge": hedge,
            "total": total, "explain": explain, "premium": -q * V[:, 0], "T": T}


def path_table(sim: dict, path: int = 0) -> pd.DataFrame:
    """Daily book for one path, as a DataFrame."""
    n = sim["total"].shape[1]
    df = pd.DataFrame({
        "day": np.arange(1, n + 1),
        "spot": sim["S"][path, 1:],
        "implied_vol": sim["iv"][path, 1:],
        "option_delta": sim["delta"][path, 1:],
        "hedge_units": sim["hedge"][path, :-1],
        "pnl": sim["total"][path],
    })
    for k, v in sim["explain"].items():
        df[f"{k}_pnl"] = v[path]
    df["cumulative_pnl"] = df["pnl"].cumsum()
    return df.set_index("day")


def realised_vol(S: np.ndarray) -> np.ndarray:
    """Annualised realised volatility of each path (close-to-close)."""
    r = np.diff(np.log(S), axis=1)
    return r.std(axis=1, ddof=1) * np.sqrt(DAYS_PER_YEAR)


def summary(sim: dict) -> pd.DataFrame:
    """One row per path: final P&L, its explain, and the realised vol of the path."""
    out = pd.DataFrame({k: v.sum(axis=1) for k, v in sim["explain"].items()})
    out.insert(0, "total_pnl", sim["total"].sum(axis=1))
    out["realised_vol"] = realised_vol(sim["S"])
    return out
