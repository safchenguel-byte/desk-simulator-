import numpy as np
import pytest

from desk.pricing import greeks, price
from desk.simulator import BookSetup, simulate, summary


def test_black_scholes_reference_values():
    # Hull, classic example: S=100, K=100, T=1, r=5%, vol=20%
    assert price(100, 100, 1, 0.05, 0.2, "call") == pytest.approx(10.4506, abs=1e-4)
    assert price(100, 100, 1, 0.05, 0.2, "put") == pytest.approx(5.5735, abs=1e-4)


def test_put_call_parity():
    c = price(95, 100, 0.5, 0.03, 0.25, "call")
    p = price(95, 100, 0.5, 0.03, 0.25, "put")
    assert c - p == pytest.approx(95 - 100 * np.exp(-0.03 * 0.5), abs=1e-10)


def test_greeks_match_finite_differences():
    S, K, T, r, v = 100.0, 105.0, 0.4, 0.02, 0.3
    d, g, th, ve = greeks(S, K, T, r, v, "call")
    h = 1e-3
    assert d == pytest.approx((price(S + h, K, T, r, v) - price(S - h, K, T, r, v)) / (2 * h), rel=1e-5)
    assert g == pytest.approx((price(S + h, K, T, r, v) - 2 * price(S, K, T, r, v) + price(S - h, K, T, r, v)) / h**2, rel=1e-3)
    assert ve == pytest.approx((price(S, K, T, r, v + h) - price(S, K, T, r, v - h)) / (2 * h), rel=1e-5)
    assert th == pytest.approx(-(price(S, K, T + h, r, v) - price(S, K, T - h, r, v)) / (2 * h), rel=1e-4)


def test_explain_adds_up_exactly():
    sim = simulate(BookSetup(vol_of_vol=0.5, cost_bps=2, hedge_every=2), n_paths=50, seed=3)
    total = sum(sim["explain"].values())
    assert np.allclose(total, sim["total"])


def test_short_vol_edge_has_the_right_sign():
    cheap = summary(simulate(BookSetup(implied_vol=0.25, realised_vol=0.15), n_paths=1500, seed=1))
    dear = summary(simulate(BookSetup(implied_vol=0.15, realised_vol=0.25), n_paths=1500, seed=1))
    assert cheap["total_pnl"].mean() > 0 > dear["total_pnl"].mean()


def test_fair_vol_breaks_even_and_residual_is_small():
    m = summary(simulate(BookSetup(implied_vol=0.2, realised_vol=0.2, rate=0.0), n_paths=3000, seed=2))
    premium = 10_000 * price(100, 100, 63 / 252, 0.0, 0.2)
    assert abs(m["total_pnl"].mean()) < 0.05 * premium
    assert m["residual"].abs().mean() < 0.1 * m["gamma"].abs().mean()


def test_more_frequent_hedging_reduces_risk():
    daily = summary(simulate(BookSetup(hedge_every=1), n_paths=1500, seed=4))
    weekly = summary(simulate(BookSetup(hedge_every=5), n_paths=1500, seed=4))
    assert daily["total_pnl"].std() < weekly["total_pnl"].std()
