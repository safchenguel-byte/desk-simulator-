"""Black-Scholes prices and Greeks (no dividends), vectorised with NumPy.

Conventions
-----------
S spot, K strike, T time to maturity in years, r continuously compounded rate,
sigma volatility. Theta is per year (dV/dt with t calendar time, i.e. -dV/dT);
vega is per 1.00 of volatility (multiply by 0.01 for one vol point).
"""

from __future__ import annotations

import numpy as np
from scipy.special import ndtr

SQRT_2PI = np.sqrt(2.0 * np.pi)


def _d1_d2(S, K, T, r, sigma):
    T = np.maximum(T, 1e-12)
    vol_sqrt_t = sigma * np.sqrt(T)
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / vol_sqrt_t
    return d1, d1 - vol_sqrt_t


def _pdf(x):
    return np.exp(-0.5 * x**2) / SQRT_2PI


def price(S, K, T, r, sigma, kind="call"):
    S, K, T = np.asarray(S, float), np.asarray(K, float), np.asarray(T, float)
    intrinsic = np.maximum(S - K, 0.0) if kind == "call" else np.maximum(K - S, 0.0)
    d1, d2 = _d1_d2(S, K, T, r, sigma)
    disc = np.exp(-r * T)
    if kind == "call":
        value = S * ndtr(d1) - K * disc * ndtr(d2)
    else:
        value = K * disc * ndtr(-d2) - S * ndtr(-d1)
    return np.where(T <= 0, intrinsic, value)


def greeks(S, K, T, r, sigma, kind="call"):
    """Return delta, gamma, theta (per year), vega (per 1.00 vol)."""
    S, K, T = np.asarray(S, float), np.asarray(K, float), np.asarray(T, float)
    d1, d2 = _d1_d2(S, K, T, r, sigma)
    sqrt_t = np.sqrt(np.maximum(T, 1e-12))
    disc = np.exp(-r * T)
    gamma = _pdf(d1) / (S * sigma * sqrt_t)
    vega = S * _pdf(d1) * sqrt_t
    common_theta = -S * _pdf(d1) * sigma / (2 * sqrt_t)
    if kind == "call":
        delta = ndtr(d1)
        theta = common_theta - r * K * disc * ndtr(d2)
    else:
        delta = ndtr(d1) - 1.0
        theta = common_theta + r * K * disc * ndtr(-d2)
    expired = T <= 0
    if np.any(expired):
        itm = (S > K) if kind == "call" else (S < K)
        exp_delta = np.where(itm, 1.0 if kind == "call" else -1.0, 0.0)
        delta = np.where(expired, exp_delta, delta)
        gamma = np.where(expired, 0.0, gamma)
        theta = np.where(expired, 0.0, theta)
        vega = np.where(expired, 0.0, vega)
    return delta, gamma, theta, vega
