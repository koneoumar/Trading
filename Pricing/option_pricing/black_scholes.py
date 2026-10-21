"""Modèle de Black-Scholes-Merton (options européennes, dividende continu q)."""
import numpy as np
from scipy.stats import norm


def _check(option_type):
    if option_type not in ("call", "put"):
        raise ValueError("option_type doit être 'call' ou 'put'")


def _d1_d2(S, K, T, r, sigma, q=0.0):
    sqrtT = np.sqrt(T)
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * sqrtT)
    return d1, d1 - sigma * sqrtT


def bs_price(S, K, T, r, sigma, option_type="call", q=0.0):
    """Prix Black-Scholes d'une option européenne (accepte des tableaux numpy)."""
    _check(option_type)
    d1, d2 = _d1_d2(S, K, T, r, sigma, q)
    if option_type == "call":
        return S * np.exp(-q * T) * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    return K * np.exp(-r * T) * norm.cdf(-d2) - S * np.exp(-q * T) * norm.cdf(-d1)


def bs_greeks(S, K, T, r, sigma, option_type="call", q=0.0):
    """Grecques analytiques.

    Conventions : vega et rho pour +1 point (1 %) de vol / de taux ;
    theta par jour calendaire.
    """
    _check(option_type)
    d1, d2 = _d1_d2(S, K, T, r, sigma, q)
    sqrtT = np.sqrt(T)
    pdf = norm.pdf(d1)
    dq, dr = np.exp(-q * T), np.exp(-r * T)

    gamma = dq * pdf / (S * sigma * sqrtT)
    vega = S * dq * pdf * sqrtT / 100
    common = -S * dq * pdf * sigma / (2 * sqrtT)
    if option_type == "call":
        delta = dq * norm.cdf(d1)
        theta = (common - r * K * dr * norm.cdf(d2) + q * S * dq * norm.cdf(d1)) / 365
        rho = K * T * dr * norm.cdf(d2) / 100
    else:
        delta = dq * (norm.cdf(d1) - 1)
        theta = (common + r * K * dr * norm.cdf(-d2) - q * S * dq * norm.cdf(-d1)) / 365
        rho = -K * T * dr * norm.cdf(-d2) / 100
    return {"delta": delta, "gamma": gamma, "theta": theta, "vega": vega, "rho": rho}
