"""Arbre binomial Cox-Ross-Rubinstein (options européennes et américaines)."""
import numpy as np


def _payoff(S, K, option_type):
    if option_type == "call":
        return np.maximum(S - K, 0.0)
    if option_type == "put":
        return np.maximum(K - S, 0.0)
    raise ValueError("option_type doit être 'call' ou 'put'")


def _tree(S, K, T, r, sigma, option_type, q, steps, american):
    """Induction arrière vectorisée. Retourne (V0, V1, V2, u, d, dt) :
    valeurs de l'option aux niveaux 0, 1 et 2 de l'arbre (utile pour les grecques)."""
    dt = T / steps
    u = np.exp(sigma * np.sqrt(dt))
    d = 1.0 / u
    p = (np.exp((r - q) * dt) - d) / (u - d)
    if not 0.0 < p < 1.0:
        raise ValueError("Probabilité risque-neutre hors de (0,1) : augmenter 'steps'.")
    disc = np.exp(-r * dt)

    j = np.arange(steps + 1)                    # j = nombre de baisses
    V = _payoff(S * u ** (steps - j) * d**j, K, option_type)
    levels = {}
    for i in range(steps - 1, -1, -1):
        V = disc * (p * V[: i + 1] + (1 - p) * V[1 : i + 2])
        if american:
            jj = j[: i + 1]
            V = np.maximum(V, _payoff(S * u ** (i - jj) * d**jj, K, option_type))
        if i <= 2:
            levels[i] = V.copy()
    return levels[0][0], levels.get(1), levels.get(2), u, d, dt


def binomial_price(S, K, T, r, sigma, option_type="call", q=0.0, steps=500, american=False):
    """Prix par arbre CRR. american=True : exercice anticipé testé à chaque nœud."""
    return float(_tree(S, K, T, r, sigma, option_type, q, steps, american)[0])


def binomial_greeks(S, K, T, r, sigma, option_type="call", q=0.0, steps=500, american=False):
    """Grecques sur l'arbre (mêmes conventions que bs_greeks : vega/rho pour +1 %, theta par jour).

    Delta, gamma, theta : lus sur les niveaux 1 et 2 de l'arbre (méthode de Hull).
    Vega, rho : différences finies centrées.
    """
    if steps < 3:
        raise ValueError("steps >= 3 requis pour les grecques")
    v0, v1, v2, u, d, dt = _tree(S, K, T, r, sigma, option_type, q, steps, american)

    delta = (v1[0] - v1[1]) / (S * u - S * d)
    s_uu, s_dd = S * u * u, S * d * d
    d_up = (v2[0] - v2[1]) / (s_uu - S)
    d_dn = (v2[1] - v2[2]) / (S - s_dd)
    gamma = (d_up - d_dn) / (0.5 * (s_uu - s_dd))
    theta = (v2[1] - v0) / (2 * dt) / 365          # S revient à S au niveau 2

    def f(**kw):
        a = dict(r=r, sigma=sigma)
        a.update(kw)
        return binomial_price(S, K, T, a["r"], a["sigma"], option_type, q, steps, american)

    return {
        "delta": float(delta), "gamma": float(gamma), "theta": float(theta),
        "vega": (f(sigma=sigma + 0.01) - f(sigma=sigma - 0.01)) / 2,
        "rho": (f(r=r + 1e-4) - f(r=r - 1e-4)) / (2e-4) / 100,
    }
