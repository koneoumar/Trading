"""Surfaces de sensibilité 3D interactives (Plotly)."""
import numpy as np
import plotly.graph_objects as go

from .black_scholes import bs_price, bs_greeks
from .binomial import binomial_price, binomial_greeks

METRICS = ("price", "delta", "gamma", "theta", "vega", "rho")
AXES = {"spot": "Sous-jacent S", "vol": "Volatilité σ", "maturity": "Maturité T (années)"}


def _value(metric, model, S, K, T, r, sigma, option_type, q, steps, american):
    if model == "bs":
        if american:
            raise ValueError("Black-Scholes ne price pas les options américaines : utiliser model='binomial'.")
        return bs_price(S, K, T, r, sigma, option_type, q) if metric == "price" \
            else bs_greeks(S, K, T, r, sigma, option_type, q)[metric]
    if metric == "price":
        return binomial_price(S, K, T, r, sigma, option_type, q, steps, american)
    return binomial_greeks(S, K, T, r, sigma, option_type, q, steps, american)[metric]


def sensitivity_surface(metric="price", model="bs", x="spot", y="vol", K=100.0, S=100.0,
                        T=1.0, r=0.03, sigma=0.2, option_type="call", q=0.0,
                        american=False, steps=200, n=25, ranges=None):
    """Retourne une figure Plotly de `metric` en fonction de deux paramètres (x, y).

    Les paramètres non tracés restent aux valeurs passées en argument.
    """
    if metric not in METRICS:
        raise ValueError(f"metric doit être dans {METRICS}")
    if x == y or x not in AXES or y not in AXES:
        raise ValueError(f"x et y doivent être deux éléments distincts de {tuple(AXES)}")
    defaults = {"spot": (0.5 * K, 1.5 * K), "vol": (0.05, 0.6), "maturity": (0.05, 2.0)}
    rg = {**defaults, **(ranges or {})}
    xs, ys = np.linspace(*rg[x], n), np.linspace(*rg[y], n)
    base = {"spot": S, "vol": sigma, "maturity": T}

    Z = np.empty((n, n))
    for i, yv in enumerate(ys):
        for k, xv in enumerate(xs):
            p = {**base, x: xv, y: yv}
            Z[i, k] = _value(metric, model, p["spot"], K, p["maturity"], r, p["vol"],
                             option_type, q, steps, american)
    label = f"{'Américain' if american else 'Européen'} {option_type} — {metric} ({'Black-Scholes' if model == 'bs' else 'binomial'})"
    fig = go.Figure(go.Surface(x=xs, y=ys, z=Z, colorscale="Viridis"))
    fig.update_layout(title=label, scene=dict(xaxis_title=AXES[x], yaxis_title=AXES[y], zaxis_title=metric),
                      margin=dict(l=0, r=0, t=40, b=0))
    return fig
