"""Métriques de performance et de risque (rendements journaliers simples)."""

from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def to_returns(prices: pd.DataFrame | pd.Series) -> pd.DataFrame | pd.Series:
    return prices.pct_change().iloc[1:]


def _clean(r: pd.Series) -> pd.Series:
    return r.dropna()


def _rf_daily(rf: float) -> float:
    return (1.0 + rf) ** (1.0 / TRADING_DAYS) - 1.0


# ------------------------------ rendement --------------------------------- #
def total_return(r: pd.Series) -> float:
    r = _clean(r)
    return float((1 + r).prod() - 1) if len(r) else np.nan


def cagr(r: pd.Series) -> float:
    r = _clean(r)
    if len(r) == 0:
        return np.nan
    return float((1 + r).prod() ** (TRADING_DAYS / len(r)) - 1)


def ann_vol(r: pd.Series) -> float:
    r = _clean(r)
    return float(r.std(ddof=1) * np.sqrt(TRADING_DAYS)) if len(r) > 1 else np.nan


# ------------------------------ ratios ------------------------------------ #
def sharpe(r: pd.Series, rf: float = 0.0) -> float:
    """Ratio de Sharpe annualisé sur les rendements excédentaires journaliers."""
    ex = _clean(r) - _rf_daily(rf)
    sd = ex.std(ddof=1)
    return float(ex.mean() / sd * np.sqrt(TRADING_DAYS)) if sd > 0 else np.nan


def sortino(r: pd.Series, rf: float = 0.0) -> float:
    ex = _clean(r) - _rf_daily(rf)
    downside = np.sqrt(np.mean(np.minimum(ex, 0.0) ** 2))
    return float(ex.mean() / downside * np.sqrt(TRADING_DAYS)) if downside > 0 else np.nan


# ------------------------------ drawdown ---------------------------------- #
def drawdown_series(r: pd.Series) -> pd.Series:
    wealth = (1 + _clean(r)).cumprod()
    peak = wealth.cummax().clip(lower=1.0)
    return wealth / peak - 1.0


def max_drawdown(r: pd.Series) -> float:
    dd = drawdown_series(r)
    return float(dd.min()) if len(dd) else np.nan


def drawdown_details(r: pd.Series) -> dict:
    """Date du pic, du creux, de la récupération et durées (en jours de bourse)."""
    r = _clean(r)
    wealth = (1 + r).cumprod()
    dd = drawdown_series(r)
    trough = dd.idxmin()
    peak_val = max(1.0, float(wealth.loc[:trough].max()))
    before = wealth.loc[:trough]
    peak = before.idxmax() if before.max() >= 1.0 else r.index[0]
    after = wealth.loc[trough:]
    rec = after[after >= peak_val]
    recovery = rec.index[0] if len(rec) else pd.NaT
    pos = {d: i for i, d in enumerate(r.index)}
    return {
        "max_drawdown": float(dd.min()),
        "pic": peak,
        "creux": trough,
        "recuperation": recovery,
        "duree_chute_j": pos[trough] - pos[peak],
        "duree_totale_j": (pos[recovery] - pos[peak]) if pd.notna(recovery) else np.nan,
    }


def calmar(r: pd.Series) -> float:
    mdd = max_drawdown(r)
    return float(cagr(r) / abs(mdd)) if mdd < 0 else np.nan


# ------------------------------ VaR / CVaR -------------------------------- #
def var_cvar(r: pd.Series, level: float = 0.95) -> tuple[float, float]:
    """VaR et CVaR historiques à 1 jour (valeurs positives = perte)."""
    r = _clean(r)
    q = np.quantile(r, 1 - level)
    tail = r[r <= q]
    return float(-q), float(-tail.mean())


# ------------------------------ vs benchmark ------------------------------ #
def alpha_beta(r: pd.Series, bench: pd.Series, rf: float = 0.0) -> dict:
    """Régression CAPM sur rendements excédentaires journaliers.

    alpha_ann = alpha_journalier * 252 (alpha de Jensen annualisé).
    """
    df = pd.concat([r, bench], axis=1, keys=["r", "b"]).dropna()
    rfd = _rf_daily(rf)
    y, x = df["r"].to_numpy() - rfd, df["b"].to_numpy() - rfd
    n = len(df)
    if n < 3:
        return {k: np.nan for k in ("alpha_ann", "beta", "alpha_tstat", "r2", "corr")}
    xbar = x.mean()
    sxx = ((x - xbar) ** 2).sum()
    beta = ((x - xbar) * (y - y.mean())).sum() / sxx
    alpha = y.mean() - beta * xbar
    resid = y - alpha - beta * x
    s2 = (resid**2).sum() / (n - 2)
    se_alpha = np.sqrt(s2 * (1 / n + xbar**2 / sxx))
    ss_tot = ((y - y.mean()) ** 2).sum()
    r2 = 1 - (resid**2).sum() / ss_tot if ss_tot > 0 else np.nan
    return {
        "alpha_ann": float(alpha * TRADING_DAYS),
        "beta": float(beta),
        "alpha_tstat": float(alpha / se_alpha) if se_alpha > 0 else np.nan,
        "r2": float(r2),
        "corr": float(np.corrcoef(x, y)[0, 1]),
    }


def tracking_error(r: pd.Series, bench: pd.Series) -> float:
    act = (r - bench).dropna()
    return float(act.std(ddof=1) * np.sqrt(TRADING_DAYS))


def information_ratio(r: pd.Series, bench: pd.Series) -> float:
    act = (r - bench).dropna()
    te = act.std(ddof=1) * np.sqrt(TRADING_DAYS)
    return float(act.mean() * TRADING_DAYS / te) if te > 0 else np.nan


def capture_ratios(r: pd.Series, bench: pd.Series) -> dict:
    df = pd.concat([r, bench], axis=1, keys=["r", "b"]).dropna()
    up, dn = df[df["b"] > 0], df[df["b"] < 0]
    return {
        "up_capture": float(up["r"].mean() / up["b"].mean()) if len(up) else np.nan,
        "down_capture": float(dn["r"].mean() / dn["b"].mean()) if len(dn) else np.nan,
    }


# ------------------------------ tableaux ---------------------------------- #
def summary(r: pd.Series, bench: pd.Series | None = None, rf: float = 0.0) -> pd.Series:
    r = _clean(r)
    var95, cvar95 = var_cvar(r, 0.95)
    out = {
        "Rendement total": total_return(r),
        "CAGR": cagr(r),
        "Volatilité": ann_vol(r),
        "Sharpe": sharpe(r, rf),
        "Sortino": sortino(r, rf),
        "Drawdown max": max_drawdown(r),
        "Calmar": calmar(r),
        "VaR 95% (1j)": var95,
        "CVaR 95% (1j)": cvar95,
    }
    if bench is not None:
        ab = alpha_beta(r, bench, rf)
        out.update(
            {
                "Alpha (ann.)": ab["alpha_ann"],
                "t-stat alpha": ab["alpha_tstat"],
                "Bêta": ab["beta"],
                "Tracking error": tracking_error(r, bench),
                "Info ratio": information_ratio(r, bench),
            }
        )
    return pd.Series(out)


def summary_table(returns: dict[str, pd.Series], bench: pd.Series | None = None, rf: float = 0.0) -> pd.DataFrame:
    return pd.DataFrame({k: summary(v, bench, rf) for k, v in returns.items()}).T


SUMMARY_FORMATS = {
    "Rendement total": "{:.1%}",
    "CAGR": "{:.2%}",
    "Volatilité": "{:.2%}",
    "Sharpe": "{:.2f}",
    "Sortino": "{:.2f}",
    "Drawdown max": "{:.1%}",
    "Calmar": "{:.2f}",
    "VaR 95% (1j)": "{:.2%}",
    "CVaR 95% (1j)": "{:.2%}",
    "Alpha (ann.)": "{:.2%}",
    "t-stat alpha": "{:.2f}",
    "Bêta": "{:.2f}",
    "Tracking error": "{:.2%}",
    "Info ratio": "{:.2f}",
}


def format_table(df: pd.DataFrame, formats: dict[str, str]) -> pd.DataFrame:
    """Formate les colonnes de `df` selon `formats` (colonne -> format str), renvoie des chaînes."""
    out = df.copy().astype(object)
    for col, f in formats.items():
        if col in out.columns:
            out[col] = out[col].map(lambda v, f=f: f.format(v) if pd.notna(v) else "")
    return out


# ------------------------------ glissants --------------------------------- #
def rolling_sharpe(r: pd.Series, window: int = TRADING_DAYS, rf: float = 0.0) -> pd.Series:
    ex = r - _rf_daily(rf)
    return ex.rolling(window).mean() / ex.rolling(window).std(ddof=1) * np.sqrt(TRADING_DAYS)


def rolling_vol(r: pd.Series, window: int = 63) -> pd.Series:
    return r.rolling(window).std(ddof=1) * np.sqrt(TRADING_DAYS)


def rolling_beta(r: pd.Series, bench: pd.Series, window: int = TRADING_DAYS) -> pd.Series:
    df = pd.concat([r, bench], axis=1, keys=["r", "b"]).dropna()
    return df["r"].rolling(window).cov(df["b"]) / df["b"].rolling(window).var()


def monthly_returns_table(r: pd.Series) -> pd.DataFrame:
    """Tableau année x mois des rendements mensuels composés (+ colonne annuelle)."""
    r = _clean(r)
    m = (1 + r).groupby([r.index.year, r.index.month]).prod() - 1
    tbl = m.unstack(1)
    names = ["Jan", "Fév", "Mar", "Avr", "Mai", "Juin", "Juil", "Août", "Sep", "Oct", "Nov", "Déc"]
    tbl.columns = [names[m - 1] for m in tbl.columns]
    tbl["Année"] = (1 + r).groupby(r.index.year).prod() - 1
    tbl.index.name = "Année"
    return tbl
