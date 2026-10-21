"""Stress tests : scénarios historiques, chocs de marché (via bêtas), chocs sur mesure."""

from __future__ import annotations

import numpy as np
import pandas as pd

# Dates approximatives pic -> creux du S&P 500 (modifiables).
HISTORICAL_SCENARIOS = {
    "Éclatement bulle internet (03/2000 → 10/2002)": ("2000-03-24", "2002-10-09"),
    "Crise financière (10/2007 → 03/2009)": ("2007-10-09", "2009-03-09"),
    "Été 2011 (dette zone euro / dégradation US)": ("2011-07-22", "2011-10-03"),
    "Quatrième trimestre 2018": ("2018-09-20", "2018-12-24"),
    "Krach COVID (02/2020 → 03/2020)": ("2020-02-19", "2020-03-23"),
    "Bear market 2022 (01/2022 → 10/2022)": ("2022-01-03", "2022-10-12"),
    "Choc tarifaire 2025 (02/2025 → 04/2025)": ("2025-02-19", "2025-04-08"),
}


STRESS_FORMATS = {
    "Rendement portefeuille": "{:+.1%}", "P&L": "{:+,.0f}", "Rendement SPY": "{:+.1%}",
    "Couverture": "{:.0%}", "Poids": "{:.1%}", "Choc": "{:+.1%}",
}


def historical_stress(
    weights: pd.Series,
    prices: pd.DataFrame,
    portfolio_value: float,
    scenarios: dict | None = None,
    benchmark: str = "SPY",
) -> pd.DataFrame:
    """Rejoue les POIDS ACTUELS sur chaque épisode historique (buy & hold sur la fenêtre).

    `weights` : poids des titres en % de la valeur totale (le cash a un rendement nul).
    Les titres non cotés sur la fenêtre sont ignorés : la colonne 'Couverture'
    indique la part des poids effectivement rejouée.
    """
    scenarios = scenarios or HISTORICAL_SCENARIOS
    w = weights.dropna()
    w = w[w != 0]
    rows = []
    for name, (s, e) in scenarios.items():
        s, e = pd.Timestamp(s), pd.Timestamp(e)
        win = prices.loc[s:e]
        if win.empty:
            rows.append({"Scénario": name, "Rendement portefeuille": np.nan, "P&L": np.nan, "Rendement " + benchmark: np.nan, "Couverture": 0.0})
            continue
        r_asset = {}
        for t in w.index:
            if t not in win.columns:
                continue
            col = win[t].dropna()
            if len(col) < 2 or (col.index[0] - s).days > 7:
                continue  # titre non coté au début de la fenêtre
            r_asset[t] = col.iloc[-1] / col.iloc[0] - 1
        r_asset = pd.Series(r_asset, dtype=float)
        covered = float(w.reindex(r_asset.index).sum() / w.sum()) if w.sum() else 0.0
        impact = float((w.reindex(r_asset.index) * r_asset).sum())
        bench = np.nan
        if benchmark in win.columns and win[benchmark].notna().sum() > 1:
            b = win[benchmark].dropna()
            bench = float(b.iloc[-1] / b.iloc[0] - 1)
        rows.append(
            {"Scénario": name, "Rendement portefeuille": impact, "P&L": impact * portfolio_value,
             "Rendement " + benchmark: bench, "Couverture": covered}
        )
    return pd.DataFrame(rows).set_index("Scénario")


def estimate_betas(returns: pd.DataFrame, bench: pd.Series, lookback: int = 756) -> pd.Series:
    """Bêtas = cov(titre, marché) / var(marché) sur les `lookback` derniers jours."""
    df = returns.join(bench.rename("__b__"), how="inner").dropna().iloc[-lookback:]
    b = df.pop("__b__")
    return df.apply(lambda c: c.cov(b) / b.var())


def market_shock(
    weights: pd.Series, betas: pd.Series, shocks=(-0.05, -0.10, -0.20, -0.30, -0.40), portfolio_value: float = 1.0
) -> pd.DataFrame:
    """Impact d'un choc de marché uniforme : perte_i = bêta_i x choc (approximation linéaire)."""
    w = weights.dropna()
    beta_p = float((w * betas.reindex(w.index).fillna(1.0)).sum())
    rows = [{"Choc marché": s, "Rendement portefeuille": beta_p * s, "P&L": beta_p * s * portfolio_value} for s in shocks]
    out = pd.DataFrame(rows).set_index("Choc marché")
    out.attrs["beta_portefeuille"] = beta_p
    return out


def custom_scenario(
    weights: pd.Series,
    betas: pd.Series,
    market_move: float,
    overrides: dict[str, float] | None = None,
    portfolio_value: float = 1.0,
) -> pd.DataFrame:
    """Scénario sur mesure : titres de `overrides` choqués directement, les autres via bêta x choc marché."""
    overrides = overrides or {}
    w = weights.dropna()
    shock = pd.Series({t: overrides.get(t, betas.get(t, 1.0) * market_move) for t in w.index})
    pnl = w * shock * portfolio_value
    out = pd.DataFrame({"Poids": w, "Choc": shock, "P&L": pnl}).sort_values("P&L")
    out.loc["TOTAL"] = [w.sum(), float((w * shock).sum() / w.sum()) if w.sum() else np.nan, pnl.sum()]
    return out


def correlation_breakdown(weights: pd.Series, returns: pd.DataFrame) -> dict:
    """Volatilité actuelle vs volatilité si toutes les corrélations passaient à 1."""
    w = weights.dropna()
    w = w[w.index.isin(returns.columns)]
    cov = returns[w.index].dropna().cov() * 252
    vol = float(np.sqrt(w.to_numpy() @ cov.to_numpy() @ w.to_numpy()))
    vol_rho1 = float((w * np.sqrt(np.diag(cov))).sum())
    return {"vol_actuelle": vol, "vol_correlations_a_1": vol_rho1, "perte_diversification": vol_rho1 - vol}


def worst_days(returns: pd.Series, n: int = 10) -> pd.Series:
    return returns.dropna().nsmallest(n)
