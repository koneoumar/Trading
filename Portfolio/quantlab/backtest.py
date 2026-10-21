"""Moteur de backtest vectorisé (poids cibles -> rendements nets).

Hypothèses :
  * signal calculé à la clôture de t, appliqué au rendement de t+lag (lag >= 1, pas de look-ahead) ;
  * coûts = cost_bps x turnover (turnover mesuré après dérive des poids), imputés le jour
    où la nouvelle position prend effet ;
  * le cash est rémunéré au taux sans risque `rf` ; l'effet de levier (poids total > 1) est
    financé à rf + borrow_spread.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import metrics as m


@dataclass
class BacktestResult:
    name: str
    returns: pd.Series          # rendements nets
    gross_returns: pd.Series
    weights: pd.DataFrame       # poids effectifs (après décalage)
    turnover: pd.Series
    costs: pd.Series

    @property
    def equity(self) -> pd.Series:
        return (1 + self.returns).cumprod()

    @property
    def exposure(self) -> pd.Series:
        return self.weights.sum(axis=1)

    def annual_turnover(self) -> float:
        return float(self.turnover.mean() * m.TRADING_DAYS)


def run_backtest(
    weights: pd.DataFrame,
    returns: pd.DataFrame,
    cost_bps: float = 5.0,
    rf: float = 0.02,
    borrow_spread: float = 0.005,
    lag: int = 1,
    name: str = "",
) -> BacktestResult:
    if lag < 1:
        raise ValueError("lag >= 1 requis pour éviter le look-ahead")
    returns = returns.dropna(how="all").fillna(0.0)
    cols = list(weights.columns)
    r = returns[cols]
    w = weights.reindex(r.index).fillna(0.0)
    w_eff = w.shift(lag).fillna(0.0)

    rf_d = (1 + rf) ** (1 / m.TRADING_DAYS) - 1
    borrow_d = (1 + rf + borrow_spread) ** (1 / m.TRADING_DAYS) - 1
    risky = (w_eff * r).sum(axis=1)
    cash_w = 1.0 - w_eff.sum(axis=1)
    cash_ret = np.where(cash_w >= 0, cash_w * rf_d, cash_w * borrow_d)
    gross = risky + cash_ret

    drift = (w_eff.shift(1) * (1 + r.shift(1))).div(1 + gross.shift(1), axis=0).fillna(0.0)
    turnover = (w_eff - drift).abs().sum(axis=1)
    costs = turnover * cost_bps / 1e4
    net = gross - costs
    return BacktestResult(name, net, gross, w_eff, turnover, costs)


def buy_and_hold(returns: pd.Series) -> pd.Series:
    return returns.dropna()


def compare(results: dict[str, BacktestResult], bench: pd.Series, start: str | None = None, rf: float = 0.02) -> pd.DataFrame:
    """Tableau comparatif sur une fenêtre commune (+ turnover et exposition moyenne)."""
    rets = {k: v.returns.loc[start:] for k, v in results.items()}
    b = bench.loc[start:]
    rets_all = {"Buy & hold SPY": b, **rets}
    tbl = m.summary_table(rets_all, bench=b, rf=rf)
    tbl["Turnover annuel"] = [np.nan] + [results[k].turnover.loc[start:].mean() * m.TRADING_DAYS for k in results]
    tbl["Exposition moy."] = [1.0] + [results[k].exposure.loc[start:].mean() for k in results]
    return tbl


def subperiod_table(returns: dict[str, pd.Series], periods: dict[str, tuple[str, str]], metric: str = "CAGR", rf: float = 0.02) -> pd.DataFrame:
    """Métrique par sous-période (ex. décennies ou régimes de marché)."""
    out = {}
    for pname, (s, e) in periods.items():
        out[pname] = {k: m.summary(v.loc[s:e], rf=rf)[metric] for k, v in returns.items() if len(v.loc[s:e]) > 20}
    return pd.DataFrame(out)


def sweep(strategy_fn, grid: dict[str, list], returns: pd.DataFrame, bench_cols=None, start: str | None = None, **bt_kwargs) -> pd.DataFrame:
    """Balayage de paramètres : renvoie une ligne par combinaison avec Sharpe, CAGR, drawdown max.

    `strategy_fn(**params)` doit renvoyer des poids cibles.
    """
    rows = []
    keys = list(grid)
    for combo in itertools.product(*(grid[k] for k in keys)):
        params = dict(zip(keys, combo))
        try:
            w = strategy_fn(**params)
        except Exception:
            continue
        res = run_backtest(w, returns, **bt_kwargs)
        rr = res.returns.loc[start:]
        rows.append({**params, "Sharpe": m.sharpe(rr, bt_kwargs.get("rf", 0.02)), "CAGR": m.cagr(rr), "Drawdown max": m.max_drawdown(rr)})
    return pd.DataFrame(rows)
