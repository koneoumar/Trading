"""Cinq stratégies systématiques.

Chaque fonction renvoie un DataFrame de POIDS CIBLES (index = dates, colonnes = actifs),
calculés avec l'information disponible à la clôture du jour t. Le moteur de backtest
applique ces poids au rendement du jour t+1 (aucun look-ahead). Un poids total < 1
signifie que le reste est en cash (rémunéré au taux sans risque).

  1. sma_trend        suivi de tendance, croisement de moyennes mobiles 50/200 sur SPY
  2. sector_momentum  momentum 12-1 mois, 3 meilleurs secteurs sur 9, rebalancement mensuel
  3. rsi2_reversion   retour à la moyenne RSI(2) sur SPY, filtré par la tendance 200 j
  4. vol_target       exposition SPY ajustée pour viser 10 % de volatilité
  5. low_vol_rotation 3 secteurs les moins volatils sur 6 mois, rebalancement mensuel
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .metrics import TRADING_DAYS


# --------------------------------------------------------------------------- #
# Outils
# --------------------------------------------------------------------------- #
def rebalance_dates(index: pd.DatetimeIndex, freq: str = "M") -> pd.DatetimeIndex:
    """Dernier jour de bourse de chaque mois ("M") ou de chaque semaine ("W")."""
    s = index.to_series()
    return pd.DatetimeIndex(s.groupby(s.index.to_period(freq)).last().to_numpy())


def hold_between_rebalances(raw: pd.DataFrame, freq: str = "M") -> pd.DataFrame:
    """Ne garde les poids qu'aux dates de rebalancement et les maintient entre deux."""
    raw = raw.fillna(0.0)
    mask = raw.index.isin(rebalance_dates(raw.index, freq))
    held = raw.where(pd.Series(mask, index=raw.index), np.nan)
    return held.ffill().fillna(0.0)


def rsi(close: pd.Series, n: int = 2) -> pd.Series:
    """RSI de Wilder (lissage exponentiel alpha = 1/n)."""
    d = close.diff()
    gain = d.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    loss = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    rs = gain / loss.replace(0, np.nan)
    out = 100 - 100 / (1 + rs)
    return out.where(loss != 0, 100.0).where(gain.notna())


# --------------------------------------------------------------------------- #
# 1. Tendance : croisement de moyennes mobiles
# --------------------------------------------------------------------------- #
def sma_trend(px: pd.Series, fast: int = 50, slow: int = 200, name: str = "SPY") -> pd.DataFrame:
    f = px.rolling(fast).mean()
    s = px.rolling(slow).mean()
    w = (f > s).astype(float).where(s.notna(), 0.0)
    return w.to_frame(name)


# --------------------------------------------------------------------------- #
# 2. Momentum sectoriel (12-1)
# --------------------------------------------------------------------------- #
def sector_momentum(
    px: pd.DataFrame, lookback: int = 252, skip: int = 21, top_n: int = 3, abs_filter: bool = False, freq: str = "M"
) -> pd.DataFrame:
    score = px.shift(skip) / px.shift(lookback) - 1.0
    rank = score.rank(axis=1, ascending=False, method="first")
    sel = (rank <= top_n).astype(float)
    if abs_filter:
        sel = sel * (score > 0)
    return hold_between_rebalances(sel / top_n, freq)


# --------------------------------------------------------------------------- #
# 3. Retour à la moyenne : RSI(2)
# --------------------------------------------------------------------------- #
def rsi2_reversion(
    px: pd.Series, rsi_len: int = 2, entry: float = 10.0, exit_: float = 60.0, trend: int = 200, name: str = "SPY"
) -> pd.DataFrame:
    r = rsi(px, rsi_len).to_numpy()
    tr = px.rolling(trend).mean().to_numpy()
    p = px.to_numpy()
    pos, out = 0.0, np.zeros(len(px))
    for i in range(len(px)):
        if pos == 0.0 and r[i] < entry and p[i] > tr[i]:  # comparaisons avec NaN -> False
            pos = 1.0
        elif pos == 1.0 and r[i] > exit_:
            pos = 0.0
        out[i] = pos
    return pd.Series(out, index=px.index).to_frame(name)


# --------------------------------------------------------------------------- #
# 4. Ciblage de volatilité
# --------------------------------------------------------------------------- #
def vol_target(
    px: pd.Series, target: float = 0.10, halflife: int = 20, max_leverage: float = 1.5, freq: str = "W", name: str = "SPY"
) -> pd.DataFrame:
    ret = px.pct_change()
    vol = ret.ewm(halflife=halflife, min_periods=2 * halflife).std() * np.sqrt(TRADING_DAYS)
    w = (target / vol).clip(upper=max_leverage)
    return hold_between_rebalances(w.to_frame(name), freq)


# --------------------------------------------------------------------------- #
# 5. Rotation faible volatilité
# --------------------------------------------------------------------------- #
def low_vol_rotation(px: pd.DataFrame, lookback: int = 126, top_n: int = 3, freq: str = "M") -> pd.DataFrame:
    vol = px.pct_change().rolling(lookback).std()
    rank = vol.rank(axis=1, ascending=True, method="first")
    sel = (rank <= top_n).astype(float)
    return hold_between_rebalances(sel / top_n, freq)


# --------------------------------------------------------------------------- #
# Ensemble
# --------------------------------------------------------------------------- #
DEFAULT_PARAMS = {
    "Tendance SMA 50/200": dict(fast=50, slow=200),
    "Momentum sectoriel 12-1": dict(lookback=252, skip=21, top_n=3),
    "Retour à la moyenne RSI(2)": dict(rsi_len=2, entry=10.0, exit_=60.0, trend=200),
    "Volatilité cible 10 %": dict(target=0.10, halflife=20, max_leverage=1.5),
    "Faible volatilité sectorielle": dict(lookback=126, top_n=3),
}


def all_strategies(spy: pd.Series, sectors: pd.DataFrame, params: dict | None = None) -> dict[str, pd.DataFrame]:
    p = {**DEFAULT_PARAMS, **(params or {})}
    return {
        "Tendance SMA 50/200": sma_trend(spy, **p["Tendance SMA 50/200"]),
        "Momentum sectoriel 12-1": sector_momentum(sectors, **p["Momentum sectoriel 12-1"]),
        "Retour à la moyenne RSI(2)": rsi2_reversion(spy, **p["Retour à la moyenne RSI(2)"]),
        "Volatilité cible 10 %": vol_target(spy, **p["Volatilité cible 10 %"]),
        "Faible volatilité sectorielle": low_vol_rotation(sectors, **p["Faible volatilité sectorielle"]),
    }
