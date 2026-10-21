"""Chargement des prix : Yahoo Finance (yfinance) avec cache disque,
et repli sur des données SYNTHÉTIQUES si le réseau est indisponible.

Les prix sont ajustés (dividendes et splits) : les rendements sont donc des
rendements totaux.

ATTENTION : les données synthétiques ne servent qu'à tester le code. Aucune
conclusion financière ne doit en être tirée. `get_prices` renvoie le DataFrame ;
l'attribut `df.attrs["source"]` vaut "yfinance" ou "synthetic" et
`describe_source(df)` produit un message lisible à afficher dans un notebook.
"""

from __future__ import annotations

import warnings
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
CACHE_DIR = DATA_DIR / "cache"

# Univers utilisés dans les notebooks.
BENCHMARK = "SPY"
SECTOR_ETFS = ["XLK", "XLF", "XLV", "XLY", "XLP", "XLE", "XLI", "XLU", "XLB"]

# (beta au marché, vol idiosyncratique annuelle, alpha annuel) pour le générateur synthétique.
_SPECIAL = {
    "SPY": (1.00, 0.002, 0.000),
    "^GSPC": (1.00, 0.002, 0.000),
    "GLD": (0.02, 0.15, 0.04),
    "TLT": (-0.20, 0.10, 0.02),
    "XLK": (1.15, 0.10, 0.01),
    "XLF": (1.10, 0.12, -0.01),
    "XLV": (0.75, 0.10, 0.01),
    "XLY": (1.10, 0.09, 0.00),
    "XLP": (0.60, 0.09, 0.01),
    "XLE": (1.00, 0.18, 0.00),
    "XLI": (1.00, 0.07, 0.00),
    "XLU": (0.55, 0.12, 0.00),
    "XLB": (1.00, 0.10, -0.01),
}


# --------------------------------------------------------------------------- #
# Données synthétiques
# --------------------------------------------------------------------------- #
def _market_factor(index: pd.DatetimeIndex, seed: int = 2024) -> np.ndarray:
    """Rendements journaliers d'un 'marché' à 2 régimes (calme / stress), lois de Student."""
    n = len(index)
    rng = np.random.default_rng(seed)
    u = rng.random(n)
    z = rng.standard_t(5, n) / np.sqrt(5 / 3)  # variance unitaire
    p_cs, p_sc = 0.0035, 0.025  # calme->stress, stress->calme (par jour)
    params = {0: (0.12, 0.12), 1: (-0.30, 0.35)}  # (rendement annuel, vol annuelle)
    state, out = 0, np.empty(n)
    for i in range(n):
        if state == 0 and u[i] < p_cs:
            state = 1
        elif state == 1 and u[i] < p_sc:
            state = 0
        mu, vol = params[state]
        out[i] = mu / 252 + vol / np.sqrt(252) * z[i]
    return out


# Niveaux de prix approximatifs au 03/01/2022 : les séries synthétiques sont recalées dessus
# (sans effet sur les rendements) pour que les quantités de l'exemple de portefeuille soient plausibles.
ANCHOR_DATE = "2022-01-03"
_ANCHOR = {
    "SPY": 450, "AAPL": 180, "MSFT": 330, "NVDA": 30, "JPM": 150, "JNJ": 170, "XOM": 60, "PG": 150, "GLD": 170,
    "XLK": 160, "XLF": 40, "XLV": 135, "XLY": 200, "XLP": 75, "XLE": 50, "XLI": 100, "XLU": 70, "XLB": 90,
}


def _asset_params(ticker: str) -> tuple[float, float, float]:
    if ticker in _SPECIAL:
        return _SPECIAL[ticker]
    rng = np.random.default_rng(zlib.crc32(ticker.encode()))
    return rng.uniform(0.7, 1.3), rng.uniform(0.12, 0.30), rng.normal(0.02, 0.03)


def synthetic_prices(tickers: list[str], start: str = "2000-01-01", end: str | None = None) -> pd.DataFrame:
    """Prix synthétiques déterministes (modèle à un facteur + bruit idiosyncratique).

    La série d'un ticker ne dépend pas des autres tickers demandés.
    """
    end = end or str(pd.Timestamp.today().normalize().date())
    index = pd.bdate_range(start, end)
    mkt = _market_factor(index)
    cols = {}
    for t in tickers:
        beta, ivol, alpha = _asset_params(t)
        rng = np.random.default_rng(zlib.crc32(("idio_" + t).encode()))
        eps = rng.standard_t(5, len(index)) / np.sqrt(5 / 3) * ivol / np.sqrt(252)
        ret = beta * mkt + alpha / 252 + eps
        path = 100.0 * np.cumprod(1.0 + np.clip(ret, -0.5, 0.5))
        if t in _ANCHOR:
            pos = min(index.searchsorted(pd.Timestamp(ANCHOR_DATE)), len(index) - 1)
            path = path * _ANCHOR[t] / path[pos]
        cols[t] = path
    df = pd.DataFrame(cols, index=index)
    df.attrs["source"] = "synthetic"
    return df


# --------------------------------------------------------------------------- #
# Yahoo Finance + cache
# --------------------------------------------------------------------------- #
def _cache_path(ticker: str) -> Path:
    safe = ticker.replace("^", "_idx_").replace("/", "_")
    return CACHE_DIR / f"yf_{safe}.csv"


def _download_yf(tickers: list[str], start: str, end: str | None) -> pd.DataFrame:
    import contextlib
    import io
    import logging

    import yfinance as yf

    logging.getLogger("yfinance").setLevel(logging.CRITICAL)  # messages d'erreur réseau très verbeux
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        raw = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False, threads=True)
    if raw is None or raw.empty:
        raise RuntimeError("Téléchargement Yahoo Finance vide (réseau indisponible ?)")
    px = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw[["Close"]]
    if isinstance(px, pd.Series):
        px = px.to_frame(tickers[0])
    if not isinstance(raw.columns, pd.MultiIndex):
        px.columns = tickers[:1]
    px.index = pd.to_datetime(px.index).tz_localize(None)
    return px.dropna(how="all")


def get_prices(
    tickers: list[str],
    start: str = "2000-01-01",
    end: str | None = None,
    source: str = "auto",
    refresh: bool = False,
) -> pd.DataFrame:
    """Prix de clôture ajustés (colonnes = tickers).

    source : "auto"      -> yfinance, repli synthétique (avec avertissement) si échec
             "yfinance"  -> yfinance uniquement (lève une erreur en cas d'échec)
             "synthetic" -> données synthétiques
    """
    tickers = list(dict.fromkeys(tickers))
    if source == "synthetic":
        return synthetic_prices(tickers, start, end).loc[start:end]

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    frames, missing = {}, []
    for t in tickers:
        p = _cache_path(t)
        if p.exists() and not refresh:
            frames[t] = pd.read_csv(p, index_col=0, parse_dates=True).iloc[:, 0]
        else:
            missing.append(t)

    if missing:
        try:
            new = _download_yf(missing, start="1990-01-01", end=None)
            for t in missing:
                if t in new.columns and new[t].notna().any():
                    new[t].dropna().rename(t).to_csv(_cache_path(t))
                    frames[t] = new[t].dropna()
        except Exception as exc:  # réseau, quota, etc.
            if source == "yfinance":
                raise
            warnings.warn(
                f"Yahoo Finance indisponible ({type(exc).__name__}) : repli sur des données "
                "SYNTHÉTIQUES. Les résultats n'ont aucune valeur financière.",
                stacklevel=2,
            )
            return synthetic_prices(tickers, start, end).loc[start:end]

    absent = [t for t in tickers if t not in frames]
    if absent:
        if source == "yfinance":
            raise RuntimeError(f"Tickers introuvables : {absent}")
        warnings.warn(f"Tickers introuvables ({absent}) : repli SYNTHÉTIQUE pour l'ensemble.", stacklevel=2)
        return synthetic_prices(tickers, start, end).loc[start:end]

    df = pd.concat([frames[t].rename(t) for t in tickers], axis=1).sort_index().loc[start:end]
    df = df.dropna(how="all")
    df.attrs["source"] = "yfinance"
    return df


def describe_source(df: pd.DataFrame) -> str:
    src = df.attrs.get("source", "inconnue")
    if src == "synthetic":
        return ("⚠️ DONNÉES SYNTHÉTIQUES (Yahoo Finance indisponible ou non demandé) — "
                "résultats purement illustratifs, aucune valeur financière.")
    return f"Données : Yahoo Finance (prix ajustés), {df.index[0].date()} → {df.index[-1].date()}."
