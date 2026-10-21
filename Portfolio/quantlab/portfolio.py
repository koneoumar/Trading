"""Suivi de portefeuille : transactions -> positions, valorisation, P&L, risque.

Format des transactions (CSV ou DataFrame) :
    date      date de l'opération (si non cotée, décalée au jour de bourse suivant)
    ticker    symbole ; "CASH" pour un dépôt (+) ou un retrait (-)
    quantity  >0 achat, <0 vente (pour CASH : montant du dépôt/retrait)
    price     prix d'exécution ; vide -> cours de clôture du jour
    fees      frais (>=0), optionnel

Conventions : exécution en fin de journée, flux externes en fin de journée,
rendement = TWR (time-weighted), coût de revient moyen pondéré (frais inclus),
pas de vente à découvert.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

CASH = "CASH"

POSITION_FORMATS = {
    "Quantité": "{:,.0f}", "PRU": "{:,.2f}", "Dernier cours": "{:,.2f}", "Valeur": "{:,.0f}",
    "Poids": "{:.1%}", "P&L latent": "{:+,.0f}", "P&L latent %": "{:+.1%}", "P&L réalisé": "{:+,.0f}",
    "P&L total": "{:+,.0f}", "Frais cumulés": "{:,.2f}",
}
RISK_FORMATS = {"Poids": "{:.1%}", "Vol. propre": "{:.1%}", "Contribution vol.": "{:.2%}", "% du risque": "{:.1%}"}


# --------------------------------------------------------------------------- #
# Transactions
# --------------------------------------------------------------------------- #
def load_transactions(path_or_df) -> pd.DataFrame:
    tx = pd.read_csv(path_or_df) if not isinstance(path_or_df, pd.DataFrame) else path_or_df.copy()
    tx.columns = [c.strip().lower() for c in tx.columns]
    for col in ("date", "ticker", "quantity"):
        if col not in tx.columns:
            raise ValueError(f"Colonne manquante dans les transactions : {col}")
    if "price" not in tx.columns:
        tx["price"] = np.nan
    if "fees" not in tx.columns:
        tx["fees"] = 0.0
    tx["date"] = pd.to_datetime(tx["date"])
    tx["ticker"] = tx["ticker"].astype(str).str.strip().str.upper()
    tx["fees"] = tx["fees"].fillna(0.0).astype(float)
    return tx.sort_values("date", kind="stable").reset_index(drop=True)[["date", "ticker", "quantity", "price", "fees"]]


def prepare_transactions(tx: pd.DataFrame, prices: pd.DataFrame) -> pd.DataFrame:
    """Aligne les dates sur les jours de bourse, complète les prix manquants, vérifie les ventes."""
    tx = tx.copy()
    idx = prices.index
    pos = idx.searchsorted(tx["date"].to_numpy())
    if (pos >= len(idx)).any():
        raise ValueError("Des transactions sont postérieures à la dernière date de prix.")
    tx["date"] = idx[pos]
    is_cash = tx["ticker"] == CASH
    tx.loc[is_cash, "price"] = 1.0
    for i in tx.index[~is_cash & tx["price"].isna()]:
        t, d = tx.at[i, "ticker"], tx.at[i, "date"]
        if t not in prices.columns:
            raise ValueError(f"Pas de prix pour {t}")
        p = prices[t].loc[:d].dropna()
        if p.empty:
            raise ValueError(f"{t} n'est pas encore coté au {d.date()}")
        tx.at[i, "price"] = float(p.iloc[-1])
    held: dict[str, float] = {}
    for _, row in tx[~is_cash].iterrows():
        held[row["ticker"]] = held.get(row["ticker"], 0.0) + row["quantity"]
        if held[row["ticker"]] < -1e-9:
            raise ValueError(f"Vente à découvert interdite : {row['ticker']} au {row['date'].date()}")
    return tx


# --------------------------------------------------------------------------- #
# Positions, coût de revient, P&L réalisé / latent
# --------------------------------------------------------------------------- #
def positions_table(tx: pd.DataFrame, last_prices: pd.Series, cash_value: float | None = None) -> pd.DataFrame:
    """Une ligne par titre : quantité, PRU, valeur, P&L latent, P&L réalisé, poids."""
    rows = {}
    for _, r in tx[tx["ticker"] != CASH].iterrows():
        s = rows.setdefault(r["ticker"], {"qty": 0.0, "avg": 0.0, "realized": 0.0, "fees": 0.0})
        q, p, f = r["quantity"], r["price"], r["fees"]
        s["fees"] += f
        if q > 0:
            s["avg"] = (s["avg"] * s["qty"] + q * p + f) / (s["qty"] + q)
            s["qty"] += q
        else:
            s["realized"] += (p - s["avg"]) * (-q) - f
            s["qty"] += q
            if abs(s["qty"]) < 1e-9:
                s["qty"], s["avg"] = 0.0, 0.0
    out = pd.DataFrame(rows).T.rename(
        columns={"qty": "Quantité", "avg": "PRU", "realized": "P&L réalisé", "fees": "Frais cumulés"}
    )
    out["Dernier cours"] = last_prices.reindex(out.index)
    out["Valeur"] = out["Quantité"] * out["Dernier cours"]
    out["P&L latent"] = out["Quantité"] * (out["Dernier cours"] - out["PRU"])
    cost = out["Quantité"] * out["PRU"]
    out["P&L latent %"] = np.where(cost > 0, out["P&L latent"] / cost.replace(0, np.nan), np.nan)
    out["P&L total"] = out["P&L réalisé"] + out["P&L latent"]
    total = out["Valeur"].sum() + (cash_value or 0.0)
    out["Poids"] = out["Valeur"] / total if total else np.nan
    cols = ["Quantité", "PRU", "Dernier cours", "Valeur", "Poids", "P&L latent", "P&L latent %", "P&L réalisé", "P&L total", "Frais cumulés"]
    return out[cols].astype(float).sort_values("Valeur", ascending=False)


# --------------------------------------------------------------------------- #
# Valorisation quotidienne
# --------------------------------------------------------------------------- #
@dataclass
class PortfolioResult:
    value: pd.Series            # valeur totale (titres + cash)
    cash: pd.Series
    quantities: pd.DataFrame
    market_values: pd.DataFrame  # par titre
    flows: pd.Series             # flux externes (dépôts/retraits)
    pnl: pd.Series               # P&L journalier (hors flux externes)
    cum_pnl: pd.Series
    returns: pd.Series           # rendement TWR journalier
    pnl_by_position: pd.DataFrame  # qty(t-1) * variation de cours
    transactions: pd.DataFrame

    @property
    def weights(self) -> pd.DataFrame:
        return self.market_values.div(self.value, axis=0)

    @property
    def total_invested(self) -> float:
        return float(self.flows.sum())


def build_portfolio(tx: pd.DataFrame, prices: pd.DataFrame) -> PortfolioResult:
    tx = prepare_transactions(tx, prices)
    tickers = sorted(set(tx["ticker"]) - {CASH})
    dates = prices.index[prices.index >= tx["date"].min()]
    px = prices[tickers].reindex(dates).ffill()

    trades = tx[tx["ticker"] != CASH]
    qty = (
        trades.pivot_table(index="date", columns="ticker", values="quantity", aggfunc="sum")
        .reindex(columns=tickers)
        .reindex(dates)
        .fillna(0.0)
        .cumsum()
    )
    cash_trade = -(trades["quantity"] * trades["price"] + trades["fees"])
    deposits = tx.loc[tx["ticker"] == CASH]
    flows = deposits.groupby("date")["quantity"].sum().reindex(dates).fillna(0.0)
    cash_delta = cash_trade.groupby(trades["date"]).sum().reindex(dates).fillna(0.0) + flows
    cash = cash_delta.cumsum()
    if (cash < -1e-6).any():
        d = cash[cash < -1e-6].index[0].date()
        raise ValueError(f"Cash négatif au {d} : ajoutez un dépôt (ticker CASH) avant l'achat.")

    mv = qty * px
    value = cash + mv.sum(axis=1)
    pnl = value.diff() - flows
    pnl.iloc[0] = value.iloc[0] - flows.iloc[0]
    ret = pnl / value.shift(1)
    ret = ret.iloc[1:]
    pnl_pos = qty.shift(1) * px.diff()
    return PortfolioResult(
        value=value, cash=cash, quantities=qty, market_values=mv, flows=flows, pnl=pnl,
        cum_pnl=pnl.cumsum(), returns=ret, pnl_by_position=pnl_pos.iloc[1:], transactions=tx,
    )


def pnl_periods(res: PortfolioResult) -> pd.DataFrame:
    """P&L agrégé par mois et par année."""
    m = res.pnl.groupby([res.pnl.index.year, res.pnl.index.month]).sum().unstack(1)
    names = ["Jan", "Fév", "Mar", "Avr", "Mai", "Juin", "Juil", "Août", "Sep", "Oct", "Nov", "Déc"]
    m.columns = [names[c - 1] for c in m.columns]
    m["Année"] = res.pnl.groupby(res.pnl.index.year).sum()
    m.index.name = "Année"
    return m


# --------------------------------------------------------------------------- #
# Risque
# --------------------------------------------------------------------------- #
def risk_contributions(weights: pd.Series, returns: pd.DataFrame) -> pd.DataFrame:
    """Contribution de chaque titre à la volatilité du portefeuille (cash = 0 risque)."""
    w = weights.dropna()
    w = w[w.index.isin(returns.columns)]
    cov = returns[w.index].dropna().cov() * 252
    vol = float(np.sqrt(w.to_numpy() @ cov.to_numpy() @ w.to_numpy()))
    mcr = cov.to_numpy() @ w.to_numpy() / vol
    contrib = w.to_numpy() * mcr
    return pd.DataFrame(
        {
            "Poids": w,
            "Vol. propre": np.sqrt(np.diag(cov)),
            "Contribution vol.": contrib,
            "% du risque": contrib / vol,
        },
        index=w.index,
    ).sort_values("% du risque", ascending=False)
