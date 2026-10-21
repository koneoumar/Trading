import numpy as np
import pandas as pd
import pytest

from quantlab import portfolio as pf
from quantlab.data import synthetic_prices


@pytest.fixture(scope="module")
def prices():
    return synthetic_prices(["AAA", "BBB", "SPY"], start="2021-01-01", end="2023-12-29")


def _tx():
    return pf.load_transactions(
        pd.DataFrame(
            {
                "date": ["2021-02-01", "2021-02-01", "2021-03-01", "2021-09-15", "2022-01-10"],
                "ticker": ["CASH", "AAA", "BBB", "AAA", "CASH"],
                "quantity": [100_000, 100, 200, -40, 5_000],
                "price": [np.nan, np.nan, np.nan, np.nan, np.nan],
                "fees": [0, 1.0, 1.0, 1.0, 0],
            }
        )
    )


def test_pnl_consistency(prices):
    """Somme des P&L quotidiens = valeur finale - capital apporté = P&L réalisé + latent."""
    tx = _tx()
    res = pf.build_portfolio(tx, prices)
    assert res.pnl.sum() == pytest.approx(res.value.iloc[-1] - res.flows.sum())
    pos = pf.positions_table(res.transactions, prices.iloc[-1], cash_value=res.cash.iloc[-1])
    assert pos["P&L total"].sum() == pytest.approx(res.pnl.sum(), rel=1e-9)
    assert res.quantities["AAA"].iloc[-1] == 60


def test_value_identity_and_twr(prices):
    res = pf.build_portfolio(_tx(), prices)
    mv = res.quantities * prices[["AAA", "BBB"]].reindex(res.value.index).ffill()
    assert np.allclose(res.value, res.cash + mv.sum(axis=1))
    # Les dépôts ne doivent pas compter comme de la performance
    jump = res.returns.loc["2022-01-10"]
    assert abs(jump) < 0.1


def test_short_sale_rejected(prices):
    bad = pf.load_transactions(
        pd.DataFrame({"date": ["2021-02-01", "2021-02-01"], "ticker": ["CASH", "AAA"], "quantity": [1000, -5]})
    )
    with pytest.raises(ValueError):
        pf.build_portfolio(bad, prices)


def test_negative_cash_rejected(prices):
    bad = pf.load_transactions(
        pd.DataFrame({"date": ["2021-02-01", "2021-02-01"], "ticker": ["CASH", "AAA"], "quantity": [10, 100]})
    )
    with pytest.raises(ValueError):
        pf.build_portfolio(bad, prices)


def test_risk_contributions_sum_to_one(prices):
    rets = prices.pct_change().dropna()
    w = pd.Series({"AAA": 0.5, "BBB": 0.3})
    rc = pf.risk_contributions(w, rets)
    assert rc["% du risque"].sum() == pytest.approx(1.0)
