import numpy as np
import pandas as pd
import pytest

from quantlab import backtest as bt
from quantlab import strategies as st
from quantlab.data import SECTOR_ETFS, get_prices, synthetic_prices


@pytest.fixture(scope="module")
def px():
    return synthetic_prices(["SPY"] + SECTOR_ETFS, start="2000-01-01", end="2012-12-31")


def test_synthetic_deterministic():
    a = synthetic_prices(["SPY", "XLK"], "2010-01-01", "2011-01-01")
    b = synthetic_prices(["XLK"], "2010-01-01", "2011-01-01")
    pd.testing.assert_series_equal(a["XLK"], b["XLK"])


def test_get_prices_synthetic_source():
    df = get_prices(["SPY"], start="2015-01-01", end="2015-12-31", source="synthetic")
    assert df.attrs["source"] == "synthetic" and len(df) > 200


def test_no_lookahead_signal_applied_next_day():
    idx = pd.bdate_range("2020-01-01", periods=6)
    r = pd.DataFrame({"A": [0.0, 0.10, 0.0, 0.0, 0.0, 0.0]}, index=idx)
    w = pd.DataFrame({"A": [0.0, 1.0, 1.0, 1.0, 1.0, 1.0]}, index=idx)  # signal dès le jour du +10 %
    res = bt.run_backtest(w, r, cost_bps=0, rf=0.0)
    assert res.returns.sum() == pytest.approx(0.0)  # le +10 % ne peut pas être capté
    with pytest.raises(ValueError):
        bt.run_backtest(w, r, lag=0)


def test_cost_on_single_entry():
    idx = pd.bdate_range("2020-01-01", periods=5)
    r = pd.DataFrame({"A": 0.0}, index=idx)
    w = pd.DataFrame({"A": [1.0] * 5}, index=idx)
    res = bt.run_backtest(w, r, cost_bps=10, rf=0.0)
    assert res.costs.sum() == pytest.approx(10 / 1e4)  # un seul achat initial


def test_cash_earns_rf():
    idx = pd.bdate_range("2020-01-01", periods=252)
    r = pd.DataFrame({"A": 0.0}, index=idx)
    w = pd.DataFrame({"A": 0.0}, index=idx)
    res = bt.run_backtest(w, r, cost_bps=0, rf=0.05)
    assert (1 + res.returns).prod() - 1 == pytest.approx(0.05, abs=1e-9)


def test_strategies_shapes_and_bounds(px):
    spy, sec = px["SPY"], px[SECTOR_ETFS]
    allw = st.all_strategies(spy, sec)
    assert len(allw) == 5
    for name, w in allw.items():
        assert w.index.equals(px.index), name
        assert not w.isna().any().any(), name
        assert (w >= 0).all().all(), name
    assert allw["Momentum sectoriel 12-1"].sum(axis=1).max() == pytest.approx(1.0)
    assert allw["Volatilité cible 10 %"].max().max() <= 1.5 + 1e-12
    assert set(np.unique(allw["Tendance SMA 50/200"].to_numpy())) <= {0.0, 1.0}
    assert allw["Faible volatilité sectorielle"].sum(axis=1).max() == pytest.approx(1.0)


def test_rebalance_only_at_month_end(px):
    w = st.sector_momentum(px[SECTOR_ETFS])
    changes = w.diff().abs().sum(axis=1) > 0
    month_ends = set(st.rebalance_dates(px.index, "M"))
    assert set(w.index[changes]) <= month_ends  # les poids ne changent qu'au dernier jour de bourse du mois


def test_full_pipeline_runs(px):
    ret = px.pct_change().iloc[1:]
    allw = st.all_strategies(px["SPY"], px[SECTOR_ETFS])
    results = {k: bt.run_backtest(w, ret, name=k) for k, w in allw.items()}
    tbl = bt.compare(results, ret["SPY"], start="2001-01-01")
    assert tbl.shape[0] == 6 and tbl["Sharpe"].notna().all()


def test_rsi_bounds():
    s = pd.Series(np.cumsum(np.random.default_rng(3).normal(0, 1, 300)) + 100)
    r = st.rsi(s, 2).dropna()
    assert ((r >= 0) & (r <= 100)).all()
