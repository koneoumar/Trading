import numpy as np
import pandas as pd
import pytest

from quantlab import metrics as m


def _series(values):
    return pd.Series(values, index=pd.bdate_range("2020-01-01", periods=len(values)), dtype=float)


def test_max_drawdown_simple():
    r = _series([0.10, -0.50, 0.20])  # richesse : 1.1, 0.55, 0.66
    assert m.max_drawdown(r) == pytest.approx(-0.5)
    d = m.drawdown_details(r)
    assert d["creux"] == r.index[1]
    assert pd.isna(d["recuperation"])


def test_drawdown_starts_from_initial_capital():
    r = _series([-0.10, 0.05])  # le pic est le capital initial (1.0)
    assert m.max_drawdown(r) == pytest.approx(-0.10)


def test_sharpe_matches_formula():
    rng = np.random.default_rng(0)
    r = _series(rng.normal(0.0005, 0.01, 1000))
    expected = r.mean() / r.std(ddof=1) * np.sqrt(252)
    assert m.sharpe(r, rf=0.0) == pytest.approx(expected)


def test_alpha_beta_exact_linear_relation():
    rng = np.random.default_rng(1)
    b = _series(rng.normal(0.0004, 0.01, 500))
    r = 0.0002 + 1.5 * b
    ab = m.alpha_beta(r, b, rf=0.0)
    assert ab["beta"] == pytest.approx(1.5)
    assert ab["alpha_ann"] == pytest.approx(0.0002 * 252)
    assert ab["r2"] == pytest.approx(1.0)


def test_var_cvar_ordering():
    rng = np.random.default_rng(2)
    r = _series(rng.normal(0, 0.01, 2000))
    var, cvar = m.var_cvar(r, 0.95)
    assert var > 0 and cvar > var


def test_cagr_and_total_return():
    r = _series([0.01] * 252)
    assert m.total_return(r) == pytest.approx(1.01**252 - 1)
    assert m.cagr(r) == pytest.approx(1.01**252 - 1)


def test_monthly_table_shape():
    r = pd.Series(0.001, index=pd.bdate_range("2021-01-01", "2022-06-30"))
    t = m.monthly_returns_table(r)
    assert list(t.index) == [2021, 2022]
    assert "Année" in t.columns and t.loc[2021, "Jan"] > 0
