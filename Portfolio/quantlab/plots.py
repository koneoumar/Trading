"""Graphiques matplotlib : palette catégorielle fixe (ordre stable), fond clair, marques fines."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter, PercentFormatter

from . import metrics as m

# Palette catégorielle (ordre fixe) et encres.
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
BENCH_COLOR = "#898781"
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e1e0d9"
POS, NEG, MID = "#2a78d6", "#e34948", "#f0efec"
DIVERGING = LinearSegmentedColormap.from_list("rdbu_gray", [NEG, MID, POS])
SEQUENTIAL = LinearSegmentedColormap.from_list("blues", ["#cde2fb", "#3987e5", "#0d366b"])


def apply_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
            "axes.edgecolor": "#c3c2b7", "axes.labelcolor": INK2, "axes.titlecolor": INK,
            "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
            "axes.spines.top": False, "axes.spines.right": False,
            "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
            "xtick.color": "#898781", "ytick.color": "#898781", "text.color": INK,
            "legend.frameon": False, "legend.fontsize": 9, "font.size": 10,
            "lines.linewidth": 1.6, "figure.dpi": 110, "figure.figsize": (10, 4.5),
        }
    )


apply_style()


def _colors(names, bench_names=("Buy & hold SPY", "SPY", "Benchmark")) -> dict:
    cols, i = {}, 0
    for n in names:
        if n in bench_names:
            cols[n] = BENCH_COLOR
        else:
            cols[n] = PALETTE[i % len(PALETTE)]
            i += 1
    return cols


def _legend(ax, **kw):
    ax.legend(loc=kw.pop("loc", "upper left"), **kw)


# ------------------------------ séries ------------------------------------ #
def plot_equity(returns: dict[str, pd.Series], log: bool = True, title: str = "Valeur cumulée (base 100)"):
    cols = _colors(list(returns))
    fig, ax = plt.subplots()
    for k, r in returns.items():
        eq = 100 * (1 + r.dropna()).cumprod()
        ax.plot(eq.index, eq.values, label=k, color=cols[k], lw=1.2 if k in ("Buy & hold SPY", "SPY") else 1.7)
    if log:
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 3.0, 5.0), numticks=14))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
        ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_title(title + (" — échelle log" if log else ""))
    _legend(ax)
    fig.tight_layout()
    return fig


def plot_drawdowns(returns: dict[str, pd.Series], title: str = "Drawdowns"):
    cols = _colors(list(returns))
    fig, ax = plt.subplots()
    for k, r in returns.items():
        dd = m.drawdown_series(r)
        ax.plot(dd.index, dd.values, label=k, color=cols[k], lw=1.2 if k in ("Buy & hold SPY", "SPY") else 1.5)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_title(title)
    _legend(ax, loc="lower left")
    fig.tight_layout()
    return fig


def plot_series(series: dict[str, pd.Series], title: str, ylabel: str = "", hline: float | None = None, pct: bool = False):
    cols = _colors(list(series))
    fig, ax = plt.subplots()
    for k, s in series.items():
        ax.plot(s.index, s.values, label=k, color=cols[k])
    if hline is not None:
        ax.axhline(hline, color="#c3c2b7", lw=0.9)
    if pct:
        ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    if len(series) > 1:
        _legend(ax)
    fig.tight_layout()
    return fig


def plot_pnl(pnl: pd.Series, cum_pnl: pd.Series, devise: str = "USD"):
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 6.5), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    a1.plot(cum_pnl.index, cum_pnl.values, color=PALETTE[0])
    a1.axhline(0, color="#c3c2b7", lw=0.9)
    a1.set_title(f"P&L cumulé ({devise})")
    a1.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    colors = np.where(pnl.values >= 0, POS, NEG)
    a2.bar(pnl.index, pnl.values, color=colors, width=1.5)
    a2.set_title(f"P&L journalier ({devise})")
    a2.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    fig.tight_layout()
    return fig


# ------------------------------ matrices ---------------------------------- #
def plot_monthly_heatmap(tbl: pd.DataFrame, title: str = "Rendements mensuels"):
    data = tbl.drop(columns=["Année"], errors="ignore")
    lim = float(np.nanpercentile(np.abs(data.values), 95)) or 0.05
    fig, ax = plt.subplots(figsize=(10, max(2.5, 0.38 * len(data) + 1.2)))
    ax.imshow(data.values, cmap=DIVERGING, vmin=-lim, vmax=lim, aspect="auto")
    ax.set_xticks(range(data.shape[1]), data.columns)
    ax.set_yticks(range(data.shape[0]), data.index)
    ax.grid(False)
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            v = data.values[i, j]
            if not np.isnan(v):
                ax.text(j, i, f"{v:.1%}", ha="center", va="center", fontsize=7, color=INK)
    ax.set_title(title)
    fig.tight_layout()
    return fig


def plot_corr(corr: pd.DataFrame, title: str = "Corrélations"):
    n = len(corr)
    fig, ax = plt.subplots(figsize=(max(5, 0.7 * n + 2), max(4, 0.7 * n + 1)))
    ax.imshow(corr.values, cmap=DIVERGING, vmin=-1, vmax=1)
    ax.set_xticks(range(n), corr.columns, rotation=45, ha="right")
    ax.set_yticks(range(n), corr.index)
    ax.grid(False)
    for i in range(n):
        for j in range(n):
            ax.text(j, i, f"{corr.values[i, j]:.2f}", ha="center", va="center", fontsize=8, color=INK)
    ax.set_title(title)
    fig.tight_layout()
    return fig


def plot_sweep_heatmap(pivot: pd.DataFrame, title: str, fmt: str = "{:.2f}"):
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.imshow(pivot.values, cmap=SEQUENTIAL, aspect="auto")
    ax.set_xticks(range(pivot.shape[1]), pivot.columns)
    ax.set_yticks(range(pivot.shape[0]), pivot.index)
    ax.set_xlabel(pivot.columns.name or "")
    ax.set_ylabel(pivot.index.name or "")
    ax.grid(False)
    mid = np.nanmean(pivot.values)
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            v = pivot.values[i, j]
            if not np.isnan(v):
                ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=9, color="white" if v > mid else INK)
    ax.set_title(title)
    fig.tight_layout()
    return fig


# ------------------------------ barres ------------------------------------ #
def plot_bars(s: pd.Series, title: str, pct: bool = True, horizontal: bool = True):
    fig, ax = plt.subplots(figsize=(10, max(2.8, 0.42 * len(s) + 1.2)))
    colors = [POS if v >= 0 else NEG for v in s.values]
    if horizontal:
        y = np.arange(len(s))[::-1]
        ax.barh(y, s.values, color=colors, height=0.6)
        ax.set_yticks(y, s.index)
        ax.axvline(0, color="#c3c2b7", lw=0.9)
        ax.grid(axis="y", visible=False)
        axis = ax.xaxis
    else:
        ax.bar(s.index, s.values, color=colors, width=0.6)
        ax.axhline(0, color="#c3c2b7", lw=0.9)
        ax.grid(axis="x", visible=False)
        axis = ax.yaxis
    axis.set_major_formatter(PercentFormatter(1.0, decimals=0) if pct else FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.set_title(title)
    fig.tight_layout()
    return fig


def plot_weights_area(weights: pd.DataFrame, title: str = "Poids dans le temps"):
    cols = _colors(list(weights.columns))
    fig, ax = plt.subplots()
    ax.stackplot(weights.index, weights.T.values, labels=weights.columns, colors=[cols[c] for c in weights.columns], edgecolor=SURFACE, linewidth=0.4)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_title(title)
    ax.legend(loc="upper left", ncol=min(5, len(weights.columns)), fontsize=8)
    fig.tight_layout()
    return fig
