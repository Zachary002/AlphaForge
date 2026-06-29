"""Matplotlib figures for the IC study and composite backtest.

All functions save a PNG to ``reports/figures`` and return the path. Uses the Agg
backend so scripts run headless / in CI.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

plt.rcParams.update({"figure.dpi": 120, "axes.grid": True, "grid.alpha": 0.3})


def _save(fig: plt.Figure, out_dir: Path, name: str) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / name
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_ic_bars(ic_table: pd.DataFrame, out_dir: Path, horizon: int) -> Path:
    """Bar chart of mean IC per signal (sorted), with ICIR annotated."""
    tbl = ic_table.sort_values("mean_ic")
    fig, ax = plt.subplots(figsize=(8, 5))
    colors = ["#2b8cbe" if v >= 0 else "#cb4b4b" for v in tbl["mean_ic"]]
    ax.barh(tbl.index, tbl["mean_ic"], color=colors)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel(f"Mean rank-IC (horizon = {horizon}d)")
    ax.set_title(f"Information Coefficient by signal (h={horizon}d)")
    for i, (name, row) in enumerate(tbl.iterrows()):
        ax.text(row["mean_ic"], i, f"  ICIR={row['icir']:.2f}", va="center",
                fontsize=8, color="#333333")
    return _save(fig, out_dir, f"ic_bars_h{horizon}.png")


def plot_ic_decay(decay_by_signal: dict[str, pd.DataFrame], out_dir: Path) -> Path:
    """Mean IC vs. horizon for each signal (the IC-decay profile)."""
    fig, ax = plt.subplots(figsize=(8, 5))
    for name, decay in decay_by_signal.items():
        ax.plot(decay.index, decay["mean_ic"], marker="o", label=name, lw=1.2)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xlabel("Forward horizon (trading days)")
    ax.set_ylabel("Mean rank-IC")
    ax.set_title("IC decay across horizons")
    ax.legend(fontsize=7, ncol=2)
    return _save(fig, out_dir, "ic_decay.png")


def plot_decile_monotonicity(mean_returns: pd.Series, out_dir: Path, name: str) -> Path:
    """Bar chart of mean forward return by decile bucket (0 = short, n-1 = long)."""
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.bar([str(i) for i in mean_returns.index], mean_returns.values * 100, color="#2b8cbe")
    ax.set_xlabel("Signal decile (0 = lowest score, top = highest)")
    ax.set_ylabel("Mean forward return (%)")
    ax.set_title(f"Decile monotonicity — {name}")
    return _save(fig, out_dir, f"decile_monotonicity_{name}.png")


def plot_equity_curves(curves: dict[str, pd.Series], out_dir: Path, name: str,
                       title: str = "Cumulative return") -> Path:
    """Overlay cumulative-wealth curves (log scale)."""
    fig, ax = plt.subplots(figsize=(9, 5))
    for label, curve in curves.items():
        ax.plot(curve.index, curve.values, label=label, lw=1.4)
    ax.set_yscale("log")
    ax.set_ylabel("Growth of $1 (log scale)")
    ax.set_title(title)
    ax.legend(fontsize=8)
    return _save(fig, out_dir, f"{name}.png")


def plot_drawdown(net_returns: pd.Series, out_dir: Path, name: str) -> Path:
    """Underwater (drawdown) plot for a return stream."""
    cum = (1.0 + net_returns).cumprod()
    dd = cum / cum.cummax() - 1.0
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.fill_between(dd.index, dd.values * 100, 0, color="#cb4b4b", alpha=0.6)
    ax.set_ylabel("Drawdown (%)")
    ax.set_title(f"Drawdown — {name}")
    return _save(fig, out_dir, f"drawdown_{name}.png")


def plot_factor_weights(weights: pd.DataFrame, out_dir: Path) -> Path:
    """Stacked view of walk-forward IC weights over time."""
    fig, ax = plt.subplots(figsize=(9, 5))
    for col in weights.columns:
        ax.plot(weights.index, weights[col], lw=1.0, label=col)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_ylabel("IC weight")
    ax.set_title("Walk-forward IC weights by factor")
    ax.legend(fontsize=7, ncol=2)
    return _save(fig, out_dir, "factor_weights.png")
