#!/usr/bin/env python
"""Step 2 — information-coefficient study across all signals.

Produces:
    reports/ic_table.csv            full IC/ICIR table at the headline horizon
    reports/ic_decay.csv            mean IC per signal per horizon
    reports/figures/ic_bars_h*.png
    reports/figures/ic_decay.png
    reports/figures/decile_monotonicity_*.png

Usage:
    python scripts/2_run_ic_study.py
"""

from __future__ import annotations

import _bootstrap  # noqa: F401

_bootstrap.setup_logging()

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from alphaforge import plotting  # noqa: E402
from alphaforge.config import load_config, project_root  # noqa: E402
from alphaforge.data import build_price_data  # noqa: E402
from alphaforge.evaluation import (  # noqa: E402
    get_rebalance_dates,
    ic_decay,
    ic_table,
    quantile_portfolios,
)
from alphaforge.signals import compute_signals  # noqa: E402


def main() -> None:
    config = load_config()
    np.random.seed(config.seed)

    data = build_price_data(config)
    signals = compute_signals(data, config)

    horizons = list(config.ic.get("horizons", [1, 5, 21, 63]))
    headline_h = int(config.backtest.get("holding_horizon", 21))
    freq = str(config.backtest.get("rebalance_freq", "M"))
    rebal = get_rebalance_dates(data.dates, freq)
    print(f"Rebalance dates ({freq}): {len(rebal)}  | headline horizon: {headline_h}d")

    reports = project_root() / "reports"
    figs = reports / "figures"
    reports.mkdir(exist_ok=True)

    # --- Full IC table (every signal, no cherry-picking) ----------------------
    table = ic_table(signals, data.close, headline_h, rebal)
    table.to_csv(reports / "ic_table.csv")
    print("\n=== IC table (headline horizon) ===")
    with pd.option_context("display.float_format", lambda v: f"{v:.4f}"):
        print(table[["mean_ic", "ic_std", "icir", "t_stat", "p_value", "ic_hit_rate", "n_periods"]])

    # --- IC decay across horizons --------------------------------------------
    decay_by_signal = {
        name: ic_decay(sig, data.close, horizons, rebal) for name, sig in signals.items()
    }
    decay_long = pd.concat(
        {name: d["mean_ic"] for name, d in decay_by_signal.items()}, axis=1
    )
    decay_long.to_csv(reports / "ic_decay.csv")

    # --- Figures --------------------------------------------------------------
    plotting.plot_ic_bars(table, figs, headline_h)
    plotting.plot_ic_decay(decay_by_signal, figs)

    # Decile monotonicity for the 3 strongest signals by |ICIR|.
    top = table.reindex(table["icir"].abs().sort_values(ascending=False).index).head(3)
    mono_scores = {}
    for name in top.index:
        qr = quantile_portfolios(
            signals[name], data.close, config.backtest.get("n_deciles", 10), headline_h, rebal
        )
        mono_scores[name] = qr.monotonicity
        plotting.plot_decile_monotonicity(qr.mean_returns, figs, name)
    print("\nDecile monotonicity (top signals):",
          {k: round(v, 3) for k, v in mono_scores.items()})

    print(f"\nWrote IC table + decay to {reports} and figures to {figs}")


if __name__ == "__main__":
    main()
