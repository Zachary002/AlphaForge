#!/usr/bin/env python
"""Step 3 — walk-forward long-short backtests: single factors, composites, sensitivity.

Produces:
    reports/backtest_metrics.csv      net-of-cost Sharpe/turnover/maxDD per strategy
    reports/sensitivity.csv           robustness to rebalance freq & cost assumptions
    reports/figures/equity_composite.png
    reports/figures/drawdown_composite.png
    reports/figures/factor_weights.png

Usage:
    python scripts/3_backtest_composite.py
"""

from __future__ import annotations

import _bootstrap  # noqa: F401

_bootstrap.setup_logging()

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats as _stats  # noqa: E402

from alphaforge import plotting  # noqa: E402
from alphaforge.backtest import (  # noqa: E402
    equal_weight_benchmark,
    run_backtest_from_config,
)
from alphaforge.combine import equal_weight_composite, ic_weighted_composite  # noqa: E402
from alphaforge.config import load_config, project_root  # noqa: E402
from alphaforge.data import build_price_data  # noqa: E402
from alphaforge.evaluation import deflated_sharpe_ratio, get_rebalance_dates  # noqa: E402
from alphaforge.signals import SIGNALS, compute_signals  # noqa: E402


def _stat_row(name: str, res, turnover_mean: float) -> dict:
    s = res.stats_net
    g = res.stats_gross
    return {
        "strategy": name,
        "sharpe_net": s["sharpe"],
        "sharpe_gross": g["sharpe"],
        "ann_return_net": s["ann_return"],
        "ann_vol": s["ann_vol"],
        "max_drawdown": s["max_drawdown"],
        "hit_rate": s["hit_rate"],
        "avg_turnover": turnover_mean,
        "n_days": s["n_periods"],
    }


def main() -> None:
    config = load_config()
    np.random.seed(config.seed)
    ann = float(config.backtest.get("annualisation_factor", 252))
    headline_h = int(config.backtest.get("holding_horizon", 21))
    freq = str(config.backtest.get("rebalance_freq", "M"))

    data = build_price_data(config)
    signals = compute_signals(data, config)
    rebal = get_rebalance_dates(data.dates, freq)

    reports = project_root() / "reports"
    figs = reports / "figures"
    reports.mkdir(exist_ok=True)

    rows: list[dict] = []

    # --- Single-factor long-short backtests (net of cost) ---------------------
    for name, sig in signals.items():
        res = run_backtest_from_config(sig, data.close, rebal, config)
        rows.append(_stat_row(name, res, float(res.turnover.mean())))

    # --- Equal-weight composite ----------------------------------------------
    ew = equal_weight_composite(signals)
    ew_res = run_backtest_from_config(ew, data.close, rebal, config)
    rows.append(_stat_row("composite_equal_weight", ew_res, float(ew_res.turnover.mean())))

    # --- IC-weighted composite (walk-forward, no lookahead) ------------------
    cmb = config.combine
    comp = ic_weighted_composite(
        signals, data.close, rebal,
        horizon=headline_h,
        lookback=int(cmb.get("ic_lookback_periods", 12)),
        min_periods=int(cmb.get("min_periods", 6)),
    )
    icw_res = run_backtest_from_config(comp.composite, data.close, rebal, config)
    rows.append(_stat_row("composite_ic_weighted", icw_res, float(icw_res.turnover.mean())))

    # --- Equal-weight market benchmark (long-only) ---------------------------
    bench, bench_stats = equal_weight_benchmark(data.close, ann)
    rows.append({
        "strategy": "benchmark_equal_weight_market",
        "sharpe_net": bench_stats["sharpe"], "sharpe_gross": bench_stats["sharpe"],
        "ann_return_net": bench_stats["ann_return"], "ann_vol": bench_stats["ann_vol"],
        "max_drawdown": bench_stats["max_drawdown"], "hit_rate": bench_stats["hit_rate"],
        "avg_turnover": np.nan, "n_days": bench_stats["n_periods"],
    })

    metrics = pd.DataFrame(rows).set_index("strategy")
    metrics.to_csv(reports / "backtest_metrics.csv")
    print("\n=== Backtest metrics (net of cost) ===")
    with pd.option_context("display.float_format", lambda v: f"{v:.3f}"):
        print(metrics[["sharpe_net", "sharpe_gross", "ann_return_net", "ann_vol",
                       "max_drawdown", "avg_turnover"]])

    # --- Deflated Sharpe for the IC-weighted composite -----------------------
    # Trials = every single factor we tested + the two composites (per-obs Sharpe).
    trial_sharpes = (metrics["sharpe_net"].drop("benchmark_equal_weight_market")
                     / np.sqrt(ann)).values
    r = icw_res.net_returns.dropna()
    if r.std(ddof=1) > 0:
        sr_per_obs = r.mean() / r.std(ddof=1)
        dsr = deflated_sharpe_ratio(
            sr_per_obs, trial_sharpes, n_obs=int(r.shape[0]),
            skew=float(_stats.skew(r)), kurtosis=float(_stats.kurtosis(r, fisher=False)),
        )
        n_trials = int(np.isfinite(trial_sharpes).sum())
        print(f"\nComposite deflated-Sharpe P(SR>0 | {n_trials} trials): {dsr:.3f}")

    # --- Figures --------------------------------------------------------------
    bench_aligned = (1 + bench.reindex(icw_res.net_returns.index).fillna(0)).cumprod()
    plotting.plot_equity_curves(
        {
            "IC-weighted composite (net)": icw_res.equity_net,
            "Equal-weight composite (net)": ew_res.equity_net,
            "Equal-weight market": bench_aligned,
        },
        figs, "equity_composite",
        title=f"Composite long-short vs market ({freq} rebal, {config.backtest.get('cost_bps')}bps)",
    )
    plotting.plot_drawdown(icw_res.net_returns, figs, "composite")
    if not comp.weights.empty:
        plotting.plot_factor_weights(comp.weights, figs)

    # --- Sensitivity: rebalance frequency x cost assumption ------------------
    sens_rows: list[dict] = []
    for sfreq in ["M", "W"]:
        rb = get_rebalance_dates(data.dates, sfreq)
        # Recompute the composite per frequency (walk-forward, no lookahead).
        comp_s = ic_weighted_composite(
            signals, data.close, rb, horizon=headline_h,
            lookback=int(cmb.get("ic_lookback_periods", 12)),
            min_periods=int(cmb.get("min_periods", 6)),
        )
        for cost in [0.0, 5.0, 10.0, 20.0]:
            res = run_backtest_from_config(comp_s.composite, data.close, rb, config, cost_bps=cost)
            sens_rows.append({
                "rebalance_freq": sfreq, "cost_bps": cost,
                "sharpe_net": res.stats_net["sharpe"],
                "ann_return_net": res.stats_net["ann_return"],
                "max_drawdown": res.stats_net["max_drawdown"],
                "avg_turnover": float(res.turnover.mean()),
            })
    sens = pd.DataFrame(sens_rows)
    sens.to_csv(reports / "sensitivity.csv", index=False)
    print("\n=== Sensitivity (IC-weighted composite) ===")
    with pd.option_context("display.float_format", lambda v: f"{v:.3f}"):
        print(sens.to_string(index=False))

    print(f"\nWrote metrics + sensitivity to {reports} and figures to {figs}")


if __name__ == "__main__":
    main()
