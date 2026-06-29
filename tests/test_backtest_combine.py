"""Backtest mechanics and composite construction."""

from __future__ import annotations

import numpy as np
import pandas as pd

from alphaforge.backtest import decile_long_short_weights, run_backtest
from alphaforge.combine import equal_weight_composite, ic_weighted_composite
from alphaforge.data import forward_returns
from alphaforge.evaluation import get_rebalance_dates
from alphaforge.signals import compute_signals


def test_long_short_weights_are_dollar_neutral(synthetic_data):
    row = synthetic_data.close.iloc[-1]
    w = decile_long_short_weights(row, 5)
    assert np.isclose(w.sum(), 0.0)          # dollar neutral
    assert np.isclose(w[w > 0].sum(), 1.0)   # $1 long
    assert np.isclose(w[w < 0].sum(), -1.0)  # $1 short


def test_predictive_signal_makes_money_gross(synthetic_data):
    # A signal equal to the ~holding-period forward return (which the monthly
    # backtest actually earns) should be profitable gross.
    fwd = forward_returns(synthetic_data.close, 21)
    rebal = get_rebalance_dates(synthetic_data.dates, "M")
    res = run_backtest(fwd, synthetic_data.close, rebal, n_deciles=5, execution_lag=1, cost_bps=0.0)
    assert res.stats_gross["ann_return"] > 0


def test_costs_reduce_returns(synthetic_data, config):
    signals = compute_signals(synthetic_data, config)
    rebal = get_rebalance_dates(synthetic_data.dates, "M")
    sig = signals["reversal_1m"]
    free = run_backtest(sig, synthetic_data.close, rebal, n_deciles=5, cost_bps=0.0)
    costly = run_backtest(sig, synthetic_data.close, rebal, n_deciles=5, cost_bps=50.0)
    assert costly.net_returns.sum() < free.net_returns.sum()
    assert (costly.turnover >= 0).all()


def test_equal_weight_composite_is_mean(synthetic_data, config):
    signals = compute_signals(synthetic_data, config)
    ew = equal_weight_composite(signals)
    # Compare on a fully-populated late row (ignoring NaN handling differences).
    row = ew.dropna(how="all").index[-1]
    manual = np.nanmean([s.loc[row].values for s in signals.values()], axis=0)
    assert np.allclose(ew.loc[row].values, manual, equal_nan=True)


def test_ic_weights_sum_to_unit_l1(synthetic_data, config):
    signals = compute_signals(synthetic_data, config)
    rebal = get_rebalance_dates(synthetic_data.dates, "M")
    comp = ic_weighted_composite(signals, synthetic_data.close, rebal,
                                 horizon=21, lookback=6, min_periods=3)
    # After enough history, |weights| should sum to ~1 (L1-normalised).
    late = comp.weights.dropna().tail(3)
    for _, row in late.iterrows():
        assert np.isclose(row.abs().sum(), 1.0, atol=1e-6) or np.isclose(row.sum(), 1.0, atol=1e-6)
