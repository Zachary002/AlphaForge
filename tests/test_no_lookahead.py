"""The central guarantee: no future data leaks into any time-t signal or weight.

For every registered signal we compute it twice — once on clean data, once on data
whose *future* (post-cutoff) rows have been replaced with arbitrary noise — and
assert the two agree on every date up to and including the cutoff. The same idea is
applied to the walk-forward IC-weighted composite weights and to backtest P&L.
"""

from __future__ import annotations

import pandas as pd
import pytest

from alphaforge.backtest import run_backtest
from alphaforge.combine import ic_weighted_composite
from alphaforge.evaluation import get_rebalance_dates
from alphaforge.signals import SIGNALS, compute_signals
from conftest import perturb_future

CUTOFF = 320  # leave room for 252-day windows before, and a future to perturb after


@pytest.mark.parametrize("name", list(SIGNALS.keys()))
def test_signal_is_point_in_time(synthetic_data, name):
    fn, _desc = SIGNALS[name]
    clean = fn(synthetic_data)
    perturbed = fn(perturb_future(synthetic_data, CUTOFF))

    a = clean.iloc[: CUTOFF + 1]
    b = perturbed.iloc[: CUTOFF + 1]
    # Sanity: the perturbation must actually change *something* in the future,
    # otherwise the test would be vacuous.
    assert not clean.iloc[CUTOFF + 1:].equals(perturbed.iloc[CUTOFF + 1:])
    pd.testing.assert_frame_equal(a, b, check_exact=False, rtol=1e-9, atol=1e-12)


def test_composite_weights_are_point_in_time(synthetic_data, config):
    signals_clean = compute_signals(synthetic_data, config)
    signals_pert = compute_signals(perturb_future(synthetic_data, CUTOFF), config)
    rebal = get_rebalance_dates(synthetic_data.dates, "M")

    clean = ic_weighted_composite(
        signals_clean, synthetic_data.close, rebal, horizon=21, lookback=6, min_periods=3
    )
    pert = ic_weighted_composite(
        signals_pert, perturb_future(synthetic_data, CUTOFF).close, rebal,
        horizon=21, lookback=6, min_periods=3,
    )
    cutoff_date = synthetic_data.dates[CUTOFF]
    # IC weights formed on/before the cutoff must not see post-cutoff returns.
    cw = clean.weights[clean.weights.index <= cutoff_date]
    pw = pert.weights.reindex(cw.index)
    pd.testing.assert_frame_equal(cw, pw, check_exact=False, rtol=1e-9, atol=1e-12)


def test_backtest_pnl_is_point_in_time(synthetic_data, config):
    signals = compute_signals(synthetic_data, config)
    rebal = get_rebalance_dates(synthetic_data.dates, "M")
    sig = signals["momentum_12_1"]

    clean = run_backtest(sig, synthetic_data.close, rebal, n_deciles=5, execution_lag=1)
    pert_data = perturb_future(synthetic_data, CUTOFF)
    pert = run_backtest(sig, pert_data.close, rebal, n_deciles=5, execution_lag=1)

    cutoff_date = synthetic_data.dates[CUTOFF]
    cn = clean.net_returns[clean.net_returns.index <= cutoff_date]
    pn = pert.net_returns.reindex(cn.index)
    pd.testing.assert_series_equal(cn, pn, check_exact=False, rtol=1e-9, atol=1e-12)


def test_execution_lag_must_be_positive(synthetic_data):
    rebal = get_rebalance_dates(synthetic_data.dates, "M")
    sig = SIGNALS["momentum_12_1"][0](synthetic_data)
    with pytest.raises(ValueError):
        run_backtest(sig, synthetic_data.close, rebal, execution_lag=0)
