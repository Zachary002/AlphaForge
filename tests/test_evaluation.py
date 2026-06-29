"""IC, forward returns, rebalance calendar, and portfolio statistics."""

from __future__ import annotations

import numpy as np
import pandas as pd

from alphaforge.data import forward_returns
from alphaforge.evaluation import (
    compute_ic,
    deflated_sharpe_ratio,
    get_rebalance_dates,
    portfolio_stats,
    quantile_portfolios,
)


def test_forward_returns_definition():
    close = pd.DataFrame({"A": [100, 110, 121, 133.1]})
    fwd = forward_returns(close, 1)
    assert np.isclose(fwd["A"].iloc[0], 0.10)
    assert np.isnan(fwd["A"].iloc[-1])  # no future bar


def test_rebalance_calendar_monthly(synthetic_data):
    rebal = get_rebalance_dates(synthetic_data.dates, "M")
    # One date per distinct (year, month) in the index.
    months = pd.PeriodIndex(synthetic_data.dates, freq="M").nunique()
    assert len(rebal) == months
    assert rebal.is_monotonic_increasing


def test_perfect_signal_has_high_ic(synthetic_data):
    # Use the (future) forward return itself as the signal -> rank IC == 1.
    fwd = forward_returns(synthetic_data.close, 5)
    rebal = get_rebalance_dates(synthetic_data.dates, "M")
    res = compute_ic(fwd, synthetic_data.close, 5, rebal)
    assert res.mean_ic > 0.99


def test_portfolio_stats_constant_returns():
    r = pd.Series([0.001] * 252)
    s = portfolio_stats(r, 252)
    assert s["max_drawdown"] == 0.0
    assert s["hit_rate"] == 1.0
    assert s["ann_return"] > 0


def test_deflated_sharpe_penalises_many_trials():
    # A modest Sharpe selected from many noisy trials should deflate toward 0;
    # the same Sharpe from few trials with a long sample should stay high.
    trials_many = np.random.default_rng(0).normal(0, 0.05, size=50)
    dsr_many = deflated_sharpe_ratio(0.06, trials_many, n_obs=3000)
    dsr_few = deflated_sharpe_ratio(0.06, np.array([0.06, 0.0, -0.01]), n_obs=3000)
    assert 0.0 <= dsr_many <= 1.0
    assert dsr_few > dsr_many


def test_quantile_long_short_signal_positive(synthetic_data):
    # Construct a signal positively correlated with next-period return.
    fwd = forward_returns(synthetic_data.close, 5)
    signal = fwd.shift(0) + np.random.default_rng(1).normal(0, 0.01, size=fwd.shape)
    rebal = get_rebalance_dates(synthetic_data.dates, "M")
    qr = quantile_portfolios(signal, synthetic_data.close, 5, 5, rebal)
    assert qr.long_short.mean() > 0
    assert qr.monotonicity > 0.5
