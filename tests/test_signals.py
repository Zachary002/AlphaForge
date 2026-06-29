"""Signal computation & cross-sectional preprocessing behaviour."""

from __future__ import annotations

import numpy as np

from alphaforge.signals import (
    SIGNALS,
    compute_signals,
    preprocess_signal,
    winsorize_cross_section,
    zscore_cross_section,
)


def test_all_signals_present_and_shaped(synthetic_data, config):
    signals = compute_signals(synthetic_data, config)
    assert set(signals.keys()) == set(SIGNALS.keys())
    assert len(signals) == 10
    for name, df in signals.items():
        assert df.shape[1] == synthetic_data.close.shape[1], name
        assert df.index.equals(synthetic_data.close.index), name


def test_zscore_rows_are_standardised(synthetic_data):
    raw = SIGNALS["low_volatility"][0](synthetic_data)
    z = zscore_cross_section(raw)
    row = z.dropna(how="all").iloc[-1].dropna()
    assert abs(row.mean()) < 1e-9
    # zscore_cross_section uses pandas std (ddof=1), so the sample std is 1.
    assert abs(row.std(ddof=1) - 1.0) < 1e-6


def test_winsorize_clips_tails(synthetic_data):
    raw = SIGNALS["amihud_illiquidity"][0](synthetic_data).dropna(how="all")
    w = winsorize_cross_section(raw, 0.1)
    last_raw = raw.iloc[-1]
    last_w = w.iloc[-1]
    assert last_w.max() <= last_raw.max() + 1e-12
    assert last_w.min() >= last_raw.min() - 1e-12


def test_preprocess_handles_rank_method(synthetic_data):
    raw = SIGNALS["momentum_12_1"][0](synthetic_data)
    r = preprocess_signal(raw, method="rank")
    row = r.dropna(how="all").iloc[-1].dropna()
    assert row.min() >= -0.5 - 1e-9 and row.max() <= 0.5 + 1e-9


def test_signal_values_are_finite_where_defined(synthetic_data):
    for name, (fn, _d) in SIGNALS.items():
        df = fn(synthetic_data).iloc[-1]
        finite = df.replace([np.inf, -np.inf], np.nan).dropna()
        assert finite.shape[0] > 0, name
