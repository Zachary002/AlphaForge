"""Shared fixtures: synthetic OHLCV panels so tests run offline & deterministically."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from alphaforge.config import Config
from alphaforge.data import PriceData


def _make_panels(n_days: int = 400, n_tickers: int = 25, seed: int = 7) -> PriceData:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2018-01-01", periods=n_days)
    tickers = [f"T{i:02d}" for i in range(n_tickers)]

    # Geometric random walks with per-name drift/vol so cross-sections vary.
    drift = rng.normal(0.0003, 0.0003, size=n_tickers)
    vol = rng.uniform(0.01, 0.03, size=n_tickers)
    shocks = rng.normal(0, 1, size=(n_days, n_tickers)) * vol + drift
    close = pd.DataFrame(100 * np.exp(np.cumsum(shocks, axis=0)), index=dates, columns=tickers)

    intraday = rng.uniform(0.0, 0.02, size=(n_days, n_tickers))
    high = close * (1 + intraday)
    low = close * (1 - intraday)
    open_ = close.shift(1).fillna(close.iloc[0])
    volume = pd.DataFrame(
        rng.lognormal(13, 0.5, size=(n_days, n_tickers)), index=dates, columns=tickers
    )
    return PriceData(close=close, open=open_, high=high, low=low, volume=volume)


@pytest.fixture
def synthetic_data() -> PriceData:
    return _make_panels()


@pytest.fixture
def config() -> Config:
    return Config(raw={
        "seed": 7,
        "backtest": {"rebalance_freq": "M", "holding_horizon": 21, "execution_lag": 1,
                     "n_deciles": 5, "cost_bps": 10.0, "annualisation_factor": 252},
        "ic": {"horizons": [1, 5, 21]},
        "combine": {"ic_lookback_periods": 6, "min_periods": 3},
        "preprocessing": {"winsorize_quantile": 0.01, "standardize": "zscore"},
    })


def perturb_future(data: PriceData, cutoff: int, seed: int = 99) -> PriceData:
    """Return a copy whose rows strictly after ``cutoff`` are replaced with noise.

    Used by the no-lookahead tests: any quantity that is point-in-time at a date
    on/before ``cutoff`` must be invariant to this perturbation.
    """
    rng = np.random.default_rng(seed)

    def _bomb(df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        future = out.iloc[cutoff + 1:]
        out.iloc[cutoff + 1:] = future.values * rng.uniform(1.5, 3.0, size=future.shape)
        return out

    return PriceData(
        close=_bomb(data.close), open=_bomb(data.open), high=_bomb(data.high),
        low=_bomb(data.low), volume=_bomb(data.volume),
    )
