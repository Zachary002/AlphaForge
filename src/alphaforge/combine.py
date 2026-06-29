"""Composite alpha construction.

Two combinations are provided:

* **Equal-weight** — the unweighted mean of the standardised signal panels.
* **IC-weighted (walk-forward)** — at each rebalance date ``t`` the weight of each
  signal is its average realised rank-IC over a trailing window of *past* rebalance
  dates. Crucially, an IC measured at date ``d`` depends on the return over
  ``(d, d+h]``, which is only known at ``d+h``; we therefore admit ``d`` into the
  weighting window for ``t`` only when ``d+h`` has already occurred on or before
  ``t``. This makes the fitted weights strictly point-in-time — there is no
  in-sample peeking at returns that have not yet realised.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .evaluation import compute_ic


def equal_weight_composite(signals: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Mean of the standardised signal panels (each already z-scored per date)."""
    panel = pd.concat(signals.values(), keys=signals.keys())
    # Average across the signal level (level 0) -> dates x tickers.
    return panel.groupby(level=1).mean()


def _availability_dates(
    rebalance_dates: pd.DatetimeIndex,
    trading_index: pd.DatetimeIndex,
    horizon: int,
) -> dict[pd.Timestamp, pd.Timestamp]:
    """Map each rebalance date d -> the date on which its h-forward return is known."""
    pos = {d: i for i, d in enumerate(trading_index)}
    out: dict[pd.Timestamp, pd.Timestamp] = {}
    for d in rebalance_dates:
        if d not in pos:
            continue
        j = pos[d] + horizon
        out[d] = trading_index[j] if j < len(trading_index) else pd.Timestamp.max
    return out


@dataclass
class CompositeResult:
    composite: pd.DataFrame      # rebalance-date x ticker composite scores
    weights: pd.DataFrame        # rebalance-date x signal IC weights used


def ic_weighted_composite(
    signals: dict[str, pd.DataFrame],
    close: pd.DataFrame,
    rebalance_dates: pd.DatetimeIndex,
    *,
    horizon: int,
    lookback: int,
    min_periods: int,
) -> CompositeResult:
    """Walk-forward IC-weighted composite. Falls back to equal weight early on."""
    names = list(signals.keys())
    # Per-signal IC series on rebalance dates (each value tied to date d).
    ic_series = {
        name: compute_ic(sig, close, horizon, rebalance_dates).ic_series
        for name, sig in signals.items()
    }
    avail = _availability_dates(rebalance_dates, pd.DatetimeIndex(close.index), horizon)

    comp_rows: dict[pd.Timestamp, pd.Series] = {}
    weight_rows: dict[pd.Timestamp, pd.Series] = {}

    for t in rebalance_dates:
        if t not in close.index:
            continue
        # Past rebalance dates whose forward-return window has fully closed by t.
        usable = [d for d in rebalance_dates if d < t and avail.get(d, pd.Timestamp.max) <= t]
        usable = usable[-lookback:] if lookback else usable

        if len(usable) < min_periods:
            w = pd.Series(1.0 / len(names), index=names)  # equal weight fallback
        else:
            raw_w = {}
            for name in names:
                hist = ic_series[name].reindex(usable).dropna()
                raw_w[name] = float(hist.mean()) if hist.shape[0] else 0.0
            w = pd.Series(raw_w)
            denom = w.abs().sum()
            w = w / denom if denom > 0 else pd.Series(1.0 / len(names), index=names)

        # Weighted sum of this date's standardised signals.
        row = None
        for name in names:
            if t not in signals[name].index:
                continue
            contrib = signals[name].loc[t] * w[name]
            row = contrib if row is None else row.add(contrib, fill_value=0.0)
        if row is not None:
            comp_rows[t] = row
            weight_rows[t] = w

    composite = pd.DataFrame(comp_rows).T.sort_index()
    weights = pd.DataFrame(weight_rows).T.sort_index()
    return CompositeResult(composite=composite, weights=weights)
