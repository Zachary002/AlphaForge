"""Walk-forward long-short backtest engine with turnover and transaction costs.

Execution model (strictly no-lookahead)
---------------------------------------
* A signal is observed at the close of rebalance date ``t``.
* Target weights derived from it become effective ``execution_lag`` bars later, at
  the close of ``e = t + lag`` (default lag = 1, i.e. "decide on t, trade on t+1").
* Those weights earn returns only on days **after** ``e`` — implemented as
  ``held_weights.shift(1) * returns`` so the weight set at the close of one day
  multiplies the *next* day's return. No weight can ever touch a contemporaneous
  or future signal value.

Portfolio: dollar-neutral decile long-short. The top decile is long (weights sum
to +1), the bottom decile short (weights sum to -1); gross exposure is 2, net 0.
Turnover at each rebalance is ``sum|w_new - w_prev|`` and costs are charged as
``turnover * cost_bps / 1e4`` on the execution day.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import Config
from .data import daily_returns
from .evaluation import portfolio_stats


def decile_long_short_weights(signal_row: pd.Series, n_deciles: int) -> pd.Series:
    """Dollar-neutral weights: equal-weight long top decile, short bottom decile."""
    s = signal_row.dropna()
    if s.shape[0] < n_deciles * 2:
        return pd.Series(0.0, index=signal_row.index)
    buckets = pd.qcut(s.rank(method="first"), n_deciles, labels=False)
    longs = buckets.index[buckets == n_deciles - 1]
    shorts = buckets.index[buckets == 0]
    w = pd.Series(0.0, index=signal_row.index)
    if len(longs):
        w[longs] = 1.0 / len(longs)
    if len(shorts):
        w[shorts] = -1.0 / len(shorts)
    return w


@dataclass
class BacktestResult:
    """Daily P&L (gross & net of cost), turnover, and summary stats."""

    gross_returns: pd.Series
    net_returns: pd.Series
    turnover: pd.Series           # per-rebalance two-sided turnover
    weights: pd.DataFrame         # target weights at each execution date
    stats_gross: dict[str, float]
    stats_net: dict[str, float]

    @property
    def equity_net(self) -> pd.Series:
        return (1.0 + self.net_returns).cumprod()

    @property
    def equity_gross(self) -> pd.Series:
        return (1.0 + self.gross_returns).cumprod()


def run_backtest(
    signal: pd.DataFrame,
    close: pd.DataFrame,
    rebalance_dates: pd.DatetimeIndex,
    *,
    n_deciles: int = 10,
    execution_lag: int = 1,
    cost_bps: float = 10.0,
    annualisation_factor: float = 252,
) -> BacktestResult:
    """Run the dollar-neutral decile long-short backtest for one signal panel."""
    if execution_lag < 1:
        raise ValueError("execution_lag must be >= 1 to avoid lookahead")

    rets = daily_returns(close)
    trading_index = close.index
    pos = {d: i for i, d in enumerate(trading_index)}

    # 1) Build target weights at each execution date (signal from `lag` bars earlier).
    exec_records: dict[pd.Timestamp, pd.Series] = {}
    for t in rebalance_dates:
        if t not in pos:
            continue
        e_idx = pos[t] + execution_lag
        if e_idx >= len(trading_index):
            continue
        e_date = trading_index[e_idx]
        if t not in signal.index:
            continue
        exec_records[e_date] = decile_long_short_weights(signal.loc[t], n_deciles)

    if not exec_records:
        empty = pd.Series(dtype=float)
        nan_stats = portfolio_stats(empty, annualisation_factor)
        return BacktestResult(empty, empty, empty, pd.DataFrame(), nan_stats, nan_stats)

    weights = pd.DataFrame(exec_records).T.sort_index()
    weights = weights.reindex(columns=close.columns).fillna(0.0)

    # 2) Forward-fill held weights across all trading days between rebalances.
    held = weights.reindex(trading_index).ffill().fillna(0.0)

    # 3) Daily gross P&L: weights at close of d-1 earn return on d.
    gross = (held.shift(1) * rets).sum(axis=1)

    # 4) Turnover & costs charged on each execution date.
    prev_held = held.shift(1).fillna(0.0)
    turnover_series: dict[pd.Timestamp, float] = {}
    cost_daily = pd.Series(0.0, index=trading_index)
    for e_date in weights.index:
        new_w = held.loc[e_date]
        prev_w = prev_held.loc[e_date]
        to = float((new_w - prev_w).abs().sum())
        turnover_series[e_date] = to
        cost_daily.loc[e_date] = to * cost_bps / 1e4

    net = gross - cost_daily

    # Trim leading all-zero (pre-first-trade) period for cleaner stats.
    first = weights.index.min()
    gross = gross.loc[gross.index >= first]
    net = net.loc[net.index >= first]

    turnover = pd.Series(turnover_series).sort_index()
    return BacktestResult(
        gross_returns=gross,
        net_returns=net,
        turnover=turnover,
        weights=weights,
        stats_gross=portfolio_stats(gross, annualisation_factor),
        stats_net=portfolio_stats(net, annualisation_factor),
    )


def run_backtest_from_config(
    signal: pd.DataFrame,
    close: pd.DataFrame,
    rebalance_dates: pd.DatetimeIndex,
    config: Config,
    *,
    cost_bps: float | None = None,
) -> BacktestResult:
    """Convenience wrapper pulling backtest parameters from :class:`Config`."""
    bt = config.backtest
    return run_backtest(
        signal,
        close,
        rebalance_dates,
        n_deciles=int(bt.get("n_deciles", 10)),
        execution_lag=int(bt.get("execution_lag", 1)),
        cost_bps=float(bt.get("cost_bps", 10.0)) if cost_bps is None else cost_bps,
        annualisation_factor=float(bt.get("annualisation_factor", 252)),
    )


def equal_weight_benchmark(close: pd.DataFrame, annualisation_factor: float = 252) -> tuple[pd.Series, dict[str, float]]:
    """Equal-weight, long-only universe benchmark (daily returns + stats)."""
    rets = daily_returns(close)
    bench = rets.mean(axis=1)
    return bench, portfolio_stats(bench, annualisation_factor)
