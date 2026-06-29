"""Signal evaluation: information coefficient, IC decay, quantile portfolios, stats.

All quantities here are computed on *rebalance dates* using **forward** returns as
the prediction target. The signal at date ``t`` is paired with the return realised
over ``(t, t+h]``; the signal value itself never sees data beyond ``t`` (that is the
responsibility of :mod:`alphaforge.signals`). This module only ever *reads* forward
returns as a label, never feeds them back into a signal.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from .data import forward_returns


# ---------------------------------------------------------------------------
# Rebalance calendar
# ---------------------------------------------------------------------------
def get_rebalance_dates(index: pd.DatetimeIndex, freq: str) -> pd.DatetimeIndex:
    """Pick trading dates on which to rebalance.

    ``freq`` is "W" (last trading day of each ISO week) or "M" (last trading day of
    each calendar month). Only dates present in ``index`` are returned, so the
    calendar is always aligned to actual trading days.
    """
    s = pd.Series(index, index=index)
    if freq.upper().startswith("W"):
        grouped = s.groupby([index.isocalendar().year, index.isocalendar().week])
    elif freq.upper().startswith("M"):
        grouped = s.groupby([index.year, index.month])
    else:
        raise ValueError(f"Unsupported rebalance_freq: {freq!r}")
    last = grouped.max()
    return pd.DatetimeIndex(sorted(last.values))


# ---------------------------------------------------------------------------
# Information coefficient
# ---------------------------------------------------------------------------
@dataclass
class ICResult:
    """IC summary for one (signal, horizon)."""

    horizon: int
    ic_series: pd.Series       # per-rebalance-date rank IC
    mean_ic: float
    ic_std: float
    icir: float                # mean / std (per period)
    t_stat: float              # mean / (std / sqrt(n))
    p_value: float
    hit_rate: float            # fraction of periods with IC > 0
    n_periods: int

    def as_row(self) -> dict[str, float]:
        return {
            "horizon": self.horizon,
            "mean_ic": self.mean_ic,
            "ic_std": self.ic_std,
            "icir": self.icir,
            "t_stat": self.t_stat,
            "p_value": self.p_value,
            "ic_hit_rate": self.hit_rate,
            "n_periods": self.n_periods,
        }


def _spearman(a: pd.Series, b: pd.Series) -> float:
    mask = a.notna() & b.notna()
    if mask.sum() < 5:
        return np.nan
    rho, _ = stats.spearmanr(a[mask], b[mask])
    return float(rho)


def compute_ic(
    signal: pd.DataFrame,
    close: pd.DataFrame,
    horizon: int,
    rebalance_dates: pd.DatetimeIndex,
) -> ICResult:
    """Spearman rank IC between a signal and its forward return at each rebalance date."""
    fwd = forward_returns(close, horizon)
    dates = [d for d in rebalance_dates if d in signal.index and d in fwd.index]
    ics: dict[pd.Timestamp, float] = {}
    for d in dates:
        ics[d] = _spearman(signal.loc[d], fwd.loc[d])
    ic_series = pd.Series(ics).dropna()
    n = int(ic_series.shape[0])
    mean_ic = float(ic_series.mean()) if n else np.nan
    ic_std = float(ic_series.std(ddof=1)) if n > 1 else np.nan
    icir = mean_ic / ic_std if ic_std and not np.isnan(ic_std) else np.nan
    t_stat = mean_ic / (ic_std / np.sqrt(n)) if ic_std and n > 1 else np.nan
    p_value = float(2 * (1 - stats.t.cdf(abs(t_stat), df=n - 1))) if n > 1 else np.nan
    hit_rate = float((ic_series > 0).mean()) if n else np.nan
    return ICResult(horizon, ic_series, mean_ic, ic_std, icir, t_stat, p_value, hit_rate, n)


def ic_decay(
    signal: pd.DataFrame,
    close: pd.DataFrame,
    horizons: list[int],
    rebalance_dates: pd.DatetimeIndex,
) -> pd.DataFrame:
    """Mean IC / ICIR / t-stat across horizons (the IC-decay profile)."""
    rows = [compute_ic(signal, close, h, rebalance_dates).as_row() for h in horizons]
    return pd.DataFrame(rows).set_index("horizon")


def ic_table(
    signals: dict[str, pd.DataFrame],
    close: pd.DataFrame,
    horizon: int,
    rebalance_dates: pd.DatetimeIndex,
) -> pd.DataFrame:
    """Full IC table over all signals at a single horizon (no cherry-picking)."""
    rows = {}
    for name, sig in signals.items():
        rows[name] = compute_ic(sig, close, horizon, rebalance_dates).as_row()
    table = pd.DataFrame(rows).T
    return table.sort_values("icir", ascending=False)


# ---------------------------------------------------------------------------
# Quantile (decile/quintile) portfolios
# ---------------------------------------------------------------------------
@dataclass
class QuantileResult:
    """Gross quantile-portfolio analysis sampled at rebalance dates."""

    n_quantiles: int
    horizon: int
    mean_returns: pd.Series          # mean forward return per quantile bucket
    bucket_returns: pd.DataFrame     # per-period return of each bucket
    long_short: pd.Series            # per-period top-minus-bottom return
    monotonicity: float              # Spearman corr(bucket index, mean return)


def quantile_portfolios(
    signal: pd.DataFrame,
    close: pd.DataFrame,
    n_quantiles: int,
    horizon: int,
    rebalance_dates: pd.DatetimeIndex,
) -> QuantileResult:
    """Sort each cross-section into ``n_quantiles`` equal buckets; track forward returns.

    Returns are *gross* and sampled once per rebalance date (non-overlapping when
    the rebalance spacing matches the horizon). The realistic, cost-aware version
    lives in :mod:`alphaforge.backtest`.
    """
    fwd = forward_returns(close, horizon)
    dates = [d for d in rebalance_dates if d in signal.index and d in fwd.index]
    records: list[dict[str, float]] = []
    for d in dates:
        s = signal.loc[d].dropna()
        r = fwd.loc[d]
        s = s[s.index.isin(r.index)]
        if s.shape[0] < n_quantiles * 2:
            continue
        try:
            buckets = pd.qcut(s.rank(method="first"), n_quantiles, labels=False)
        except ValueError:
            continue
        rec: dict[str, float] = {}
        for q in range(n_quantiles):
            members = buckets.index[buckets == q]
            rec[q] = float(r.loc[members].mean())
        records.append(rec)

    bucket_returns = pd.DataFrame(records, index=[d for d in dates][: len(records)])
    bucket_returns = bucket_returns.reindex(columns=range(n_quantiles))
    mean_returns = bucket_returns.mean()
    long_short = bucket_returns[n_quantiles - 1] - bucket_returns[0]
    if mean_returns.notna().sum() >= 3:
        mono, _ = stats.spearmanr(range(n_quantiles), mean_returns.values)
    else:
        mono = np.nan
    return QuantileResult(
        n_quantiles=n_quantiles,
        horizon=horizon,
        mean_returns=mean_returns,
        bucket_returns=bucket_returns,
        long_short=long_short,
        monotonicity=float(mono),
    )


# ---------------------------------------------------------------------------
# Portfolio statistics
# ---------------------------------------------------------------------------
def max_drawdown(cum: pd.Series) -> float:
    """Maximum peak-to-trough drawdown of a cumulative-wealth curve."""
    running_max = cum.cummax()
    dd = cum / running_max - 1.0
    return float(dd.min())


def portfolio_stats(returns: pd.Series, periods_per_year: float) -> dict[str, float]:
    """Standard performance stats for a periodic return stream.

    ``periods_per_year`` annualises mean/vol (e.g. 252 for daily, 12 for monthly).
    """
    r = returns.dropna()
    n = int(r.shape[0])
    if n == 0:
        return {k: np.nan for k in
                ["total_return", "ann_return", "ann_vol", "sharpe", "sortino",
                 "max_drawdown", "hit_rate", "n_periods"]}
    cum = (1.0 + r).cumprod()
    total_return = float(cum.iloc[-1] - 1.0)
    ann_return = float((1.0 + r.mean()) ** periods_per_year - 1.0)
    ann_vol = float(r.std(ddof=1) * np.sqrt(periods_per_year)) if n > 1 else np.nan
    sharpe = float(r.mean() / r.std(ddof=1) * np.sqrt(periods_per_year)) if n > 1 and r.std(ddof=1) else np.nan
    downside = r[r < 0]
    dstd = downside.std(ddof=1) if downside.shape[0] > 1 else np.nan
    sortino = float(r.mean() / dstd * np.sqrt(periods_per_year)) if dstd and not np.isnan(dstd) else np.nan
    return {
        "total_return": total_return,
        "ann_return": ann_return,
        "ann_vol": ann_vol,
        "sharpe": sharpe,
        "sortino": sortino,
        "max_drawdown": max_drawdown(cum),
        "hit_rate": float((r > 0).mean()),
        "n_periods": float(n),
    }


def expected_max_sharpe(trial_sharpes: np.ndarray) -> float:
    """Expected maximum Sharpe under the null (Bailey & López de Prado, 2014).

    ``trial_sharpes`` are the (per-observation) Sharpe estimates of all strategies
    tried; their cross-sectional dispersion sets the scale of the order statistic.
    """
    sr = np.asarray(trial_sharpes, dtype=float)
    sr = sr[np.isfinite(sr)]
    n = sr.shape[0]
    if n < 2:
        return np.nan
    var_trials = float(np.var(sr, ddof=1))
    if var_trials <= 0:
        return 0.0
    emc = 0.5772156649  # Euler-Mascheroni
    z1 = stats.norm.ppf(1 - 1.0 / n)
    z2 = stats.norm.ppf(1 - 1.0 / (n * np.e))
    return float(np.sqrt(var_trials) * ((1 - emc) * z1 + emc * z2))


def deflated_sharpe_ratio(
    candidate_sharpe: float,
    trial_sharpes: np.ndarray,
    n_obs: int,
    skew: float = 0.0,
    kurtosis: float = 3.0,
) -> float:
    """Deflated Sharpe ratio (Bailey & López de Prado, 2014).

    Returns the probability that the candidate strategy's *true* Sharpe is positive
    once we account for (i) selecting the best of ``len(trial_sharpes)`` strategies
    and (ii) the sampling error of the Sharpe estimate (Lo, 2002) including the
    return distribution's skew/kurtosis. All Sharpes must be in the **same
    per-observation units** (i.e. not annualised). A value near 0 means the result
    is indistinguishable from luck given the number of trials.
    """
    if n_obs < 2:
        return np.nan
    sr_star = expected_max_sharpe(trial_sharpes)
    if not np.isfinite(sr_star):
        return np.nan
    sr = candidate_sharpe
    denom = np.sqrt(1.0 - skew * sr + (kurtosis - 1) / 4.0 * sr**2)
    if denom <= 0:
        return np.nan
    z = (sr - sr_star) * np.sqrt(n_obs - 1) / denom
    return float(stats.norm.cdf(z))
