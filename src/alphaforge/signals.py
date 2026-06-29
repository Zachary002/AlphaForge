"""Cross-sectional alpha signals — all strictly point-in-time.

Conventions
-----------
* Every raw-signal function takes a :class:`~alphaforge.data.PriceData` panel and
  returns a ``DataFrame`` indexed by date with tickers as columns. The value in
  row ``t`` uses **only** information available up to and including ``t`` — every
  window is a trailing rolling window and there are no negative shifts. The
  no-lookahead unit test enforces this property mechanically.
* Each signal is *oriented* so that a **higher score predicts a higher forward
  return** (i.e. you go long the top of the cross-section). The orientation
  (e.g. the leading minus sign for reversal / low-vol factors) is baked into the
  function and noted in its docstring.

The ~10 implemented factors deliberately include several known to be correlated
(size vs. illiquidity; low-vol vs. idiosyncratic-vol). Reporting them together is
intentional — it is part of the multiple-testing honesty discussed in the README.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd

from .config import Config
from .data import PriceData, daily_returns

# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------
def market_return(returns: pd.DataFrame) -> pd.Series:
    """Equal-weight cross-sectional market return (a PIT market proxy)."""
    return returns.mean(axis=1)


def _dollar_volume(data: PriceData) -> pd.DataFrame:
    return data.close * data.volume


def _safe_div(num: pd.DataFrame, den: pd.DataFrame) -> pd.DataFrame:
    out = num / den.replace(0.0, np.nan)
    return out.replace([np.inf, -np.inf], np.nan)


# ---------------------------------------------------------------------------
# Signals (each returns oriented raw scores; higher == predicted higher return)
# ---------------------------------------------------------------------------
def momentum_12_1(data: PriceData) -> pd.DataFrame:
    """12-1 momentum: cumulative return from t-252 to t-21 (skip last month)."""
    close = data.close
    return close.shift(21) / close.shift(252) - 1.0


def reversal_1m(data: PriceData) -> pd.DataFrame:
    """Short-term (1-month) reversal: negative of the trailing 21-day return."""
    close = data.close
    return -(close / close.shift(21) - 1.0)


def low_volatility(data: PriceData) -> pd.DataFrame:
    """Low-volatility: negative of trailing 60-day return volatility."""
    rets = daily_returns(data.close)
    return -rets.rolling(60, min_periods=40).std()


def idiosyncratic_vol(data: PriceData) -> pd.DataFrame:
    """Idiosyncratic vol: negative residual vol vs. the market over 60 days.

    Residual std of a single-factor (market) regression is computed without any
    explicit loop as ``std_x * sqrt(1 - corr(x, mkt)^2)``.
    """
    rets = daily_returns(data.close)
    mkt = market_return(rets)
    win = 60
    std_x = rets.rolling(win, min_periods=40).std()
    corr = rets.rolling(win, min_periods=40).corr(mkt)
    resid = std_x * np.sqrt((1.0 - corr**2).clip(lower=0.0))
    return -resid


def amihud_illiquidity(data: PriceData) -> pd.DataFrame:
    """Amihud illiquidity: trailing-21d mean of |return| / dollar volume.

    Higher illiquidity -> higher expected return (illiquidity premium), so the
    raw measure is used with a positive sign.
    """
    rets = daily_returns(data.close)
    dvol = _dollar_volume(data)
    illiq = _safe_div(rets.abs(), dvol)
    return illiq.rolling(21, min_periods=15).mean()


def relative_turnover(data: PriceData) -> pd.DataFrame:
    """Relative-turnover / abnormal-volume proxy.

    True share turnover needs shares outstanding (not reliably point-in-time on
    free data). We proxy the high-attention-low-return effect with the log ratio
    of recent (21d) to long-run (252d) average volume, oriented negative.
    """
    vol = data.volume
    recent = vol.rolling(21, min_periods=15).mean()
    longrun = vol.rolling(252, min_periods=120).mean()
    ratio = _safe_div(recent, longrun).where(lambda x: x > 0)
    return -np.log(ratio)


def high_52w(data: PriceData) -> pd.DataFrame:
    """52-week-high proximity: close divided by the trailing 252-day high."""
    high = data.high
    rolling_high = high.rolling(252, min_periods=120).max()
    return _safe_div(data.close, rolling_high)


def max_reversal(data: PriceData) -> pd.DataFrame:
    """MAX effect: negative of the maximum daily return over the past 21 days."""
    rets = daily_returns(data.close)
    return -rets.rolling(21, min_periods=15).max()


def downside_beta(data: PriceData) -> pd.DataFrame:
    """Downside beta vs. the market on down-market days (252-day window).

    Vectorised: with ``d`` the down-market indicator (market return < 0), all of
    n, sum(x), sum(m), sum(xm), sum(m^2) are rolling sums, from which the
    conditional covariance / variance (and hence beta) follow. Higher downside
    beta carries a risk premium, so the sign is positive.
    """
    rets = daily_returns(data.close)
    mkt = market_return(rets)
    win = 252
    minp = 120

    down = (mkt < 0).astype(float)
    m_d = mkt * down
    mm_d = mkt * mkt * down

    n = down.rolling(win, min_periods=minp).sum()
    sm = m_d.rolling(win, min_periods=minp).sum()
    smm = mm_d.rolling(win, min_periods=minp).sum()

    # Stock-dependent terms: mask returns to down days, then rolling-sum per column.
    x_d = rets.mul(down, axis=0)
    xm_d = rets.mul(m_d, axis=0)
    sx = x_d.rolling(win, min_periods=minp).sum()
    sxm = xm_d.rolling(win, min_periods=minp).sum()

    n_safe = n.replace(0.0, np.nan)
    cov = sxm.div(n_safe, axis=0) - sx.div(n_safe, axis=0).mul(sm / n_safe, axis=0)
    var = (smm / n_safe) - (sm / n_safe) ** 2
    var = var.replace(0.0, np.nan)
    beta = cov.div(var, axis=0)
    return beta


def size_proxy(data: PriceData) -> pd.DataFrame:
    """Size factor (small-minus-big), proxied by trailing dollar volume.

    Free data lacks point-in-time shares outstanding, so true market cap is not
    available. We proxy size with log trailing-21d average dollar volume and
    orient it negative (small/low-turnover names earn the size premium). This is
    intentionally correlated with the illiquidity factor — see README.
    """
    dvol = _dollar_volume(data)
    avg = dvol.rolling(21, min_periods=15).mean().where(lambda x: x > 0)
    return -np.log(avg)


# Registry: name -> (function, human description). Order is the canonical order.
SignalFn = Callable[[PriceData], pd.DataFrame]

SIGNALS: dict[str, tuple[SignalFn, str]] = {
    "momentum_12_1": (momentum_12_1, "12-1 month price momentum"),
    "reversal_1m": (reversal_1m, "1-month short-term reversal (negated)"),
    "low_volatility": (low_volatility, "Low trailing 60d volatility (negated vol)"),
    "idiosyncratic_vol": (idiosyncratic_vol, "Low idiosyncratic vol vs market (negated)"),
    "amihud_illiquidity": (amihud_illiquidity, "Amihud illiquidity premium"),
    "relative_turnover": (relative_turnover, "Low relative turnover / abnormal volume (negated)"),
    "high_52w": (high_52w, "52-week-high proximity"),
    "max_reversal": (max_reversal, "MAX daily-return reversal (negated)"),
    "downside_beta": (downside_beta, "Downside beta risk premium"),
    "size_proxy": (size_proxy, "Small size proxy via dollar volume (negated)"),
}


# ---------------------------------------------------------------------------
# Cross-sectional preprocessing
# ---------------------------------------------------------------------------
def winsorize_cross_section(df: pd.DataFrame, q: float) -> pd.DataFrame:
    """Clip each row (date) to its [q, 1-q] cross-sectional quantiles."""
    if q <= 0:
        return df
    lo = df.quantile(q, axis=1)
    hi = df.quantile(1.0 - q, axis=1)
    return df.clip(lower=lo, upper=hi, axis=0)


def zscore_cross_section(df: pd.DataFrame) -> pd.DataFrame:
    """Standardise each row to mean 0 / std 1 (this also demeans cross-sectionally)."""
    mu = df.mean(axis=1)
    sd = df.std(axis=1).replace(0.0, np.nan)
    return df.sub(mu, axis=0).div(sd, axis=0)


def rank_cross_section(df: pd.DataFrame) -> pd.DataFrame:
    """Map each row to centred uniform ranks in [-0.5, 0.5]."""
    ranks = df.rank(axis=1, pct=True)
    return ranks - 0.5


def neutralize_groups(df: pd.DataFrame, groups: pd.Series) -> pd.DataFrame:
    """Sector-neutralise: subtract the per-date group mean (groups: ticker->label)."""
    common = [c for c in df.columns if c in groups.index]
    sub = df[common]
    labels = groups.loc[common]
    out = sub.copy()
    for label in labels.unique():
        cols = labels.index[labels == label]
        out[cols] = sub[cols].sub(sub[cols].mean(axis=1), axis=0)
    return out


def preprocess_signal(
    raw: pd.DataFrame,
    *,
    winsor_q: float = 0.01,
    method: str = "zscore",
    groups: pd.Series | None = None,
) -> pd.DataFrame:
    """Winsorise -> standardise (-> optional sector neutralise) each cross-section."""
    out = winsorize_cross_section(raw, winsor_q)
    if method == "rank":
        out = rank_cross_section(out)
    elif method == "zscore":
        out = zscore_cross_section(out)
    else:
        raise ValueError(f"Unknown standardize method: {method!r}")
    if groups is not None:
        out = neutralize_groups(out, groups)
    return out


def compute_raw_signals(data: PriceData) -> dict[str, pd.DataFrame]:
    """Compute every registered raw signal (oriented, un-standardised)."""
    return {name: fn(data) for name, (fn, _desc) in SIGNALS.items()}


def compute_signals(
    data: PriceData,
    config: Config,
    *,
    groups: pd.Series | None = None,
) -> dict[str, pd.DataFrame]:
    """Compute all signals and apply the configured cross-sectional preprocessing."""
    pre = config.preprocessing
    winsor_q = float(pre.get("winsorize_quantile", 0.01))
    method = str(pre.get("standardize", "zscore"))
    raw = compute_raw_signals(data)
    return {
        name: preprocess_signal(df, winsor_q=winsor_q, method=method, groups=groups)
        for name, df in raw.items()
    }
