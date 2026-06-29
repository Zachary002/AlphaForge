"""Data acquisition, caching, and universe construction.

Free data only (yfinance). Everything is cached to ``data/raw`` as parquet so the
rest of the pipeline is deterministic and offline-friendly after a first build.

Survivorship bias warning
--------------------------
The default universe is the *current* S&P 500 membership. Companies that were
dropped from the index (often after poor performance) are absent, which biases
results optimistically. This is documented as a known limitation in the README;
a point-in-time constituent list can be supplied via ``universe.source: custom``.
"""

from __future__ import annotations

import io
import logging
import time
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from .config import Config

logger = logging.getLogger(__name__)

WIKI_SP500_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"


# ---------------------------------------------------------------------------
# Universe construction
# ---------------------------------------------------------------------------
def get_sp500_tickers() -> list[str]:
    """Scrape current S&P 500 tickers from Wikipedia.

    Returns yfinance-compatible symbols (``.`` -> ``-``, e.g. BRK.B -> BRK-B).
    """
    import requests  # local import; only needed for the live path

    headers = {"User-Agent": "Mozilla/5.0 (AlphaForge research)"}
    resp = requests.get(WIKI_SP500_URL, headers=headers, timeout=30)
    resp.raise_for_status()
    tables = pd.read_html(io.StringIO(resp.text))
    symbols = tables[0]["Symbol"].astype(str).str.strip().tolist()
    return [s.replace(".", "-") for s in symbols]


def get_csi300_tickers() -> list[str]:
    """Optional A-share universe via akshare (CSI 300). Not exercised in CI."""
    import akshare as ak  # type: ignore

    df = ak.index_stock_cons_csindex(symbol="000300")
    # akshare returns 6-digit codes; suffix with exchange for yfinance compatibility.
    codes = df["成分券代码"].astype(str).str.zfill(6).tolist()
    out = []
    for c in codes:
        suffix = ".SS" if c.startswith("6") else ".SZ"
        out.append(c + suffix)
    return out


def resolve_universe(config: Config) -> list[str]:
    """Resolve the ticker universe from config, honouring ``max_names``."""
    uni = config.universe
    source = uni.get("source", "sp500")
    if source == "custom":
        tickers = list(uni.get("tickers", []))
        if not tickers:
            raise ValueError("universe.source == 'custom' but universe.tickers is empty")
    elif source == "sp500":
        tickers = get_sp500_tickers()
    elif source == "akshare":
        tickers = get_csi300_tickers()
    else:
        raise ValueError(f"Unknown universe.source: {source!r}")

    tickers = sorted(dict.fromkeys(tickers))  # de-dup, stable order
    max_names = uni.get("max_names")
    if max_names is not None:
        tickers = tickers[: int(max_names)]
    return tickers


# ---------------------------------------------------------------------------
# Download + cache
# ---------------------------------------------------------------------------
@dataclass
class PriceData:
    """Tidy panels of daily data, indexed by date with tickers as columns."""

    close: pd.DataFrame      # adjusted close (split & dividend adjusted)
    open: pd.DataFrame       # adjusted open
    high: pd.DataFrame       # adjusted high
    low: pd.DataFrame        # adjusted low
    volume: pd.DataFrame     # share volume

    @property
    def tickers(self) -> list[str]:
        return list(self.close.columns)

    @property
    def dates(self) -> pd.DatetimeIndex:
        return pd.DatetimeIndex(self.close.index)


def _cache_path(config: Config, field: str) -> Path:
    return config.raw_dir() / f"{field}.parquet"


def _cache_is_fresh(path: Path, max_age_days: float) -> bool:
    if not path.exists():
        return False
    age_days = (time.time() - path.stat().st_mtime) / 86400.0
    return age_days <= max_age_days


def _download_yfinance(tickers: list[str], start: str, end: str | None) -> dict[str, pd.DataFrame]:
    """Download adjusted OHLCV with yfinance and return per-field panels.

    Uses ``auto_adjust=True`` so OHLC are all split/dividend adjusted, which keeps
    return calculations consistent across corporate actions.
    """
    import yfinance as yf

    raw = yf.download(
        tickers,
        start=start,
        end=end,
        auto_adjust=True,
        progress=False,
        group_by="column",
        threads=True,
    )
    if raw.empty:
        raise RuntimeError("yfinance returned no data — check connectivity / tickers")

    fields = {"Open": "open", "High": "high", "Low": "low", "Close": "close", "Volume": "volume"}
    panels: dict[str, pd.DataFrame] = {}
    for yf_field, name in fields.items():
        if isinstance(raw.columns, pd.MultiIndex):
            panel = raw[yf_field].copy()
        else:  # single ticker -> flat columns
            panel = raw[[yf_field]].copy()
            panel.columns = tickers
        panel.index = pd.DatetimeIndex(panel.index)
        panels[name] = panel.sort_index()
    return panels


def build_price_data(config: Config, *, force_refresh: bool | None = None) -> PriceData:
    """Build (or load) the cached :class:`PriceData` panel for the universe.

    The cache is keyed only by field name; a refresh is triggered by config
    ``force_refresh`` or a stale mtime. For PIT reproducibility, downstream code
    must never reach past the cached panel.
    """
    raw_dir = config.raw_dir()
    raw_dir.mkdir(parents=True, exist_ok=True)
    data_cfg = config.data
    if force_refresh is None:
        force_refresh = bool(data_cfg.get("force_refresh", False))
    max_age = float(data_cfg.get("cache_max_age_days", 7))

    fields = ["open", "high", "low", "close", "volume"]
    cached_fresh = all(_cache_is_fresh(_cache_path(config, f), max_age) for f in fields)

    if cached_fresh and not force_refresh:
        logger.info("Loading price panels from cache in %s", raw_dir)
        panels = {f: pd.read_parquet(_cache_path(config, f)) for f in fields}
    else:
        tickers = resolve_universe(config)
        start = config.dates.get("start", "2010-01-01")
        end = config.dates.get("end")
        logger.info("Downloading %d tickers from %s to %s", len(tickers), start, end or "today")
        panels = _download_yfinance(tickers, start, end)
        for f in fields:
            panels[f].to_parquet(_cache_path(config, f))
        logger.info("Cached price panels to %s", raw_dir)

    panels = _clean_panels(panels, min_obs=int(data_cfg.get("min_observations", 0)))
    return PriceData(
        close=panels["close"],
        open=panels["open"],
        high=panels["high"],
        low=panels["low"],
        volume=panels["volume"],
    )


def _clean_panels(panels: dict[str, pd.DataFrame], *, min_obs: int) -> dict[str, pd.DataFrame]:
    """Align columns across fields and drop names with too little history."""
    close = panels["close"]
    valid_counts = close.notna().sum()
    keep = valid_counts[valid_counts >= min_obs].index
    keep = [t for t in close.columns if t in set(keep)]
    return {f: panels[f][keep].sort_index() for f in panels}


def daily_returns(close: pd.DataFrame) -> pd.DataFrame:
    """Simple daily returns from adjusted close."""
    return close.pct_change(fill_method=None)


def forward_returns(close: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """Forward simple return over ``horizon`` trading days: r_{t -> t+h}.

    Computed as ``close.shift(-h) / close - 1`` so the value at row ``t`` is the
    return realised *after* ``t``. This is a future quantity by construction and
    must only ever be used as the *target* in IC/portfolio evaluation — never as
    an input to a signal.
    """
    if horizon < 1:
        raise ValueError("horizon must be >= 1")
    return close.shift(-horizon) / close - 1.0
