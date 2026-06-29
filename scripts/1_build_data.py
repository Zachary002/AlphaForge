#!/usr/bin/env python
"""Step 1 — download & cache the price universe, then verify the cache.

Usage:
    python scripts/1_build_data.py [--force]
"""

from __future__ import annotations

import argparse

import _bootstrap  # noqa: F401  (adds src/ to path)

_bootstrap.setup_logging()

from alphaforge.config import load_config  # noqa: E402
from alphaforge.data import build_price_data, daily_returns  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Build/refresh the cached price panel")
    parser.add_argument("--force", action="store_true", help="force re-download")
    parser.add_argument("--config", default=None, help="path to config.yaml")
    args = parser.parse_args()

    config = load_config(args.config)
    data = build_price_data(config, force_refresh=args.force or None)

    rets = daily_returns(data.close)
    print("\n=== AlphaForge data summary ===")
    print(f"tickers           : {len(data.tickers)}")
    print(f"date range        : {data.dates.min().date()} -> {data.dates.max().date()}")
    print(f"trading days      : {len(data.dates)}")
    print(f"close NaN frac     : {data.close.isna().mean().mean():.3f}")
    print(f"mean daily ret     : {rets.stack().mean():.5f}")
    print(f"cache directory   : {config.raw_dir()}")
    print("first 8 tickers   :", ", ".join(data.tickers[:8]))

    # Persist a processed returns panel for convenience / inspection.
    proc = config.processed_dir()
    proc.mkdir(parents=True, exist_ok=True)
    rets.to_parquet(proc / "daily_returns.parquet")
    print(f"wrote             : {proc / 'daily_returns.parquet'}")


if __name__ == "__main__":
    main()
