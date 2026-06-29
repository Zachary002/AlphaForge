"""Configuration loading and a typed view over ``config.yaml``.

The whole pipeline reads its parameters from a single YAML file so that a run is
fully reproducible from ``config.yaml`` + the pinned ``requirements.txt``.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


def project_root() -> Path:
    """Return the repository root (two levels above this file's package)."""
    return Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Config:
    """A thin, typed accessor over the raw YAML mapping.

    Unknown keys are preserved in ``raw`` so the object stays forward-compatible.
    """

    raw: dict[str, Any] = field(default_factory=dict)

    # --- convenience accessors -------------------------------------------------
    @property
    def seed(self) -> int:
        return int(self.raw.get("seed", 42))

    @property
    def universe(self) -> dict[str, Any]:
        return self.raw.get("universe", {})

    @property
    def dates(self) -> dict[str, Any]:
        return self.raw.get("dates", {})

    @property
    def data(self) -> dict[str, Any]:
        return self.raw.get("data", {})

    @property
    def backtest(self) -> dict[str, Any]:
        return self.raw.get("backtest", {})

    @property
    def ic(self) -> dict[str, Any]:
        return self.raw.get("ic", {})

    @property
    def combine(self) -> dict[str, Any]:
        return self.raw.get("combine", {})

    @property
    def preprocessing(self) -> dict[str, Any]:
        return self.raw.get("preprocessing", {})

    def raw_dir(self) -> Path:
        return project_root() / self.data.get("raw_dir", "data/raw")

    def processed_dir(self) -> Path:
        return project_root() / self.data.get("processed_dir", "data/processed")


def load_config(path: str | os.PathLike[str] | None = None) -> Config:
    """Load ``config.yaml`` (or an explicit path) into a :class:`Config`."""
    if path is None:
        path = project_root() / "config.yaml"
    with open(path, "r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    return Config(raw=raw)
