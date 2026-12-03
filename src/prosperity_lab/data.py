"""Loaders for the Prosperity 3 historical data files.

Expected layout::

    data/round4/prices_round_4_day_1.csv        (semicolon separated)
    data/round4/trades_round_4_day_1.csv        (semicolon separated)
    data/round4/observations_round_4_day_1.csv  (comma separated)
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import pandas as pd

__all__ = ["load_prices", "load_trades", "load_observations", "mid_prices", "DEFAULT_DATA_DIR"]

DEFAULT_DATA_DIR = Path(__file__).resolve().parents[2] / "data"


def _files(data_dir, kind: str, round_: int, days: Iterable[int]) -> list[tuple[int, Path]]:
    base = Path(data_dir) / f"round{round_}"
    out = []
    for d in days:
        f = base / f"{kind}_round_{round_}_day_{d}.csv"
        if not f.exists():
            raise FileNotFoundError(f)
        out.append((d, f))
    return out


def load_prices(data_dir=DEFAULT_DATA_DIR, round_: int = 4, days: Iterable[int] = (1, 2, 3)) -> pd.DataFrame:
    """Order-book snapshots: one row per (day, timestamp, product)."""
    frames = [pd.read_csv(f, sep=";") for _, f in _files(data_dir, "prices", round_, days)]
    df = pd.concat(frames, ignore_index=True)
    return df.sort_values(["day", "timestamp", "product"], ignore_index=True)


def load_trades(data_dir=DEFAULT_DATA_DIR, round_: int = 4, days: Iterable[int] = (1, 2, 3)) -> pd.DataFrame:
    """Market trades; a ``day`` column is added."""
    frames = []
    for d, f in _files(data_dir, "trades", round_, days):
        t = pd.read_csv(f, sep=";")
        t.insert(0, "day", d)
        frames.append(t)
    return pd.concat(frames, ignore_index=True)


def load_observations(data_dir=DEFAULT_DATA_DIR, round_: int = 4, days: Iterable[int] = (1, 2, 3)) -> pd.DataFrame:
    """Conversion observations (foreign MACARONS market, sugar, sunlight)."""
    frames = []
    for d, f in _files(data_dir, "observations", round_, days):
        o = pd.read_csv(f)
        o.insert(0, "day", d)
        frames.append(o)
    return pd.concat(frames, ignore_index=True)


def mid_prices(prices: pd.DataFrame) -> pd.DataFrame:
    """Wide table of mid prices, index (day, timestamp), one column per product."""
    return prices.pivot_table(index=["day", "timestamp"], columns="product", values="mid_price")
