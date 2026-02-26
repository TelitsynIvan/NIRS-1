from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import pandas as pd


@dataclass(frozen=True)
class TimestampConfig:
    system_time_col: str = "SystemTime"
    utc_time_col: str = "UtcTime"
    out_col: str = "ts_utc"


def parse_timestamps(df: pd.DataFrame, cfg: TimestampConfig = TimestampConfig()) -> pd.DataFrame:
    """
    Creates df[cfg.out_col] as pandas Timestamp (UTC).
    Strategy:
    1) Try SystemTime (usually full datetime)
    2) Fallback to UtcTime if it looks like datetime
    """
    df = df.copy()
    ts = None

    if cfg.system_time_col in df.columns:
        ts = pd.to_datetime(df[cfg.system_time_col], errors="coerce", utc=True)

    if ts is None or ts.notna().sum() == 0:
        if cfg.utc_time_col in df.columns:
            ts2 = pd.to_datetime(df[cfg.utc_time_col], errors="coerce", utc=True)
            ts = ts2

    if ts is None:
        ts = pd.Series([pd.NaT] * len(df), index=df.index, dtype="datetime64[ns, UTC]")

    df[cfg.out_col] = ts
    return df
