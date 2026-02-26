from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable, Optional

import numpy as np
import pandas as pd


DEFAULT_NULL_LIKE = {
    "-", "", "null", "none", "nan", "NaN", "None",
    "0", "0.0", "0.00",
}


def _strip_outer_quotes(s: str) -> str:
    s = s.strip()
    # уберём лишние внешние кавычки типа """C:\...\x.exe"""
    if len(s) >= 2 and ((s[0] == s[-1] == '"') or (s[0] == s[-1] == "'")):
        return s[1:-1].strip()
    return s


@dataclass(frozen=True)
class NormalizeConfig:
    null_like: set[str] = field(default_factory=lambda: set(DEFAULT_NULL_LIKE))
    drop_all_null_columns: bool = True
    drop_duplicates: bool = True
    normalize_column_names: bool = True


def normalize_column_names(cols: Iterable[str]) -> list[str]:
    out = []
    for c in cols:
        c2 = c.strip()
        c2 = re.sub(r"\s+", "_", c2)
        out.append(c2)
    return out


def normalize_nulls(df: pd.DataFrame, cfg: NormalizeConfig) -> pd.DataFrame:
    """
    Converts null-like tokens to NaN in object columns.
    Keeps numeric columns as-is (we convert numerics later).
    """
    df = df.copy()

    # optionally normalize column names
    if cfg.normalize_column_names:
        df.columns = normalize_column_names(df.columns)

    for col in df.columns:
        # treat everything as string-like, because we read with dtype=str in ingest
        s = df[col].astype("string")

        # strip whitespace
        s = s.map(lambda x: x.strip() if x is not pd.NA else x)

        # convert null-like
        s = s.map(lambda x: pd.NA if (x is pd.NA or str(x).strip() in cfg.null_like) else x)

        # strip outer quotes for certain columns (safe for all)
        s = s.map(lambda x: _strip_outer_quotes(str(x)) if x is not pd.NA else x)

        df[col] = s

    if cfg.drop_all_null_columns:
        df = df.dropna(axis=1, how="all")

    if cfg.drop_duplicates:
        df = df.drop_duplicates()
    df = drop_unnamed_columns(df)
    return df


def coerce_numeric_columns(df: pd.DataFrame, columns: Iterable[str]) -> pd.DataFrame:
    """
    Convert specific columns to numeric if possible.
    Non-convertible -> NaN.
    """
    df = df.copy()
    for col in columns:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def sanitize_event_id(df: pd.DataFrame, event_id_col: str = "EventID") -> pd.DataFrame:
    """
    LMD часто хранит EventID как "1.0" / "3.0". Приводим к Int64.
    """
    df = df.copy()
    if event_id_col in df.columns:
        x = pd.to_numeric(df[event_id_col], errors="coerce")
        df[event_id_col] = x.round().astype("Int64")
    return df

def drop_unnamed_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    unnamed = [c for c in df.columns if c.lower().startswith("unnamed")]
    if unnamed:
        df = df.drop(columns=unnamed, errors="ignore")
    return df
