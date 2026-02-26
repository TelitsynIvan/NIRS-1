from __future__ import annotations

from pathlib import Path
from typing import Iterable, Optional

import pandas as pd


def read_csv_any(
    path: str | Path,
    *,
    low_memory: bool = True,
    encoding: Optional[str] = None,
    bad_lines: str = "warn",  # "warn" | "skip" (лучше warn на старте)
) -> pd.DataFrame:
    """
    Robust CSV reader for LMD / Sysmon exports that may contain malformed lines.

    Strategy:
    1) Try fast C-engine with safe defaults.
    2) If ParserError -> fallback to python engine + on_bad_lines handling.

    Notes:
    - dtype=str avoids dtype-inference issues on mixed columns.
    - on_bad_lines requires engine="python".
    """
    path = Path(path)

    common_kwargs = dict(
        dtype=str,
        low_memory=low_memory,
        encoding_errors="replace",
        encoding=encoding,
        sep=",",
        quotechar='"',
        escapechar="\\",
    )

    try:
        return pd.read_csv(path, engine="c", **common_kwargs)
    except pd.errors.ParserError:
        # Fallback: python engine can tolerate more weird CSV and can skip/warn bad lines
        return pd.read_csv(path, engine="python", on_bad_lines=bad_lines, **common_kwargs)


def read_many_csv(paths: Iterable[str | Path], *, bad_lines: str = "warn") -> pd.DataFrame:
    frames = [read_csv_any(p, bad_lines=bad_lines) for p in paths]
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)
