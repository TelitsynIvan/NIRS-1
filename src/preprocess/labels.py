from __future__ import annotations

import pandas as pd


def clean_label_column(
    meta: pd.DataFrame,
    label_col: str = "Label",
    allowed: set[int] = {1, 2},
) -> pd.DataFrame:
    """
    Cleans label column:
    - keeps only integers in `allowed`
    - everything else -> NaN
    Output column: label_int (pandas Int64)
    """
    meta = meta.copy()
    if label_col not in meta.columns:
        meta["label_int"] = pd.Series([pd.NA] * len(meta), dtype="Int64")
        return meta

    # convert to numeric; timestamps/strings become NaN
    x = pd.to_numeric(meta[label_col], errors="coerce")

    # keep only allowed values
    x = x.where(x.isin(list(allowed)))

    meta["label_int"] = x.astype("Int64")
    return meta