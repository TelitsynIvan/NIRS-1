from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Optional, Tuple

import pandas as pd


@dataclass
class EncodeConfig:
    low_cardinality_threshold: int = 21
    label_col: Optional[str] = None
    # какие колонки НЕ включать в ML-матрицу (их оставим в meta)
    drop_for_ml: Tuple[str, ...] = (
        "Name", "Guid", "EventRecordID", "Correlation",
        "Execution_ProcessID", "ThreadID", "Channel", "Computer", "UserID",
        "ProcessGuid", "ParentProcessGuid", "ProcessId", "ParentProcessId",
        "UtcTime", "SystemTime", "ID",
        "ts_utc",  # timestamp оставим в meta
    )


class MixedEncoder:
    """
    Encodes dataframe columns into numeric features:
    - numeric -> fillna(-1)
    - object low-cardinality -> label encoding (unknown/null -> -1)
    - object high-cardinality -> string length (null -> -1)
    """
    def __init__(self, cfg: EncodeConfig):
        self.cfg = cfg
        self.label_maps: Dict[str, Dict[str, int]] = {}
        self.feature_cols: Optional[list[str]] = None

    def fit_transform(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
        df = df.copy()

        meta_cols = self._select_meta_cols(df)
        meta = df[meta_cols].copy()

        feat = df.drop(columns=[c for c in self.cfg.drop_for_ml if c in df.columns], errors="ignore")

        # Keep label out of encoding (optional)
        if self.cfg.label_col and self.cfg.label_col in feat.columns:
            label = feat[self.cfg.label_col]
            feat = feat.drop(columns=[self.cfg.label_col])
        else:
            label = None

        # Fit + transform
        feat_num = self._encode_fit(feat)

        if label is not None:
            meta[self.cfg.label_col] = label

        self.feature_cols = list(feat_num.columns)
        return feat_num, meta

    def transform(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
        if self.feature_cols is None:
            raise RuntimeError("Call fit_transform before transform")

        df = df.copy()
        meta_cols = self._select_meta_cols(df)
        meta = df[meta_cols].copy()

        feat = df.drop(columns=[c for c in self.cfg.drop_for_ml if c in df.columns], errors="ignore")

        label = None
        if self.cfg.label_col and self.cfg.label_col in feat.columns:
            label = feat[self.cfg.label_col]
            feat = feat.drop(columns=[self.cfg.label_col])

        feat_num = self._encode_apply(feat)

        # ensure same columns
        for c in self.feature_cols:
            if c not in feat_num.columns:
                feat_num[c] = -1
        feat_num = feat_num[self.feature_cols].copy()

        if label is not None:
            meta[self.cfg.label_col] = label

        return feat_num, meta

    def _select_meta_cols(self, df: pd.DataFrame) -> list[str]:
        preferred = [
            "ts_utc", "_ts_source_col", "EventID", "Computer", "User",
            "ProcessGuid", "ParentProcessGuid", "ProcessId", "ParentProcessId",
            "Image", "CommandLine", "ParentImage", "ParentCommandLine",
        ]
        cols = [c for c in preferred if c in df.columns]
        # plus label if exists
        if self.cfg.label_col and self.cfg.label_col in df.columns:
            cols.append(self.cfg.label_col)
        return cols

    def _encode_fit(self, feat: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(index=feat.index)

        for col in feat.columns:
            s = feat[col]

            # try numeric first
            as_num = pd.to_numeric(s, errors="coerce")
            # If many values are numeric -> treat numeric
            if as_num.notna().sum() > 0 and (as_num.notna().sum() / max(len(s), 1) >= 0.80):
                out[col] = as_num.fillna(-1)
                continue

            # categorical / string
            s_str = s.astype("string")
            nunique = s_str.dropna().nunique()

            if nunique < self.cfg.low_cardinality_threshold:
                uniques = sorted([str(x) for x in s_str.dropna().unique()])
                mapping = {v: i for i, v in enumerate(uniques)}
                self.label_maps[col] = mapping
                out[col] = s_str.map(lambda x: mapping.get(str(x), -1) if pd.notna(x) else -1)
            else:
                out[col] = s_str.map(lambda x: len(str(x)) if pd.notna(x) else -1)

        return out

    def _encode_apply(self, feat: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(index=feat.index)

        for col in feat.columns:
            s = feat[col]
            as_num = pd.to_numeric(s, errors="coerce")
            if as_num.notna().sum() > 0 and (as_num.notna().sum() / max(len(s), 1) >= 0.80):
                out[col] = as_num.fillna(-1)
                continue

            s_str = s.astype("string")
            mapping = self.label_maps.get(col)

            if mapping is not None:
                out[col] = s_str.map(lambda x: mapping.get(str(x), -1) if pd.notna(x) else -1)
            else:
                # if unseen column at inference time, fallback to string length
                out[col] = s_str.map(lambda x: len(str(x)) if pd.notna(x) else -1)

        return out
