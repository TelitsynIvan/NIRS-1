from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Tuple

import pandas as pd

from .normalize import NormalizeConfig, normalize_nulls, sanitize_event_id
from .timestamps import TimestampConfig, parse_timestamps
from .encode import EncodeConfig, MixedEncoder


@dataclass
class PreprocessPipelineConfig:
    normalize: NormalizeConfig = field(default_factory=NormalizeConfig)
    timestamps: TimestampConfig = field(default_factory=TimestampConfig)
    encode: EncodeConfig = field(default_factory=lambda: EncodeConfig(label_col="Label"))
    require_process_guid: bool = False


class PreprocessPipeline:
    def __init__(self, cfg: PreprocessPipelineConfig):
        self.cfg = cfg
        self.encoder = MixedEncoder(cfg.encode)

    def fit_transform(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
        df2 = normalize_nulls(df, self.cfg.normalize)
        df2 = sanitize_event_id(df2, "EventID")
        df2 = parse_timestamps(df2, self.cfg.timestamps)

        if self.cfg.require_process_guid and "ProcessGuid" in df2.columns:
            df2 = df2.dropna(subset=["ProcessGuid"])

        X, meta = self.encoder.fit_transform(df2)
        return X, meta

    def transform(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
        df2 = normalize_nulls(df, self.cfg.normalize)
        df2 = sanitize_event_id(df2, "EventID")
        df2 = parse_timestamps(df2, self.cfg.timestamps)

        if self.cfg.require_process_guid and "ProcessGuid" in df2.columns:
            df2 = df2.dropna(subset=["ProcessGuid"])

        X, meta = self.encoder.transform(df2)
        return X, meta
