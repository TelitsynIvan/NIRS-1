from __future__ import annotations

from pathlib import Path
import joblib
import pandas as pd

from src.ingest.load_csv import read_csv_any
from src.preprocess.pipeline import PreprocessPipeline, PreprocessPipelineConfig
from src.preprocess.labels import clean_label_column


def main():
    project_root = Path(__file__).resolve().parents[2]
    raw_path = project_root / "data" / "raw" / "LMD-2023 [2.3M Elements - EoRS]checked.csv"
    out_dir = project_root / "data" / "processed"
    art_dir = project_root / "artifacts"

    out_dir.mkdir(parents=True, exist_ok=True)
    art_dir.mkdir(parents=True, exist_ok=True)

    print("Reading:", raw_path)
    df = read_csv_any(raw_path, bad_lines="skip")
    print("Loaded rows:", len(df), "cols:", df.shape[1])

    pipe = PreprocessPipeline(PreprocessPipelineConfig())

    X, meta = pipe.fit_transform(df)

    meta = clean_label_column(meta, label_col="Label", allowed={1, 2})

    # Сохраняем
    x_path = out_dir / "X.parquet"
    meta_path = out_dir / "meta.parquet"
    X.to_parquet(x_path, index=False)
    meta.to_parquet(meta_path, index=False)

    joblib.dump(pipe, art_dir / "preprocess_pipeline.joblib")

    # Статистика
    ts_ok = float(meta["ts_utc"].notna().mean()) if "ts_utc" in meta.columns else 0.0
    print("Saved:", x_path, meta_path)
    print("X shape:", X.shape)
    print("meta shape:", meta.shape)
    print("ts_utc notna ratio:", round(ts_ok, 4))

    if "Label" in meta.columns:
        print("Label value_counts:")
        print(meta["Label"].value_counts(dropna=False).head(10))


if __name__ == "__main__":
    main()
