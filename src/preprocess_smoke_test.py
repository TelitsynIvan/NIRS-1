import pandas as pd

from ingest.load_csv import read_csv_any
from preprocess import PreprocessPipeline, PreprocessPipelineConfig

from pathlib import Path
import os

print("CWD:", os.getcwd())
print("Exists data/raw/sample.csv:", Path("data/raw/sample.csv").exists())
print("Exists ../data/raw/sample.csv:", Path("../data/raw/LMD-2023 [2.3M Elements][Labelled]checked.csv").exists())

df = read_csv_any("../data/raw/LMD-2023 [2.3M Elements][Labelled]checked.csv", bad_lines="warn")
pipe = PreprocessPipeline(PreprocessPipelineConfig())
X, meta = pipe.fit_transform(df)

print("Loaded rows:", len(df))
print("Loaded cols:", df.shape[1])
print("X shape:", X.shape)
print("meta cols:", list(meta.columns))
print(X.head(3))
print(meta.head(3))
