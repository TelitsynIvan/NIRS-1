from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

from src.ingest.load_csv import read_csv_any
from src.preprocess.pipeline import PreprocessPipeline, PreprocessPipelineConfig


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def load_any(path: Path, bad_lines: str = "skip") -> pd.DataFrame:
    """
    Supports .csv and .parquet.
    """
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    return read_csv_any(path, bad_lines=bad_lines)


def ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return {
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }


def fit_preprocess_on_normal(
    normal_df: pd.DataFrame,
    *,
    label_col: str = "Label",
) -> tuple[PreprocessPipeline, pd.DataFrame, pd.DataFrame]:
    """
    Fit preprocess pipeline on Normal only (benign).
    Returns: pipeline, X_normal, meta_normal
    """
    cfg = PreprocessPipelineConfig()
    # на Normal label может быть nan; нам важно НЕ включать Label в X
    cfg.encode.label_col = label_col

    pipe = PreprocessPipeline(cfg)
    Xn, meta_n = pipe.fit_transform(normal_df)
    return pipe, Xn, meta_n


def transform_with_pipe(
    pipe: PreprocessPipeline,
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    X, meta = pipe.transform(df)
    return X, meta


def run_lof(
    X_train: np.ndarray,
    X_test: np.ndarray,
    *,
    n_neighbors: int,
    contamination: float,
) -> tuple[np.ndarray, np.ndarray, LocalOutlierFactor]:
    """
    Returns (pred, score, model)
    pred: 1 if anomaly else 0
    score: higher => more anomalous
    """
    model = LocalOutlierFactor(
        n_neighbors=n_neighbors,
        contamination=contamination,
        novelty=True,
        algorithm="auto",
    )
    model.fit(X_train)
    pred = (model.predict(X_test) == -1).astype(int)
    score = -model.decision_function(X_test)
    return pred, score, model


def run_isolation_forest(
    X_train: np.ndarray,
    X_test: np.ndarray,
    *,
    contamination: float,
    n_estimators: int,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray, IsolationForest]:
    model = IsolationForest(
        n_estimators=n_estimators,
        contamination=contamination,
        random_state=random_state,
        n_jobs=-1,
    )
    model.fit(X_train)
    pred = (model.predict(X_test) == -1).astype(int)
    # score_samples: higher => more normal; инвертируем
    score = -model.score_samples(X_test)
    return pred, score, model


def run_one_class_svm(
    X_train: np.ndarray,
    X_test: np.ndarray,
    *,
    nu: float,
    gamma: str,
    kernel: str = "rbf",
) -> tuple[np.ndarray, np.ndarray, OneClassSVM]:
    model = OneClassSVM(kernel=kernel, nu=nu, gamma=gamma)
    model.fit(X_train)
    pred = (model.predict(X_test) == -1).astype(int)
    # decision_function: higher => more normal; инвертируем
    score = -model.decision_function(X_test)
    return pred, score, model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--normal", required=True, help="Path to Normal CSV/Parquet")
    ap.add_argument("--eors", required=True, help="Path to EoRS CSV/Parquet")
    ap.add_argument("--eoht", required=True, help="Path to EoHT CSV/Parquet")

    ap.add_argument("--out_dir", default="artifacts", help="Artifacts output dir (relative to project root if not absolute)")
    ap.add_argument("--bad_lines", default="skip", choices=["skip", "warn"], help="CSV bad lines handling")

    ap.add_argument("--use_pca", action="store_true", help="Enable PCA")
    ap.add_argument("--pca_components", type=int, default=20, help="PCA components (if enabled)")

    ap.add_argument("--models", default="lof,if,ocsvm", help="Comma-separated: lof,if,ocsvm")
    ap.add_argument("--lof_neighbors", type=int, default=5)
    ap.add_argument("--lof_contamination", type=float, default=0.4)

    ap.add_argument("--if_estimators", type=int, default=300)
    ap.add_argument("--if_contamination", type=float, default=0.3)

    ap.add_argument("--ocsvm_nu", type=float, default=0.1)
    ap.add_argument("--ocsvm_gamma", default="auto")

    ap.add_argument("--top_k", type=int, default=10000, help="How many top alerts to save per model")

    args = ap.parse_args()

    root = project_root()

    normal_path = Path(args.normal)
    eors_path = Path(args.eors)
    eoht_path = Path(args.eoht)

    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = root / out_dir
    ensure_dir(out_dir)

    print("Loading Normal:", normal_path)
    df_normal = load_any(normal_path, bad_lines=args.bad_lines)
    print("Normal rows:", len(df_normal), "cols:", df_normal.shape[1])

    print("Loading EoRS:", eors_path)
    df_eors = load_any(eors_path, bad_lines=args.bad_lines)
    print("EoRS rows:", len(df_eors), "cols:", df_eors.shape[1])

    print("Loading EoHT:", eoht_path)
    df_eoht = load_any(eoht_path, bad_lines=args.bad_lines)
    print("EoHT rows:", len(df_eoht), "cols:", df_eoht.shape[1])

    # 1) Fit preprocess ONLY on Normal
    pipe, Xn_df, meta_n = fit_preprocess_on_normal(df_normal, label_col="Label")

    # 2) Transform attacks with the SAME pipeline
    Xe_df, meta_e = transform_with_pipe(pipe, df_eors)
    Xh_df, meta_h = transform_with_pipe(pipe, df_eoht)

    # 3) Build train/test matrices
    X_train = Xn_df.to_numpy(dtype=float)

    X_test_df = pd.concat([Xn_df, Xe_df, Xh_df], ignore_index=True)
    meta_test = pd.concat([meta_n, meta_e, meta_h], ignore_index=True)

    X_test = X_test_df.to_numpy(dtype=float)

    # y_true: 0 for Normal, 1 for (EoRS/EoHT)
    y_true = np.concatenate([
        np.zeros(len(Xn_df), dtype=int),
        np.ones(len(Xe_df), dtype=int),
        np.ones(len(Xh_df), dtype=int),
    ])

    print("Train (benign) shape:", X_train.shape)
    print("Test shape:", X_test.shape, "malicious ratio:", y_true.mean().round(4))

    # 4) Scale
    scaler = StandardScaler(with_mean=True, with_std=True)
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    # 5) PCA (optional)
    pca = None
    if args.use_pca:
        n_comp = int(min(args.pca_components, X_train_s.shape[1]))
        pca = PCA(n_components=n_comp, random_state=42)
        X_train_s = pca.fit_transform(X_train_s)
        X_test_s = pca.transform(X_test_s)
        print("PCA enabled. Components:", n_comp)

    # Save preprocess/scaler/pca
    joblib.dump(pipe, out_dir / "preprocess_pipeline.joblib")
    joblib.dump(scaler, out_dir / "scaler.joblib")
    if pca is not None:
        joblib.dump(pca, out_dir / "pca.joblib")

    chosen = {m.strip().lower() for m in args.models.split(",") if m.strip()}
    all_reports = {}

    # Helper to save top alerts
    def save_top(model_name: str, score: np.ndarray, pred: np.ndarray):
        out = meta_test.copy()
        out["anomaly_score"] = score
        out["y_true_malicious"] = y_true
        out["y_pred_anomaly"] = pred
        top = out.sort_values("anomaly_score", ascending=False).head(args.top_k)
        top.to_csv(out_dir / f"top_alerts_{model_name}.csv", index=False)

    # 6) Train + evaluate models
    if "lof" in chosen:
        pred, score, model = run_lof(
            X_train_s, X_test_s,
            n_neighbors=args.lof_neighbors,
            contamination=args.lof_contamination,
        )
        rep = metrics(y_true, pred)
        all_reports["lof"] = {
            "params": {"n_neighbors": args.lof_neighbors, "contamination": args.lof_contamination},
            **rep,
        }
        joblib.dump(model, out_dir / "lof.joblib")
        save_top("lof", score, pred)
        print("LOF:", json.dumps(all_reports["lof"], indent=2))

    if "if" in chosen or "isolationforest" in chosen:
        pred, score, model = run_isolation_forest(
            X_train_s, X_test_s,
            contamination=args.if_contamination,
            n_estimators=args.if_estimators,
        )
        rep = metrics(y_true, pred)
        all_reports["isolation_forest"] = {
            "params": {"n_estimators": args.if_estimators, "contamination": args.if_contamination},
            **rep,
        }
        joblib.dump(model, out_dir / "isolation_forest.joblib")
        save_top("isolation_forest", score, pred)
        print("IsolationForest:", json.dumps(all_reports["isolation_forest"], indent=2))

    if "ocsvm" in chosen or "oneclasssvm" in chosen:
        pred, score, model = run_one_class_svm(
            X_train_s, X_test_s,
            nu=args.ocsvm_nu,
            gamma=args.ocsvm_gamma,
        )
        rep = metrics(y_true, pred)
        all_reports["one_class_svm"] = {
            "params": {"nu": args.ocsvm_nu, "gamma": args.ocsvm_gamma},
            **rep,
        }
        joblib.dump(model, out_dir / "one_class_svm.joblib")
        save_top("one_class_svm", score, pred)
        print("OneClassSVM:", json.dumps(all_reports["one_class_svm"], indent=2))

    # 7) Save metrics summary
    summary = {
        "train_rows_benign": int(X_train.shape[0]),
        "test_rows_total": int(X_test.shape[0]),
        "test_malicious_ratio": float(y_true.mean()),
        "n_features": int(X_train.shape[1]),
        "scaled_dim": int(X_train_s.shape[1]),
        "use_pca": bool(args.use_pca),
        "pca_components": int(pca.n_components_) if pca is not None else None,
        "reports": all_reports,
        "paths": {
            "normal": str(normal_path),
            "eors": str(eors_path),
            "eoht": str(eoht_path),
        },
    }
    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Saved:", out_dir / "metrics.json")
    print("Artifacts dir:", out_dir)


if __name__ == "__main__":
    main()