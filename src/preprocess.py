import json
from pathlib import Path
from typing import Any
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, RobustScaler


PROCESSED_DIR = Path("data/processed")
SPLIT_SUMMARY_PATH = Path("reports/split_summary.json")
FEATURE_SELECTION_PATH = Path("reports/feature_selection_summary.json")
MODELS_DIR = Path("models")

CORRELATION_THRESHOLD = 0.98

KNOWN_CLASSES = [
    "BENIGN",
    "DoS",
    "DDoS",
    "PortScan",
    "Brute Force",
    "Web Attack",
]
CLASS_TO_ID = {name: idx for idx, name in enumerate(KNOWN_CLASSES)}
ID_TO_CLASS = {idx: name for idx, name in enumerate(KNOWN_CLASSES)}
METADATA_COLS = ["capture_day", "raw_label", "attack_family", "is_attack"]


def get_feature_columns() -> list[str]:
    with SPLIT_SUMMARY_PATH.open("r", encoding="utf-8") as f:
        summary = json.load(f)
    return list(summary["feature_columns"])


def get_selected_feature_columns() -> list[str]:
    if FEATURE_SELECTION_PATH.exists():
        with FEATURE_SELECTION_PATH.open("r", encoding="utf-8") as f:
            summary = json.load(f)
        return list(summary["selected_features"])
    return get_feature_columns()


def load_split(
    split_name: str,
    feature_cols: list[str] | None = None,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, pd.DataFrame]:
    if feature_cols is None:
        feature_cols = get_feature_columns()

    split_path = PROCESSED_DIR / f"{split_name}.parquet"
    df = pd.read_parquet(split_path)

    X = df[feature_cols].copy()
    y_binary = df["is_attack"].to_numpy(dtype=np.int64)
    y_family = df["attack_family"].map(CLASS_TO_ID).fillna(-1).to_numpy(dtype=np.int64)
    metadata = df[METADATA_COLS].copy()
    return X, y_family, y_binary, metadata


def select_non_redundant_features(
    X_train: pd.DataFrame,
    threshold: float = CORRELATION_THRESHOLD,
) -> tuple[list[str], list[dict[str, Any]]]:
    cols = [str(col) for col in X_train.columns]
    corr_arr = X_train[cols].astype(np.float64).corr().abs().to_numpy(dtype=np.float64)
    corr_arr = np.nan_to_num(corr_arr, nan=0.0)

    dropped_indices: set[int] = set()
    dropped_records: list[dict[str, Any]] = []

    for i in range(len(cols)):
        if i in dropped_indices:
            continue
        for j in range(i + 1, len(cols)):
            if j in dropped_indices:
                continue
            val = float(corr_arr[i, j])
            if val > threshold:
                dropped_indices.add(j)
                dropped_records.append(
                    {
                        "dropped_feature": cols[j],
                        "correlated_with": cols[i],
                        "abs_correlation": round(val, 4),
                    }
                )

    selected_features = [cols[idx] for idx in range(len(cols)) if idx not in dropped_indices]
    return selected_features, dropped_records


def _build_selector(selected_features: list[str]) -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[("select", "passthrough", selected_features)],
        remainder="drop",
    )


def build_linear_preprocessor(selected_features: list[str] | None = None) -> Pipeline:
    if selected_features is None:
        selected_features = get_selected_feature_columns()
    return Pipeline(
        steps=[
            ("selector", _build_selector(selected_features)),
            ("imputer", SimpleImputer(strategy="median")),
            ("compress", FunctionTransformer(func=np.arcsinh)),
            ("scaler", RobustScaler()),
        ]
    )


def build_tree_preprocessor(selected_features: list[str] | None = None) -> Pipeline:
    if selected_features is None:
        selected_features = get_selected_feature_columns()
    return Pipeline(
        steps=[
            ("selector", _build_selector(selected_features)),
            ("imputer", SimpleImputer(strategy="median")),
        ]
    )


def build_anomaly_preprocessor(
    scale: bool = False,
    selected_features: list[str] | None = None,
) -> Pipeline:
    if selected_features is None:
        selected_features = get_selected_feature_columns()
    steps: list[tuple[str, Any]] = [
        ("selector", _build_selector(selected_features)),
        ("imputer", SimpleImputer(strategy="median")),
    ]
    if scale:
        steps.append(("compress", FunctionTransformer(func=np.arcsinh)))
        steps.append(("scaler", RobustScaler()))
    return Pipeline(steps=steps)


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    FEATURE_SELECTION_PATH.parent.mkdir(parents=True, exist_ok=True)

    raw_features = get_feature_columns()
    print(f"Loading train and val splits ({len(raw_features)} raw features)...")
    X_train, y_train_fam, y_train_bin, _ = load_split("train", raw_features)
    X_val, y_val_fam, y_val_bin, _ = load_split("val", raw_features)

    print(f"Computing training-only correlation filter (|r| > {CORRELATION_THRESHOLD})...")
    selected_features, dropped_records = select_non_redundant_features(
        X_train,
        threshold=CORRELATION_THRESHOLD,
    )

    selection_summary = {
        "computed_on_split": "train.parquet",
        "correlation_threshold": CORRELATION_THRESHOLD,
        "initial_feature_count": len(raw_features),
        "selected_feature_count": len(selected_features),
        "dropped_feature_count": len(dropped_records),
        "selected_features": selected_features,
        "dropped_features": dropped_records,
    }
    with FEATURE_SELECTION_PATH.open("w", encoding="utf-8") as f:
        json.dump(selection_summary, f, indent=2)

    linear_prep = build_linear_preprocessor(selected_features)
    X_train_lin = np.asarray(linear_prep.fit_transform(X_train), dtype=np.float32)
    X_val_lin = np.asarray(linear_prep.transform(X_val), dtype=np.float32)

    tree_prep = build_tree_preprocessor(selected_features)
    X_train_tree = np.asarray(tree_prep.fit_transform(X_train), dtype=np.float32)
    X_val_tree = np.asarray(tree_prep.transform(X_val), dtype=np.float32)

    expected_cols = len(selected_features)
    assert X_train_lin.shape == (len(X_train), expected_cols)
    assert X_val_lin.shape == (len(X_val), expected_cols)
    assert X_train_tree.shape == (len(X_train), expected_cols)
    assert X_val_tree.shape == (len(X_val), expected_cols)
    assert np.isfinite(X_train_lin).all()
    assert np.isfinite(X_val_lin).all()
    assert np.isfinite(X_train_tree).all()
    assert np.isfinite(X_val_tree).all()
    assert (y_train_fam >= 0).all()
    assert (y_val_fam >= 0).all()

    linear_path = MODELS_DIR / "linear_preprocessor.joblib"
    tree_path = MODELS_DIR / "tree_preprocessor.joblib"
    joblib.dump(linear_prep, linear_path)
    joblib.dump(tree_prep, tree_path)

    print(
        f"Dropped {len(dropped_records)} redundant features (> {CORRELATION_THRESHOLD} correlation); "
        f"kept {expected_cols} features."
    )
    print(f"Train shape: {X_train_lin.shape} | Known attack ratio: {float(np.mean(y_train_bin)):.4f}")
    print(f"Val shape:   {X_val_lin.shape} | Known attack ratio: {float(np.mean(y_val_bin)):.4f}")
    print(f"Saved feature selection report: {FEATURE_SELECTION_PATH}")
    print(f"Linear preprocessor verified & saved: {linear_path}")
    print(f"Tree preprocessor verified & saved:   {tree_path}")


if __name__ == "__main__":
    main()