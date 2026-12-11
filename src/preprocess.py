import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler


PROCESSED_DIR = Path("data/processed")
SPLIT_SUMMARY_PATH = Path("reports/split_summary.json")
MODELS_DIR = Path("models")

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


def build_linear_preprocessor() -> Pipeline:
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", RobustScaler()),
        ]
    )


def build_tree_preprocessor() -> Pipeline:
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
        ]
    )


def build_anomaly_preprocessor(scale: bool = False) -> Pipeline:
    steps: list[tuple[str, object]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale:
        steps.append(("scaler", RobustScaler()))
    return Pipeline(steps=steps)


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    feature_cols = get_feature_columns()

    print("Loading train and val splits for preprocessing verification...")
    X_train, y_train_fam, y_train_bin, _ = load_split("train", feature_cols)
    X_val, y_val_fam, y_val_bin, _ = load_split("val", feature_cols)

    linear_prep = build_linear_preprocessor()
    X_train_lin = linear_prep.fit_transform(X_train)
    X_val_lin = linear_prep.transform(X_val)

    tree_prep = build_tree_preprocessor()
    X_train_tree = tree_prep.fit_transform(X_train)
    X_val_tree = tree_prep.transform(X_val)

    assert X_train_lin.shape == X_train.shape
    assert X_val_lin.shape == X_val.shape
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

    print(f"Train shape: {X_train.shape} | Known attack ratio: {y_train_bin.mean():.4f}")
    print(f"Val shape:   {X_val.shape} | Known attack ratio: {y_val_bin.mean():.4f}")
    print(f"Linear preprocessor verified & saved: {linear_path}")
    print(f"Tree preprocessor verified & saved:   {tree_path}")


if __name__ == "__main__":
    main()