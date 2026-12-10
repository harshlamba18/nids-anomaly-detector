import json
from pathlib import Path
import numpy as np
import pandas as pd


RAW_DATA_DIR = Path("data/raw")
PROCESSED_PATH = Path("data/processed/cleaned_flows.parquet")
SUMMARY_PATH = Path("reports/cleaning_summary.json")

DAY_FILES = [
    ("Monday", "Monday-WorkingHours.csv"),
    ("Tuesday", "Tuesday-WorkingHours.csv"),
    ("Wednesday", "Wednesday-WorkingHours.csv"),
    ("Thursday", "Thursday-WorkingHours.csv"),
    ("Friday", "Friday-WorkingHours.csv"),
]

DROP_IDENTIFIER_COLS = ["Flow ID", "Src IP", "Dst IP", "Src Port"]
NON_NEGATIVE_CHECK_COLS = ["Flow Duration", "Flow Bytes/s", "Flow Packets/s"]
METADATA_COLS = ["Timestamp", "capture_day", "raw_label", "attack_family", "is_attack"]

ATTACK_FAMILY_MAP = {
    "BENIGN": "BENIGN",
    "PortScan": "PortScan",
    "DDoS": "DDoS",
    "DoS Hulk": "DoS",
    "DoS GoldenEye": "DoS",
    "DoS slowloris": "DoS",
    "DoS Slowhttptest": "DoS",
    "FTP-Patator": "Brute Force",
    "SSH-Patator": "Brute Force",
    "Bot": "Bot",
    "Web Attack - Brute Force": "Web Attack",
    "Web Attack - XSS": "Web Attack",
    "Web Attack - Sql Injection": "Web Attack",
    "Infiltration": "Infiltration",
    "Heartbleed": "Heartbleed",
}


def downcast_numeric_features(df: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    int32_min = np.iinfo(np.int32).min
    int32_max = np.iinfo(np.int32).max

    for col in feature_cols:
        series = df[col]
        if pd.api.types.is_integer_dtype(series):
            if series.min() >= int32_min and series.max() <= int32_max:
                df[col] = series.astype(np.int32)
        elif pd.api.types.is_float_dtype(series):
            df[col] = series.astype(np.float32)

    return df


def clean_single_day(day_name: str, csv_path: Path) -> tuple[pd.DataFrame, dict]:
    df = pd.read_csv(csv_path, low_memory=False, encoding="latin-1")
    initial_rows = len(df)

    df.columns = [col.strip() for col in df.columns]
    df["Label"] = df["Label"].astype(str).str.strip()

    parsed_ts = pd.to_datetime(
        df["Timestamp"],
        format="%d/%m/%Y %I:%M:%S %p",
        errors="coerce",
    )
    invalid_ts = int(parsed_ts.isna().sum())
    if invalid_ts > 0:
        raise ValueError(f"{day_name} has {invalid_ts} timestamps that did not match DD/MM/YYYY format.")
    df["Timestamp"] = parsed_ts
    df["capture_day"] = day_name

    cols_to_drop = [col for col in DROP_IDENTIFIER_COLS if col in df.columns]
    df = df.drop(columns=cols_to_drop)

    attempted_mask = df["Label"].str.endswith("- Attempted")
    attempted_removed = int(attempted_mask.sum())
    df = df.loc[~attempted_mask].copy()

    unknown_labels = sorted(set(df["Label"].unique()) - set(ATTACK_FAMILY_MAP.keys()))
    if unknown_labels:
        raise ValueError(f"Unmapped labels found in {day_name}: {unknown_labels}")

    df["raw_label"] = df["Label"]
    df["attack_family"] = df["raw_label"].map(ATTACK_FAMILY_MAP)
    df["is_attack"] = (df["attack_family"] != "BENIGN").astype(np.int8)
    df = df.drop(columns=["Label"])

    feature_cols = [col for col in df.columns if col not in METADATA_COLS]
    df[feature_cols] = df[feature_cols].replace([np.inf, -np.inf], np.nan)

    before_na = len(df)
    df = df.dropna(subset=feature_cols).copy()
    nan_inf_removed = before_na - len(df)

    before_neg = len(df)
    valid_non_neg = pd.Series(True, index=df.index)
    for col in NON_NEGATIVE_CHECK_COLS:
        if col in df.columns:
            valid_non_neg &= df[col] >= 0
    df = df.loc[valid_non_neg].copy()
    negative_removed = before_neg - len(df)

    df = downcast_numeric_features(df, feature_cols)

    finite_mask = np.isfinite(df[feature_cols].to_numpy(dtype=np.float64)).all(axis=1)
    overflow_removed = int((~finite_mask).sum())
    if overflow_removed > 0:
        df = df.loc[finite_mask].copy()

    stats = {
        "initial_rows": initial_rows,
        "attempted_removed": attempted_removed,
        "nan_inf_removed": nan_inf_removed,
        "negative_removed": negative_removed,
        "overflow_removed": overflow_removed,
        "remaining_rows": len(df),
    }
    return df, stats


def main() -> None:
    PROCESSED_PATH.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)

    cleaned_frames: list[pd.DataFrame] = []
    per_day_stats: dict[str, dict] = {}

    for day_name, filename in DAY_FILES:
        csv_path = RAW_DATA_DIR / filename
        print(f"Cleaning {filename}...")
        day_df, stats = clean_single_day(day_name, csv_path)
        cleaned_frames.append(day_df)
        per_day_stats[day_name] = stats
        print(
            f"  {stats['initial_rows']:,} -> {stats['remaining_rows']:,} rows "
            f"(attempted: -{stats['attempted_removed']:,}, "
            f"nan/inf: -{stats['nan_inf_removed']:,}, "
            f"negative: -{stats['negative_removed']:,})"
        )

    combined = pd.concat(cleaned_frames, ignore_index=True)
    del cleaned_frames

    feature_cols = [col for col in combined.columns if col not in METADATA_COLS]
    constant_cols = [col for col in feature_cols if combined[col].nunique(dropna=False) <= 1]
    if constant_cols:
        combined = combined.drop(columns=constant_cols)
        feature_cols = [col for col in feature_cols if col not in constant_cols]

    before_dedup = len(combined)
    combined = combined.sort_values("Timestamp").drop_duplicates(
        subset=feature_cols,
        keep="first",
    ).reset_index(drop=True)
    duplicates_removed = before_dedup - len(combined)

    combined.to_parquet(PROCESSED_PATH, index=False, compression="snappy")
    parquet_mb = round(PROCESSED_PATH.stat().st_size / (1024 * 1024), 2)

    family_counts = combined["attack_family"].value_counts().to_dict()
    raw_label_counts = combined["raw_label"].value_counts().to_dict()

    summary = {
        "per_day_stats": per_day_stats,
        "dropped_identifier_cols": DROP_IDENTIFIER_COLS,
        "dropped_constant_cols": constant_cols,
        "remaining_feature_count": len(feature_cols),
        "duplicates_removed": duplicates_removed,
        "final_rows": len(combined),
        "date_range": {
            "start": str(combined["Timestamp"].min()),
            "end": str(combined["Timestamp"].max()),
        },
        "parquet_size_mb": parquet_mb,
        "attack_family_counts": family_counts,
        "raw_label_counts": raw_label_counts,
    }

    with SUMMARY_PATH.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 70)
    print(f"Final cleaned rows: {len(combined):,} (exact duplicates removed: {duplicates_removed:,})")
    print(f"Dropped constant columns ({len(constant_cols)}): {constant_cols}")
    print(f"Final ML feature count: {len(feature_cols)}")
    print(f"Verified date range: {summary['date_range']['start']} -> {summary['date_range']['end']}")
    print(f"Saved Parquet: {PROCESSED_PATH} ({parquet_mb} MB)")
    print(f"Saved summary: {SUMMARY_PATH}")
    print("\nFinal Attack Family Distribution:")
    for family, count in family_counts.items():
        pct = count / len(combined) * 100
        print(f"  {family:<20} {count:>10,}  ({pct:6.3f}%)")


if __name__ == "__main__":
    main()