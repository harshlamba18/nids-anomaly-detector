import json
from pathlib import Path
import pandas as pd


CLEANED_PATH = Path("data/processed/cleaned_flows.parquet")
OUTPUT_DIR = Path("data/processed")
SUMMARY_PATH = Path("reports/split_summary.json")

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15

ZERO_DAY_FAMILIES = {"Bot", "Infiltration", "Heartbleed"}
METADATA_COLS = ["Timestamp", "capture_day", "raw_label", "attack_family", "is_attack"]
OUTPUT_METADATA_COLS = ["capture_day", "raw_label", "attack_family", "is_attack"]


def chronological_split(group: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    ordered = group.sort_values("Timestamp", kind="mergesort")
    n = len(ordered)
    train_end = int(n * TRAIN_RATIO)
    val_end = int(n * (TRAIN_RATIO + VAL_RATIO))

    train_part = ordered.iloc[:train_end]
    val_part = ordered.iloc[train_end:val_end]
    test_part = ordered.iloc[val_end:]

    if len(train_part) == 0 or len(val_part) == 0 or len(test_part) == 0:
        raise ValueError(f"Group too small for 70/15/15 split (n={n}).")

    if train_part["Timestamp"].max() > val_part["Timestamp"].min():
        raise AssertionError("Temporal leakage detected between train and val.")
    if val_part["Timestamp"].max() > test_part["Timestamp"].min():
        raise AssertionError("Temporal leakage detected between val and test.")

    return train_part, val_part, test_part


def verify_no_feature_overlap(
    df_a: pd.DataFrame,
    df_b: pd.DataFrame,
    feature_cols: list[str],
    name_a: str,
    name_b: str,
) -> int:
    hashes_a = set(pd.util.hash_pandas_object(df_a[feature_cols], index=False))
    hashes_b = set(pd.util.hash_pandas_object(df_b[feature_cols], index=False))
    overlap = len(hashes_a.intersection(hashes_b))
    if overlap > 0:
        raise AssertionError(f"Found {overlap} duplicate feature rows shared between {name_a} and {name_b}!")
    return overlap


def main() -> None:
    print(f"Loading cleaned dataset from {CLEANED_PATH}...")
    df = pd.read_parquet(CLEANED_PATH)
    feature_cols = [col for col in df.columns if col not in METADATA_COLS]
    print(f"Loaded {len(df):,} rows and {len(feature_cols)} ML features.")

    # 1. Separate Zero-Day holdout attack families first (never touch train or val)
    zero_day_attacks = df.loc[df["attack_family"].isin(ZERO_DAY_FAMILIES)].copy()
    known_df = df.loc[~df["attack_family"].isin(ZERO_DAY_FAMILIES)].copy()

    train_parts: list[pd.DataFrame] = []
    val_parts: list[pd.DataFrame] = []
    test_parts: list[pd.DataFrame] = []

    # 2. Split BENIGN chronologically inside each capture day
    benign_df = known_df.loc[known_df["attack_family"] == "BENIGN"]
    for day_name, group in benign_df.groupby("capture_day", sort=False):
        tr, va, te = chronological_split(group)
        train_parts.append(tr)
        val_parts.append(va)
        test_parts.append(te)
        print(f"  BENIGN ({day_name:<9}): train={len(tr):>7,} | val={len(va):>6,} | test={len(te):>6,}")

    # 3. Split each known attack subtype chronologically
    known_attacks_df = known_df.loc[known_df["attack_family"] != "BENIGN"]
    for raw_label, group in known_attacks_df.groupby("raw_label", sort=True):
        tr, va, te = chronological_split(group)
        train_parts.append(tr)
        val_parts.append(va)
        test_parts.append(te)
        print(f"  {raw_label:<26}: train={len(tr):>7,} | val={len(va):>6,} | test={len(te):>6,}")

    train_df = pd.concat(train_parts, ignore_index=True)
    val_df = pd.concat(val_parts, ignore_index=True)
    test_df = pd.concat(test_parts, ignore_index=True)

    # 4. Build Zero-Day Test Set: held-out attack families + held-out Test BENIGN flows
    test_benign = test_df.loc[test_df["attack_family"] == "BENIGN"].copy()
    zero_day_test_df = pd.concat([zero_day_attacks, test_benign], ignore_index=True)

    # 5. Drop Timestamp permanently so no model can use clock shortcuts
    keep_cols = feature_cols + OUTPUT_METADATA_COLS
    train_df = train_df[keep_cols].reset_index(drop=True)
    val_df = val_df[keep_cols].reset_index(drop=True)
    test_df = test_df[keep_cols].reset_index(drop=True)
    zero_day_test_df = zero_day_test_df[keep_cols].reset_index(drop=True)

    # 6. Automated Leakage Safety Checks
    print("\nRunning automated leakage checks...")
    assert "Timestamp" not in train_df.columns
    assert set(train_df["attack_family"].unique()).isdisjoint(ZERO_DAY_FAMILIES)
    assert set(val_df["attack_family"].unique()).isdisjoint(ZERO_DAY_FAMILIES)
    assert set(test_df["attack_family"].unique()).isdisjoint(ZERO_DAY_FAMILIES)

    overlap_tr_va = verify_no_feature_overlap(train_df, val_df, feature_cols, "train", "val")
    overlap_tr_te = verify_no_feature_overlap(train_df, test_df, feature_cols, "train", "test")
    overlap_va_te = verify_no_feature_overlap(val_df, test_df, feature_cols, "val", "test")
    overlap_tr_zd = verify_no_feature_overlap(train_df, zero_day_test_df, feature_cols, "train", "zero_day_test")
    print("  All leakage checks PASSED (0 temporal leaks, 0 zero-day leaks, 0 duplicate row overlaps).")

    # 7. Save the 4 Parquet splits
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)

    splits = {
        "train": train_df,
        "val": val_df,
        "test": test_df,
        "zero_day_test": zero_day_test_df,
    }

    saved_sizes_mb: dict[str, float] = {}
    for split_name, split_df in splits.items():
        out_path = OUTPUT_DIR / f"{split_name}.parquet"
        split_df.to_parquet(out_path, index=False, compression="snappy")
        saved_sizes_mb[split_name] = round(out_path.stat().st_size / (1024 * 1024), 2)

    # 8. Save human-readable split audit summary for GitHub & README
    summary = {
        "split_strategy": "Per-day chronological 70/15/15 for BENIGN; per-raw_label chronological 70/15/15 for known attacks",
        "zero_day_holdout_policy": {
            "primary_zero_day_family": "Bot",
            "secondary_rare_unseen_families": ["Infiltration", "Heartbleed"],
            "zero_day_benign_source": "Held-out test split BENIGN flows (zero overlap with train/val)",
        },
        "feature_count": len(feature_cols),
        "feature_columns": feature_cols,
        "non_feature_metadata_columns": OUTPUT_METADATA_COLS,
        "timestamp_dropped": True,
        "leakage_checks": {
            "train_val_duplicate_overlap": overlap_tr_va,
            "train_test_duplicate_overlap": overlap_tr_te,
            "val_test_duplicate_overlap": overlap_va_te,
            "train_zero_day_duplicate_overlap": overlap_tr_zd,
            "zero_day_absent_from_train_val_test": True,
        },
        "split_row_counts": {name: len(frame) for name, frame in splits.items()},
        "split_file_sizes_mb": saved_sizes_mb,
        "attack_family_counts": {
            name: frame["attack_family"].value_counts().to_dict()
            for name, frame in splits.items()
        },
    }

    with SUMMARY_PATH.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 72)
    print("Saved Split Files:")
    for name, frame in splits.items():
        print(f"  data\\processed\\{name}.parquet -> {len(frame):>10,} rows ({saved_sizes_mb[name]} MB)")
    print(f"\nSaved audit report: {SUMMARY_PATH}")
    print("\nAttack Family Counts per Split:")
    for name, counts in summary["attack_family_counts"].items():
        print(f"  [{name}] {counts}")


if __name__ == "__main__":
    main()