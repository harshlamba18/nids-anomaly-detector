import json
from pathlib import Path
from typing import Any
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


TRAIN_PATH = Path("data/processed/train.parquet")
SPLIT_SUMMARY_PATH = Path("reports/split_summary.json")
EDA_SUMMARY_PATH = Path("reports/eda_summary.json")
FIGURES_DIR = Path("reports/figures")

DRIFT_CHECK_FEATURES = [
    "Flow Duration",
    "Flow Bytes/s",
    "Flow Packets/s",
    "Packet Length Mean",
    "Bwd Packet Length Mean",
    "Dst Port",
    "SYN Flag Count",
    "ACK Flag Count",
]


def load_feature_columns() -> list[str]:
    with SPLIT_SUMMARY_PATH.open("r", encoding="utf-8") as f:
        summary = json.load(f)
    return list(summary["feature_columns"])


def compute_scale_and_skew_stats(df: pd.DataFrame, feature_cols: list[str]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for col in feature_cols:
        arr = df[col].to_numpy(dtype=np.float64)
        q25 = float(np.percentile(arr, 25))
        med = float(np.percentile(arr, 50))
        q75 = float(np.percentile(arr, 75))
        std = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
        if std > 0.0 and arr.size > 2:
            n = arr.size
            mean = float(np.mean(arr))
            skewness = float((n / ((n - 1) * (n - 2))) * np.sum(((arr - mean) / std) ** 3))
        else:
            skewness = 0.0
        records.append(
            {
                "feature": col,
                "min": round(float(np.min(arr)), 4),
                "median": round(med, 4),
                "iqr": round(q75 - q25, 4),
                "max": round(float(np.max(arr)), 4),
                "skewness": round(skewness, 2),
                "zero_pct": round(float(np.mean(arr == 0.0) * 100.0), 2),
            }
        )
    records.sort(key=lambda item: abs(item["skewness"]), reverse=True)
    return records


def compute_target_correlations(df: pd.DataFrame, feature_cols: list[str]) -> list[dict[str, Any]]:
    target = df["is_attack"].to_numpy(dtype=np.float64)
    results: list[dict[str, Any]] = []
    for col in feature_cols:
        arr = df[col].to_numpy(dtype=np.float64)
        if float(np.std(arr)) == 0.0:
            corr = 0.0
        else:
            corr = float(np.corrcoef(arr, target)[0, 1])
        if np.isnan(corr):
            corr = 0.0
        results.append(
            {
                "feature": col,
                "pearson_corr_is_attack": round(corr, 4),
                "abs_corr": round(abs(corr), 4),
            }
        )
    results.sort(key=lambda item: item["abs_corr"], reverse=True)
    return results


def find_collinear_pairs(
    df: pd.DataFrame,
    feature_cols: list[str],
    threshold: float = 0.98,
) -> list[dict[str, Any]]:
    corr_df = df[feature_cols].astype(np.float64).corr().abs()
    corr_arr = corr_df.to_numpy(dtype=np.float64)
    cols = [str(c) for c in corr_df.columns]
    pairs: list[dict[str, Any]] = []
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            val = float(corr_arr[i, j])
            if val >= threshold:
                pairs.append(
                    {
                        "feature_a": cols[i],
                        "feature_b": cols[j],
                        "abs_correlation": round(val, 4),
                    }
                )
    pairs.sort(key=lambda item: item["abs_correlation"], reverse=True)
    return pairs


def compute_cross_day_benign_check(
    df: pd.DataFrame,
    feature_cols: list[str],
) -> dict[str, Any]:
    benign_df = df.loc[df["attack_family"] == "BENIGN"]
    check_cols = [col for col in DRIFT_CHECK_FEATURES if col in feature_cols]

    per_day_counts = {
        str(day): int(count)
        for day, count in benign_df["capture_day"].value_counts().items()
    }

    per_day_medians: dict[str, dict[str, float]] = {}
    for day_name, group in benign_df.groupby("capture_day", sort=False):
        day_stats: dict[str, float] = {}
        for col in check_cols:
            arr = group[col].to_numpy(dtype=np.float64)
            day_stats[col] = round(float(np.median(arr)), 4)
        per_day_medians[str(day_name)] = day_stats

    friday_mask = benign_df["capture_day"] == "Friday"
    friday_vs_mon_thu: dict[str, dict[str, float]] = {}
    for col in check_cols:
        fri_arr = benign_df.loc[friday_mask, col].to_numpy(dtype=np.float64)
        other_arr = benign_df.loc[~friday_mask, col].to_numpy(dtype=np.float64)
        fri_med = float(np.median(fri_arr))
        other_med = float(np.median(other_arr))
        other_iqr = float(np.percentile(other_arr, 75) - np.percentile(other_arr, 25))
        scaled_shift = abs(fri_med - other_med) / other_iqr if other_iqr > 0.0 else 0.0
        friday_vs_mon_thu[col] = {
            "friday_median": round(fri_med, 4),
            "mon_thu_median": round(other_med, 4),
            "mon_thu_iqr": round(other_iqr, 4),
            "iqr_scaled_shift": round(scaled_shift, 4),
        }

    return {
        "note": "Friday BENIGN flows are present in train, val, and test splits so Bot zero-day testing measures unseen attack behavior rather than an unseen capture day.",
        "per_day_train_benign_counts": per_day_counts,
        "per_day_feature_medians": per_day_medians,
        "friday_vs_mon_thu_comparison": friday_vs_mon_thu,
    }


def save_class_distribution_plot(df: pd.DataFrame, out_path: Path) -> None:
    counts = df["attack_family"].value_counts()
    labels = counts.index.astype(str).tolist()
    values = counts.to_numpy(dtype=np.int64)

    fig, ax = plt.subplots(figsize=(9, 4.5))
    bars = ax.bar(labels, values, color="#2563eb")
    ax.set_yscale("log")
    ax.set_ylabel("Flow Count (Log Scale)")
    ax.set_title("Training Set Class Distribution (Log Scale)")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    for bar, count in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            float(count) * 1.15,
            f"{int(count):,}",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )
    plt.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def save_top_correlations_plot(corr_records: list[dict[str, Any]], out_path: Path, top_n: int = 15) -> None:
    top_items = corr_records[:top_n][::-1]
    labels = [item["feature"] for item in top_items]
    values = [item["pearson_corr_is_attack"] for item in top_items]
    colors = ["#dc2626" if v > 0 else "#0284c7" for v in values]

    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.barh(labels, values, color=colors)
    ax.axvline(0, color="#334155", linewidth=0.9)
    ax.set_xlabel("Pearson Correlation with is_attack (Train Split Only)")
    ax.set_title(f"Top {top_n} Features Correlated with Attack Traffic")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    plt.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    EDA_SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)

    feature_cols = load_feature_columns()
    print(f"Running training-only EDA on {TRAIN_PATH} ({len(feature_cols)} features)...")
    train_df = pd.read_parquet(TRAIN_PATH)

    scale_skew = compute_scale_and_skew_stats(train_df, feature_cols)
    target_corrs = compute_target_correlations(train_df, feature_cols)
    collinear_pairs = find_collinear_pairs(train_df, feature_cols, threshold=0.98)
    cross_day_benign = compute_cross_day_benign_check(train_df, feature_cols)

    class_dist_plot = FIGURES_DIR / "train_class_distribution.png"
    corr_plot = FIGURES_DIR / "top_attack_correlations.png"
    save_class_distribution_plot(train_df, class_dist_plot)
    save_top_correlations_plot(target_corrs, corr_plot)

    summary = {
        "analyzed_split": "train.parquet",
        "train_rows": len(train_df),
        "feature_count": len(feature_cols),
        "top_10_most_skewed_features": scale_skew[:10],
        "top_15_attack_correlated_features": target_corrs[:15],
        "highly_collinear_pairs_ge_0_98": collinear_pairs,
        "cross_day_benign_check": cross_day_benign,
        "generated_figures": [str(class_dist_plot), str(corr_plot)],
    }

    with EDA_SUMMARY_PATH.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\nCross-Day BENIGN Distribution Check (Train Split — Friday vs. Mon-Thu):")
    for col, stats in cross_day_benign["friday_vs_mon_thu_comparison"].items():
        print(
            f"  {col:<24} Fri={stats['friday_median']:>10.2f} | "
            f"Mon-Thu={stats['mon_thu_median']:>10.2f} | "
            f"IQR-shift={stats['iqr_scaled_shift']:.3f}"
        )

    print(f"\nHighly Collinear Feature Pairs (|r| >= 0.98): {len(collinear_pairs)} pairs found")
    print(f"Saved EDA report: {EDA_SUMMARY_PATH}")
    print(f"Saved charts: {class_dist_plot}, {corr_plot}")


if __name__ == "__main__":
    main()