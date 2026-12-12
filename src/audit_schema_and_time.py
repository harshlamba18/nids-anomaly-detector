from pathlib import Path
import pandas as pd


RAW_DATA_DIR = Path("data/raw")
DAY_ORDER = [
    "Monday-WorkingHours.csv",
    "Tuesday-WorkingHours.csv",
    "Wednesday-WorkingHours.csv",
    "Thursday-WorkingHours.csv",
    "Friday-WorkingHours.csv",
]
METADATA_CANDIDATES = {
    "Flow ID",
    "Src IP",
    "Src Port",
    "Dst IP",
    "Dst Port",
    "Protocol",
    "Timestamp",
    "Label",
    "Attempted Category",
}


def inspect_columns(sample_file: Path) -> list[str]:
    sample = pd.read_csv(sample_file, nrows=1000, low_memory=False, encoding="latin-1")
    columns = list(sample.columns)

    print(f"All {len(columns)} columns from {sample_file.name}:")
    for idx, col in enumerate(columns, start=1):
        dtype = str(sample[col].dtype)
        print(f"  {idx:>2}. {col:<35} ({dtype})")

    print("\nNon-numeric and Metadata Column Samples:")
    check_cols = [
        col
        for col in columns
        if sample[col].dtype == "object" or col in METADATA_CANDIDATES
    ]
    for col in check_cols:
        examples = sample[col].dropna().unique()[:3].tolist()
        print(f"  {col:<25}: {examples}")

    return columns


def inspect_time_windows(data_dir: Path, has_attempted_category: bool) -> None:
    usecols = ["Timestamp", "Label"]
    if has_attempted_category:
        usecols.append("Attempted Category")

    print("\n" + "=" * 75)
    print("Per-Day Attack Time Windows")
    print("=" * 75)

    for filename in DAY_ORDER:
        csv_path = data_dir / filename
        if not csv_path.exists():
            continue

        df = pd.read_csv(csv_path, usecols=usecols, low_memory=False, encoding="latin-1")
        raw_sample = df["Timestamp"].dropna().iloc[0]
        parsed_ts = pd.to_datetime(df["Timestamp"], format="%d/%m/%Y %I:%M:%S %p", errors="coerce")
        invalid_ts = int(parsed_ts.isna().sum())
        df["parsed_ts"] = parsed_ts

        print(f"\n{filename} | Sample raw timestamp: {repr(raw_sample)} | Invalid: {invalid_ts}")

        summary = (
            df.groupby("Label", dropna=False)
            .agg(
                count=("parsed_ts", "size"),
                start=("parsed_ts", "min"),
                end=("parsed_ts", "max"),
            )
            .sort_values("start")
        )
        for label, row in summary.iterrows():
            print(f"  {str(label):<38} {row['count']:>9,} | {row['start']} -> {row['end']}")

        if has_attempted_category:
            cat_counts = df["Attempted Category"].value_counts(dropna=False).to_dict()
            print(f"  Attempted Category values: {cat_counts}")


def main() -> None:
    first_file = RAW_DATA_DIR / DAY_ORDER[0]
    columns = inspect_columns(first_file)
    has_attempted_category = "Attempted Category" in columns
    inspect_time_windows(RAW_DATA_DIR, has_attempted_category)


if __name__ == "__main__":
    main()