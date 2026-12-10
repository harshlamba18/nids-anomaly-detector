from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd


RAW_DATA_DIR = Path("data/raw")
CHUNK_SIZE = 200_000
IDENTIFIER_KEYWORDS = ("id", "ip", "timestamp", "time", "port")


def find_label_column(columns: list[str]) -> str | None:
    for col in columns:
        if col.strip().lower() == "label":
            return col
    return None


def find_identifier_columns(columns: list[str]) -> list[str]:
    matched = []
    for col in columns:
        lower_name = col.strip().lower()
        if any(keyword in lower_name for keyword in IDENTIFIER_KEYWORDS):
            matched.append(col)
    return matched


def inspect_csv_file(csv_path: Path) -> dict:
    total_rows = 0
    nan_count = 0
    inf_count = 0
    label_counts: Counter = Counter()
    raw_columns: list[str] = []
    label_col: str | None = None

    reader = pd.read_csv(
        csv_path,
        chunksize=CHUNK_SIZE,
        low_memory=False,
        encoding="latin-1",
    )

    for chunk_idx, chunk in enumerate(reader):
        if chunk_idx == 0:
            raw_columns = list(chunk.columns)
            label_col = find_label_column(raw_columns)

        total_rows += len(chunk)
        nan_count += int(chunk.isna().sum().sum())

        numeric_chunk = chunk.select_dtypes(include=[np.number])
        if not numeric_chunk.empty:
            inf_count += int(np.isinf(numeric_chunk.to_numpy()).sum())

        if label_col is not None:
            values = chunk[label_col].astype(str).str.strip()
            label_counts.update(values.value_counts().to_dict())

    has_header_whitespace = any(col != col.strip() for col in raw_columns)

    return {
        "file": csv_path.name,
        "size_mb": round(csv_path.stat().st_size / (1024 * 1024), 2),
        "rows": total_rows,
        "cols": len(raw_columns),
        "raw_columns": raw_columns,
        "has_header_whitespace": has_header_whitespace,
        "label_col": label_col,
        "identifier_cols": find_identifier_columns(raw_columns),
        "nan_cells": nan_count,
        "inf_cells": inf_count,
        "label_counts": label_counts,
    }


def run_verification(data_dir: Path) -> None:
    csv_files = sorted(data_dir.glob("*.csv"))
    if not csv_files:
        print(f"No CSV files found in {data_dir.resolve()}")
        return

    grand_rows = 0
    grand_labels: Counter = Counter()
    column_sets: set[tuple[str, ...]] = set()

    print(f"Found {len(csv_files)} CSV files in {data_dir}\n")

    for csv_path in csv_files:
        info = inspect_csv_file(csv_path)
        grand_rows += info["rows"]
        grand_labels.update(info["label_counts"])
        column_sets.add(tuple(col.strip() for col in info["raw_columns"]))

        print(f"File: {info['file']} ({info['size_mb']} MB)")
        print(f"  Rows: {info['rows']:,} | Columns: {info['cols']} | Header whitespace: {info['has_header_whitespace']}")
        print(f"  Label column: {repr(info['label_col'])}")
        print(f"  Identifier/Time columns: {info['identifier_cols']}")
        print(f"  NaN cells: {info['nan_cells']:,} | Inf cells: {info['inf_cells']:,}")
        print(f"  Top labels: {info['label_counts'].most_common(5)}\n")

    print("=" * 60)
    print(f"Total rows across all files: {grand_rows:,}")
    print(f"Unique normalized column schemas across files: {len(column_sets)}")
    print("\nCombined Label Distribution:")
    for label, count in grand_labels.most_common():
        pct = (count / grand_rows * 100) if grand_rows else 0.0
        print(f"  {label:<35} {count:>10,}  ({pct:6.3f}%)")


if __name__ == "__main__":
    run_verification(RAW_DATA_DIR)