import json
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

from src.config import DEFAULT_REPO_ROOT, load_nids_config
from src.engine import HybridNIDSEngine
from src.explainer import AlertExplainer


PRESET_ZD_SAMPLE = "Zero-Day Hunt Sample (4,243 flows)"
PRESET_KNOWN_SAMPLE = "Known Attacks Sample (5,000 flows)"
PRESET_ZD_FULL = "Full zero_day_test.parquet (220,865 flows)"
PRESET_KNOWN_FULL = "Full test.parquet (274,071 flows)"

_DATA_DIR = DEFAULT_REPO_ROOT / "data" / "processed"
_DEMO_DIR = DEFAULT_REPO_ROOT / "data" / "demo"
_HAS_FULL_DATA = (
    (_DATA_DIR / "zero_day_test.parquet").exists()
    and (_DATA_DIR / "test.parquet").exists()
)

PRESET_OPTIONS: tuple[str, ...] = (
    (PRESET_ZD_SAMPLE, PRESET_KNOWN_SAMPLE, PRESET_ZD_FULL, PRESET_KNOWN_FULL)
    if _HAS_FULL_DATA
    else (PRESET_ZD_SAMPLE, PRESET_KNOWN_SAMPLE)
)


@st.cache_resource
def load_nids_services() -> tuple[HybridNIDSEngine, AlertExplainer]:
    config = load_nids_config(DEFAULT_REPO_ROOT)
    engine = HybridNIDSEngine(config)
    explainer = AlertExplainer(engine)
    return engine, explainer


@st.cache_data
def load_json_report(filename: str) -> dict[str, Any]:
    path = DEFAULT_REPO_ROOT / "reports" / filename
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _sample_group(df: pd.DataFrame, col: str, value: str, max_n: int, seed: int) -> pd.DataFrame:
    subset = df[df[col] == value]
    if len(subset) <= max_n:
        return subset
    return subset.sample(n=max_n, random_state=seed)


@st.cache_data
def load_preset_dataset(preset_name: str) -> pd.DataFrame:
    if preset_name == PRESET_ZD_SAMPLE:
        demo_path = _DEMO_DIR / "zero_day_sample.parquet"
        if demo_path.exists():
            return pd.read_parquet(demo_path).reset_index(drop=True)
        df = pd.read_parquet(_DATA_DIR / "zero_day_test.parquet")
        parts = [
            _sample_group(df, "raw_label", "Heartbleed", 11, 42),
            _sample_group(df, "raw_label", "Infiltration", 32, 42),
            _sample_group(df, "raw_label", "Bot", 200, 42),
            _sample_group(df, "raw_label", "BENIGN", 4000, 42),
        ]
        return pd.concat(parts, ignore_index=True)

    if preset_name == PRESET_KNOWN_SAMPLE:
        demo_path = _DEMO_DIR / "known_attacks_sample.parquet"
        if demo_path.exists():
            return pd.read_parquet(demo_path).reset_index(drop=True)
        df = pd.read_parquet(_DATA_DIR / "test.parquet")
        targets = {
            "BENIGN": 3000,
            "DoS": 700,
            "DDoS": 500,
            "PortScan": 500,
            "Brute Force": 270,
            "Web Attack": 30,
        }
        parts = [
            _sample_group(df, "attack_family", fam, n_rows, 42)
            for fam, n_rows in targets.items()
        ]
        return pd.concat(parts, ignore_index=True)

    if preset_name == PRESET_ZD_FULL:
        return pd.read_parquet(_DATA_DIR / "zero_day_test.parquet").reset_index(drop=True)

    if preset_name == PRESET_KNOWN_FULL:
        return pd.read_parquet(_DATA_DIR / "test.parquet").reset_index(drop=True)

    raise ValueError(f"Unknown preset: {preset_name}")


def load_uploaded_file(uploaded_file: Any) -> pd.DataFrame:
    name = str(uploaded_file.name).lower()
    if name.endswith(".parquet"):
        return pd.read_parquet(uploaded_file).reset_index(drop=True)
    if name.endswith(".csv"):
        return pd.read_csv(uploaded_file).reset_index(drop=True)
    raise ValueError("Unsupported file type. Upload a .parquet or .csv file.")


@st.cache_data
def load_curated_lab_samples() -> dict[str, dict[str, Any]]:
    demo_lab = _DEMO_DIR / "curated_lab_samples.json"
    if demo_lab.exists():
        with demo_lab.open("r", encoding="utf-8") as f:
            return json.load(f)

    engine, _ = load_nids_services()
    test_df = pd.read_parquet(_DATA_DIR / "test.parquet").reset_index(drop=True)
    zd_df = pd.read_parquet(_DATA_DIR / "zero_day_test.parquet").reset_index(drop=True)
    feat_cols = list(engine.config.feature_names)

    def row_to_feature_dict(row: pd.Series) -> dict[str, Any]:
        return {col: float(row[col]) for col in feat_cols}

    samples: dict[str, dict[str, Any]] = {}

    dos_candidates = test_df[test_df["attack_family"] == "DoS"].head(100)
    dos_res = engine.predict_batch(dos_candidates)
    dos_hit = int(np.flatnonzero(dos_res.severities == "CRITICAL")[0])
    samples["DoS (CRITICAL - Brain 1)"] = {
        "true_label": str(dos_candidates.iloc[dos_hit]["raw_label"]),
        "features": row_to_feature_dict(dos_candidates.iloc[dos_hit]),
    }

    ps_candidates = test_df[test_df["attack_family"] == "PortScan"].tail(3000)
    ps_res = engine.predict_batch(ps_candidates)
    ps_tp_hits = np.flatnonzero(ps_res.severities == "CRITICAL")
    ps_fn_hits = np.flatnonzero(ps_res.severities == "BENIGN")
    if len(ps_tp_hits) > 0:
        idx = int(ps_tp_hits[0])
        samples["PortScan TP - nmap -sT (CRITICAL)"] = {
            "true_label": str(ps_candidates.iloc[idx]["raw_label"]),
            "features": row_to_feature_dict(ps_candidates.iloc[idx]),
        }
    if len(ps_fn_hits) > 0:
        idx = int(ps_fn_hits[0])
        samples["PortScan FN - nmap -sS (Missed Boundary)"] = {
            "true_label": str(ps_candidates.iloc[idx]["raw_label"]),
            "features": row_to_feature_dict(ps_candidates.iloc[idx]),
        }

    hb_candidates = zd_df[zd_df["raw_label"] == "Heartbleed"]
    hb_res = engine.predict_batch(hb_candidates)
    hb_hit = int(np.flatnonzero(hb_res.severities == "HIGH")[0])
    samples["Heartbleed Zero-Day (HIGH - Brain 2)"] = {
        "true_label": "Heartbleed",
        "features": row_to_feature_dict(hb_candidates.iloc[hb_hit]),
    }

    inf_candidates = zd_df[zd_df["raw_label"] == "Infiltration"]
    inf_res = engine.predict_batch(inf_candidates)
    inf_hit = int(np.flatnonzero(inf_res.severities == "HIGH")[0])
    samples["Infiltration Zero-Day (HIGH - Brain 2)"] = {
        "true_label": "Infiltration",
        "features": row_to_feature_dict(inf_candidates.iloc[inf_hit]),
    }

    benign_candidates = test_df[test_df["attack_family"] == "BENIGN"].head(50)
    ben_res = engine.predict_batch(benign_candidates)
    ben_hit = int(np.flatnonzero(ben_res.severities == "BENIGN")[0])
    samples["Normal Traffic (BENIGN)"] = {
        "true_label": "BENIGN",
        "features": row_to_feature_dict(benign_candidates.iloc[ben_hit]),
    }

    return samples