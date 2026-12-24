import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from src.config import load_nids_config
from src.engine import HybridNIDSEngine
from src.explainer import AlertExplainer


REPO_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def engine() -> HybridNIDSEngine:
    return HybridNIDSEngine(load_nids_config(REPO_ROOT))


@pytest.fixture(scope="module")
def audit_report() -> dict[str, Any]:
    with (REPO_ROOT / "reports" / "stage_2_4_final_audit.json").open("r", encoding="utf-8") as f:
        return json.load(f)


@pytest.fixture(scope="module")
def test_df() -> pd.DataFrame:
    return pd.read_parquet(REPO_ROOT / "data" / "processed" / "test.parquet").reset_index(drop=True)


@pytest.fixture(scope="module")
def zeroday_df() -> pd.DataFrame:
    return pd.read_parquet(REPO_ROOT / "data" / "processed" / "zero_day_test.parquet").reset_index(drop=True)


def test_config_and_artifacts() -> None:
    cfg = load_nids_config(REPO_ROOT)
    cfg.validate_artifacts()
    assert cfg.brain1_exp_id == "E3"
    assert cfg.brain2_exp_id == "E5h"
    assert len(cfg.feature_names) == 58
    assert len(cfg.known_classes) == 6
    assert 0.0 < cfg.brain1_threshold < 1.0
    assert cfg.brain2_strict_threshold > cfg.brain2_watchlist_threshold > 0.0


def test_test_split_parity_with_stage_2_4_audit(
    engine: HybridNIDSEngine,
    audit_report: dict[str, Any],
    test_df: pd.DataFrame,
) -> None:
    res = engine.predict_batch(test_df)
    expected = audit_report["test"]

    assert res.n_flows == expected["n_flows"]
    assert res.tier_counts() == expected["tier_counts"]

    y_bin = test_df["is_attack"].to_numpy(dtype=np.int64)
    b1_pred = res.is_brain1_alert.astype(np.int64)
    hyb_pred = res.is_strict_alert.astype(np.int64)

    assert int(np.sum((y_bin == 1) & (b1_pred == 1))) == expected["brain1_only"]["tp"]
    assert int(np.sum((y_bin == 0) & (b1_pred == 1))) == expected["brain1_only"]["fp"]
    assert int(np.sum((y_bin == 1) & (hyb_pred == 1))) == expected["hybrid_strict_alerts"]["tp"]
    assert int(np.sum((y_bin == 0) & (hyb_pred == 1))) == expected["hybrid_strict_alerts"]["fp"]
    assert res.total_ms_per_1k < 100.0


def test_zeroday_split_parity_with_stage_2_4_audit(
    engine: HybridNIDSEngine,
    audit_report: dict[str, Any],
    zeroday_df: pd.DataFrame,
) -> None:
    res = engine.predict_batch(zeroday_df)
    expected = audit_report["zero_day_test"]

    assert res.n_flows == expected["n_flows"]
    assert res.tier_counts() == expected["tier_counts"]

    labels = zeroday_df["raw_label"].astype(str).to_numpy()
    hb_mask = labels == "Heartbleed"
    inf_mask = labels == "Infiltration"
    bot_mask = labels == "Bot"

    assert int(res.is_strict_alert[hb_mask].sum()) == expected["per_label"]["Heartbleed"]["brain2_incremental_strict"]
    assert int(res.is_watchlist_alert[hb_mask].sum()) == expected["per_label"]["Heartbleed"]["brain2_incremental_watch"]
    assert int(res.is_strict_alert[inf_mask].sum()) == expected["per_label"]["Infiltration"]["brain2_incremental_strict"]
    assert int(res.is_watchlist_alert[bot_mask].sum()) == expected["per_label"]["Bot"]["brain2_incremental_watch"]


def test_defensive_input_validation_and_sanitization(
    engine: HybridNIDSEngine,
    test_df: pd.DataFrame,
) -> None:
    empty_res = engine.predict_batch(test_df.iloc[:0])
    assert empty_res.n_flows == 0
    assert empty_res.tier_counts() == {"CRITICAL": 0, "HIGH": 0, "LOW": 0, "BENIGN": 0}

    dropped = test_df.iloc[:5].drop(columns=[engine.config.feature_names[0]])
    with pytest.raises(ValueError, match="missing"):
        engine.predict_batch(dropped)

    dirty = test_df.iloc[:5].copy()
    first_col = engine.config.feature_names[0]
    dirty.loc[dirty.index[0], first_col] = np.nan
    dirty.loc[dirty.index[1], first_col] = np.inf

    with pytest.raises(ValueError, match="NaN or Inf"):
        engine.predict_batch(dirty, strict_finite=True)

    clean_res = engine.predict_batch(dirty, strict_finite=False)
    assert clean_res.n_flows == 5
    assert np.isfinite(clean_res.brain1_attack_score).all()
    assert np.isfinite(clean_res.brain2_distance).all()

    single_dict: dict[str, Any] = {col: test_df.iloc[0][col] for col in engine.config.feature_names}
    dict_res = engine.predict_batch(single_dict)
    assert dict_res.n_flows == 1


def test_explainer_alert_cards_and_lazy_init(
    engine: HybridNIDSEngine,
    test_df: pd.DataFrame,
    zeroday_df: pd.DataFrame,
) -> None:
    explainer = AlertExplainer(engine)

    benign_row = test_df[test_df["attack_family"] == "BENIGN"].iloc[[0]]
    benign_card = explainer.explain_single_flow(benign_row)
    assert benign_card["severity"] == "BENIGN"
    assert benign_card["explanation"]["top_reasons"] == []
    assert explainer._tree_explainer is None

    hb_rows = zeroday_df[zeroday_df["raw_label"] == "Heartbleed"]
    hb_res, hb_cards = explainer.explain_alerts(hb_rows, include_watchlist=False, top_k=5)
    assert hb_res.n_flows == 11
    assert len(hb_cards) == 10
    assert explainer._tree_explainer is None
    assert hb_cards[0]["severity"] == "HIGH"
    assert hb_cards[0]["verdict"] == "ANOMALY_SUSPECTED"
    assert len(hb_cards[0]["explanation"]["top_reasons"]) == 5
    pct_sum = sum(r["pct_of_distance_sq"] for r in hb_cards[0]["explanation"]["top_reasons"])
    assert 0.0 < pct_sum <= 100.01

    dos_row = test_df[test_df["attack_family"] == "DoS"].iloc[[0]]
    dos_card = explainer.explain_single_flow(dos_row, top_k=5)
    assert dos_card["severity"] == "CRITICAL"
    assert dos_card["verdict"] == "DoS"
    assert explainer._tree_explainer is not None
    assert dos_card["explanation"]["method"] == "TreeSHAP (Brain 1)"
    assert len(dos_card["explanation"]["top_reasons"]) == 5