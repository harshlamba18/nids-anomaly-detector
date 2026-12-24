from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import time
from typing import Any

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

from src.config import NIDSConfig, load_nids_config


SEVERITY_TIERS: tuple[str, ...] = ("CRITICAL", "HIGH", "LOW", "BENIGN")


@dataclass
class BatchInferenceResult:
    n_flows: int
    severities: np.ndarray
    verdicts: np.ndarray
    brain1_pred_id: np.ndarray
    brain1_attack_score: np.ndarray
    brain2_distance: np.ndarray
    brain2_nearest_cluster: np.ndarray
    is_brain1_alert: np.ndarray
    is_brain2_strict: np.ndarray
    is_brain2_watchlist: np.ndarray
    is_strict_alert: np.ndarray
    is_watchlist_alert: np.ndarray
    brain1_sec: float
    brain2_sec: float
    total_sec: float

    @property
    def brain1_ms_per_1k(self) -> float:
        return (self.brain1_sec / max(self.n_flows, 1)) * 1e6

    @property
    def brain2_ms_per_1k(self) -> float:
        return (self.brain2_sec / max(self.n_flows, 1)) * 1e6

    @property
    def total_ms_per_1k(self) -> float:
        return (self.total_sec / max(self.n_flows, 1)) * 1e6

    @property
    def flows_per_sec(self) -> float:
        return self.n_flows / max(self.total_sec, 1e-9)

    def tier_counts(self) -> dict[str, int]:
        counts = {tier: 0 for tier in SEVERITY_TIERS}
        if self.n_flows == 0:
            return counts
        unique, freqs = np.unique(self.severities, return_counts=True)
        for label, freq in zip(unique, freqs):
            counts[str(label)] = int(freq)
        return counts

    def to_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "severity": self.severities,
                "verdict": self.verdicts,
                "brain1_pred_id": self.brain1_pred_id,
                "brain1_attack_score": self.brain1_attack_score,
                "brain2_distance": self.brain2_distance,
                "brain2_nearest_cluster": self.brain2_nearest_cluster,
                "is_strict_alert": self.is_strict_alert,
                "is_watchlist_alert": self.is_watchlist_alert,
            }
        )


class HybridNIDSEngine:
    def __init__(self, config: NIDSConfig | None = None) -> None:
        self.config = config if config is not None else load_nids_config()
        self.config.validate_artifacts()

        self.brain1_preprocessor = joblib.load(self.config.brain1_preprocessor_path)
        self.brain2_preprocessor = joblib.load(self.config.brain2_preprocessor_path)

        self.brain1_model = xgb.XGBClassifier(device="cpu")
        self.brain1_model.load_model(str(self.config.brain1_model_path))

        self.brain2_model = joblib.load(self.config.brain2_model_path)
        self.brain2_centers = np.asarray(self.brain2_model.cluster_centers_, dtype=np.float64)
        self._class_names = np.asarray(self.config.known_classes, dtype=object)

    def prepare_dataframe(
        self,
        flows: pd.DataFrame | Mapping[str, Any] | Sequence[Mapping[str, Any]],
        *,
        strict_finite: bool = False,
    ) -> pd.DataFrame:
        if isinstance(flows, pd.DataFrame):
            df = flows
        elif isinstance(flows, Mapping):
            df = pd.DataFrame([dict(flows)])
        else:
            df = pd.DataFrame([dict(row) for row in flows])

        missing = [col for col in self.config.feature_names if col not in df.columns]
        if missing:
            preview = missing[:5]
            raise ValueError(
                f"Input is missing {len(missing)} required feature columns (first 5: {preview})"
            )

        if len(df) == 0:
            return df

        feat_cols = list(self.config.feature_names)
        values = df[feat_cols].to_numpy(dtype=np.float64, copy=False)
        if not np.isfinite(values).all():
            if strict_finite:
                raise ValueError("Input contains NaN or Inf values in feature columns.")
            sanitized = df.copy()
            clean_vals = np.where(np.isfinite(values), values, 0.0)
            sanitized[feat_cols] = clean_vals
            return sanitized
        return df

    def transform_features(
        self,
        flows: pd.DataFrame | Mapping[str, Any] | Sequence[Mapping[str, Any]],
        *,
        strict_finite: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        df = self.prepare_dataframe(flows, strict_finite=strict_finite)
        n_feat = len(self.config.feature_names)
        if len(df) == 0:
            empty = np.empty((0, n_feat), dtype=np.float32)
            return empty, empty.copy()

        x_b1 = np.asarray(self.brain1_preprocessor.transform(df), dtype=np.float32)
        x_b2 = np.asarray(self.brain2_preprocessor.transform(df), dtype=np.float32)
        return x_b1, x_b2

    def score_arrays(self, x_b1: np.ndarray, x_b2: np.ndarray) -> BatchInferenceResult:
        n_flows = int(x_b1.shape[0])
        if n_flows == 0:
            empty_str = np.empty(0, dtype=object)
            empty_int = np.empty(0, dtype=np.int64)
            empty_flt = np.empty(0, dtype=np.float64)
            empty_bool = np.empty(0, dtype=bool)
            return BatchInferenceResult(
                n_flows=0,
                severities=empty_str,
                verdicts=empty_str.copy(),
                brain1_pred_id=empty_int,
                brain1_attack_score=empty_flt,
                brain2_distance=empty_flt.copy(),
                brain2_nearest_cluster=empty_int.copy(),
                is_brain1_alert=empty_bool,
                is_brain2_strict=empty_bool.copy(),
                is_brain2_watchlist=empty_bool.copy(),
                is_strict_alert=empty_bool.copy(),
                is_watchlist_alert=empty_bool.copy(),
                brain1_sec=0.0,
                brain2_sec=0.0,
                total_sec=0.0,
            )

        t0 = time.perf_counter()
        proba = np.asarray(self.brain1_model.predict_proba(x_b1), dtype=np.float64)
        brain1_sec = time.perf_counter() - t0

        t1 = time.perf_counter()
        dists_all = np.asarray(self.brain2_model.transform(x_b2), dtype=np.float64)
        nearest_cluster = np.argmin(dists_all, axis=1).astype(np.int64)
        b2_dist = dists_all[np.arange(n_flows), nearest_cluster]
        brain2_sec = time.perf_counter() - t1

        atk_score = np.clip(1.0 - proba[:, 0], 0.0, 1.0)
        best_atk_id = np.argmax(proba[:, 1:], axis=1) + 1

        is_b1 = atk_score >= self.config.brain1_threshold
        b1_pred_id = np.where(is_b1, best_atk_id, 0).astype(np.int64)

        is_b2_strict = b2_dist >= self.config.brain2_strict_threshold
        is_b2_watch = b2_dist >= self.config.brain2_watchlist_threshold

        severities = np.where(
            is_b1,
            "CRITICAL",
            np.where(is_b2_strict, "HIGH", np.where(is_b2_watch, "LOW", "BENIGN")),
        ).astype(object)

        b1_verdicts = self._class_names[b1_pred_id]
        verdicts = np.where(
            is_b1,
            b1_verdicts,
            np.where(
                is_b2_strict,
                "ANOMALY_SUSPECTED",
                np.where(is_b2_watch, "WATCHLIST", "BENIGN"),
            ),
        ).astype(object)

        return BatchInferenceResult(
            n_flows=n_flows,
            severities=severities,
            verdicts=verdicts,
            brain1_pred_id=b1_pred_id,
            brain1_attack_score=atk_score,
            brain2_distance=b2_dist,
            brain2_nearest_cluster=nearest_cluster,
            is_brain1_alert=is_b1,
            is_brain2_strict=is_b2_strict,
            is_brain2_watchlist=is_b2_watch,
            is_strict_alert=is_b1 | is_b2_strict,
            is_watchlist_alert=is_b1 | is_b2_watch,
            brain1_sec=brain1_sec,
            brain2_sec=brain2_sec,
            total_sec=brain1_sec + brain2_sec,
        )

    def predict_batch(
        self,
        flows: pd.DataFrame | Mapping[str, Any] | Sequence[Mapping[str, Any]],
        *,
        strict_finite: bool = False,
    ) -> BatchInferenceResult:
        t0 = time.perf_counter()
        df = self.prepare_dataframe(flows, strict_finite=strict_finite)
        if len(df) == 0:
            empty = np.empty((0, len(self.config.feature_names)), dtype=np.float32)
            return self.score_arrays(empty, empty)

        x_b1 = np.asarray(self.brain1_preprocessor.transform(df), dtype=np.float32)
        prep1_sec = time.perf_counter() - t0

        t1 = time.perf_counter()
        x_b2 = np.asarray(self.brain2_preprocessor.transform(df), dtype=np.float32)
        prep2_sec = time.perf_counter() - t1

        res = self.score_arrays(x_b1, x_b2)
        res.brain1_sec += prep1_sec
        res.brain2_sec += prep2_sec
        res.total_sec = res.brain1_sec + res.brain2_sec
        return res