from collections.abc import Mapping, Sequence
from typing import Any
import time
import numpy as np
import pandas as pd
import shap

from src.engine import BatchInferenceResult, HybridNIDSEngine


def _to_3d_shap(raw_sv: Any, n_classes: int) -> np.ndarray:
    if isinstance(raw_sv, list):
        return np.stack([np.asarray(a, dtype=np.float64) for a in raw_sv], axis=-1)
    arr = np.asarray(raw_sv, dtype=np.float64)
    if arr.ndim == 3 and arr.shape[-1] == n_classes:
        return arr
    if arr.ndim == 3 and arr.shape[0] == n_classes:
        return np.transpose(arr, (1, 2, 0))
    raise ValueError(f"Unexpected SHAP output shape: {arr.shape}")


class AlertExplainer:
    def __init__(self, engine: HybridNIDSEngine) -> None:
        self.engine = engine
        self.config = engine.config
        self._tree_explainer: shap.TreeExplainer | None = None
        self._base_values: np.ndarray | None = None

    @property
    def tree_explainer(self) -> shap.TreeExplainer:
        if self._tree_explainer is None:
            self._tree_explainer = shap.TreeExplainer(self.engine.brain1_model)
            self._base_values = np.asarray(
                self._tree_explainer.expected_value, dtype=np.float64
            ).reshape(-1)
        return self._tree_explainer

    @property
    def base_values(self) -> np.ndarray:
        _ = self.tree_explainer
        assert self._base_values is not None
        return self._base_values

    def explain_brain2_vector(
        self,
        x_scaled: np.ndarray,
        x_raw: np.ndarray,
        *,
        cluster_id: int | None = None,
        distance: float | None = None,
        top_k: int = 5,
    ) -> dict[str, Any]:
        x_s = np.asarray(x_scaled, dtype=np.float64)
        x_r = np.asarray(x_raw, dtype=np.float64)
        centers = self.engine.brain2_centers

        if cluster_id is None or distance is None:
            dists = np.linalg.norm(centers - x_s[None, :], axis=1)
            cluster_id = int(np.argmin(dists))
            distance = float(dists[cluster_id])

        diff = x_s - centers[cluster_id]
        sq_contrib = diff ** 2
        total_sq = float(np.sum(sq_contrib))
        pct_contrib = (sq_contrib / max(total_sq, 1e-12)) * 100.0

        order = np.argsort(sq_contrib)[::-1][:top_k]
        feature_names = self.config.feature_names
        drivers = [
            {
                "feature": feature_names[i],
                "pct_of_distance_sq": round(float(pct_contrib[i]), 2),
                "z_deviation": round(float(diff[i]), 3),
                "direction": "HIGH" if diff[i] >= 0.0 else "LOW",
                "raw_value": round(float(x_r[i]), 4),
            }
            for i in order
        ]
        return {
            "method": "Exact Centroid Distance Attribution (Brain 2)",
            "nearest_benign_cluster": int(cluster_id),
            "strict_threshold_ratio": round(
                float(distance / self.config.brain2_strict_threshold), 3
            ),
            "top_reasons": drivers,
        }

    def _build_brain1_explanation(
        self,
        sv_row: np.ndarray,
        x_raw: np.ndarray,
        class_id: int,
        top_k: int,
    ) -> dict[str, Any]:
        order = np.argsort(np.abs(sv_row))[::-1][:top_k]
        feature_names = self.config.feature_names
        return {
            "method": "TreeSHAP (Brain 1)",
            "base_log_odds": round(float(self.base_values[class_id]), 4),
            "top_reasons": [
                {
                    "feature": feature_names[i],
                    "shap_log_odds": round(float(sv_row[i]), 4),
                    "raw_value": round(float(x_raw[i]), 4),
                    "effect": "PUSHES_ATTACK" if sv_row[i] >= 0.0 else "PUSHES_BENIGN",
                }
                for i in order
            ],
        }

    def explain_single_flow(
        self,
        flow: pd.DataFrame | Mapping[str, Any],
        *,
        top_k: int = 5,
        strict_finite: bool = False,
    ) -> dict[str, Any]:
        x_b1, x_b2 = self.engine.transform_features(flow, strict_finite=strict_finite)
        if x_b1.shape[0] != 1:
            raise ValueError(f"explain_single_flow expects exactly 1 flow, got {x_b1.shape[0]}.")

        res = self.engine.score_arrays(x_b1, x_b2)
        severity = str(res.severities[0])
        verdict = str(res.verdicts[0])

        if severity == "CRITICAL":
            class_id = int(res.brain1_pred_id[0])
            sv_3d = _to_3d_shap(
                self.tree_explainer.shap_values(x_b1),
                len(self.config.known_classes),
            )
            explanation = self._build_brain1_explanation(sv_3d[0, :, class_id], x_b1[0], class_id, top_k)
        elif severity in ("HIGH", "LOW"):
            explanation = self.explain_brain2_vector(
                x_b2[0],
                x_b1[0],
                cluster_id=int(res.brain2_nearest_cluster[0]),
                distance=float(res.brain2_distance[0]),
                top_k=top_k,
            )
        else:
            explanation = {"method": "None (Cleared both brains)", "top_reasons": []}

        return {
            "severity": severity,
            "verdict": verdict,
            "brain1_attack_score": round(float(res.brain1_attack_score[0]), 6),
            "brain2_distance": round(float(res.brain2_distance[0]), 6),
            "explanation": explanation,
        }

    def explain_alerts(
        self,
        flows: pd.DataFrame | Sequence[Mapping[str, Any]],
        *,
        include_watchlist: bool = False,
        top_k: int = 5,
        max_alerts: int | None = None,
        strict_finite: bool = False,
    ) -> tuple[BatchInferenceResult, list[dict[str, Any]]]:
        t0 = time.perf_counter()
        df = self.engine.prepare_dataframe(flows, strict_finite=strict_finite)
        if len(df) == 0:
            empty = np.empty((0, len(self.config.feature_names)), dtype=np.float32)
            return self.engine.score_arrays(empty, empty), []

        x_b1 = np.asarray(self.engine.brain1_preprocessor.transform(df), dtype=np.float32)
        prep1_sec = time.perf_counter() - t0
        t1 = time.perf_counter()
        x_b2 = np.asarray(self.engine.brain2_preprocessor.transform(df), dtype=np.float32)
        prep2_sec = time.perf_counter() - t1

        res = self.engine.score_arrays(x_b1, x_b2)
        res.brain1_sec += prep1_sec
        res.brain2_sec += prep2_sec
        res.total_sec = res.brain1_sec + res.brain2_sec

        alert_mask = res.is_watchlist_alert if include_watchlist else res.is_strict_alert
        alert_indices = np.flatnonzero(alert_mask)
        if max_alerts is not None:
            alert_indices = alert_indices[:max_alerts]

        if len(alert_indices) == 0:
            return res, []

        crit_positions = [pos for pos, idx in enumerate(alert_indices) if res.severities[idx] == "CRITICAL"]
        crit_indices = alert_indices[crit_positions]
        crit_shap_map: dict[int, np.ndarray] = {}
        if len(crit_indices) > 0:
            sv_crit = _to_3d_shap(
                self.tree_explainer.shap_values(x_b1[crit_indices]),
                len(self.config.known_classes),
            )
            for local_i, row_idx in enumerate(crit_indices):
                class_id = int(res.brain1_pred_id[row_idx])
                crit_shap_map[int(row_idx)] = sv_crit[local_i, :, class_id]

        cards: list[dict[str, Any]] = []
        for idx in alert_indices:
            row_i = int(idx)
            severity = str(res.severities[row_i])
            if severity == "CRITICAL":
                explanation = self._build_brain1_explanation(
                    crit_shap_map[row_i],
                    x_b1[row_i],
                    int(res.brain1_pred_id[row_i]),
                    top_k,
                )
            else:
                explanation = self.explain_brain2_vector(
                    x_b2[row_i],
                    x_b1[row_i],
                    cluster_id=int(res.brain2_nearest_cluster[row_i]),
                    distance=float(res.brain2_distance[row_i]),
                    top_k=top_k,
                )

            cards.append(
                {
                    "row_index": row_i,
                    "severity": severity,
                    "verdict": str(res.verdicts[row_i]),
                    "brain1_attack_score": round(float(res.brain1_attack_score[row_i]), 6),
                    "brain2_distance": round(float(res.brain2_distance[row_i]), 6),
                    "explanation": explanation,
                }
            )

        return res, cards