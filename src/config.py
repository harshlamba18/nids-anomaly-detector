from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any


DEFAULT_REPO_ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class NIDSConfig:
    repo_root: Path
    brain1_exp_id: str
    brain1_model_path: Path
    brain1_preprocessor_path: Path
    brain1_threshold: float
    known_classes: tuple[str, ...]
    brain2_exp_id: str
    brain2_model_name: str
    brain2_detector_type: str
    brain2_model_path: Path
    brain2_preprocessor_path: Path
    brain2_strict_threshold: float
    brain2_watchlist_threshold: float
    feature_names: tuple[str, ...]

    @property
    def class_to_id(self) -> dict[str, int]:
        return {name: idx for idx, name in enumerate(self.known_classes)}

    def validate_artifacts(self) -> None:
        required = (
            self.brain1_model_path,
            self.brain1_preprocessor_path,
            self.brain2_model_path,
            self.brain2_preprocessor_path,
        )
        missing = [str(p) for p in required if not p.is_file()]
        if missing:
            raise FileNotFoundError(f"Missing model artifacts: {missing}")


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_nids_config(repo_root: Path | str | None = None) -> NIDSConfig:
    root = Path(repo_root).resolve() if repo_root is not None else DEFAULT_REPO_ROOT
    reports_dir = root / "reports"

    b1 = _read_json(reports_dir / "brain1_config.json")
    b2 = _read_json(reports_dir / "brain2_config.json")
    feat = _read_json(reports_dir / "feature_selection_summary.json")

    return NIDSConfig(
        repo_root=root,
        brain1_exp_id=str(b1["winner_exp_id"]),
        brain1_model_path=root / b1["model_file"],
        brain1_preprocessor_path=root / b1["preprocessor_file"],
        brain1_threshold=float(b1["attack_probability_threshold"]),
        known_classes=tuple(str(c) for c in b1["known_classes"]),
        brain2_exp_id=str(b2["winner_exp_id"]),
        brain2_model_name=str(b2["model_name"]),
        brain2_detector_type=str(b2["detector_type"]),
        brain2_model_path=root / b2["model_file"],
        brain2_preprocessor_path=root / b2["preprocessor_file"],
        brain2_strict_threshold=float(b2["anomaly_threshold_strict_0_5pct_fpr"]),
        brain2_watchlist_threshold=float(b2["anomaly_threshold_watchlist_1_0pct_fpr"]),
        feature_names=tuple(str(c) for c in feat["selected_features"]),
    )