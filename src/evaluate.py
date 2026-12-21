from pathlib import Path
from typing import Any
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)
from src.preprocess import KNOWN_CLASSES


EXPERIMENT_LOG_CSV = Path("reports/experiment_log.csv")
LOG_COLUMNS = [
    "Exp ID",
    "Model",
    "Pipeline",
    "Balancing Strategy",
    "Split",
    "Macro-F1",
    "Attack Recall",
    "Attack Precision",
    "Benign FPR",
    "PR-AUC",
    "Train Seconds",
    "ms per 1k Flows",
    "Notes",
]


def predict_with_attack_threshold(y_proba: np.ndarray, threshold: float) -> np.ndarray:
    proba = np.asarray(y_proba, dtype=np.float64)
    attack_score = np.clip(1.0 - proba[:, 0], 0.0, 1.0)
    best_attack_class = np.argmax(proba[:, 1:], axis=1) + 1
    return np.where(attack_score >= threshold, best_attack_class, 0).astype(np.int64)


def evaluate_multiclass(
    exp_id: str,
    model_name: str,
    pipeline_label: str,
    balancing: str,
    split_name: str,
    y_true_family: np.ndarray,
    y_true_binary: np.ndarray,
    y_pred_family: np.ndarray,
    y_proba: np.ndarray,
    metadata: pd.DataFrame,
    train_seconds: float,
    predict_seconds: float,
    notes: str = "",
) -> dict[str, Any]:
    y_true_fam = np.asarray(y_true_family, dtype=np.int64)
    y_true_bin = np.asarray(y_true_binary, dtype=np.int64)
    y_pred_fam = np.asarray(y_pred_family, dtype=np.int64)
    proba = np.asarray(y_proba, dtype=np.float64)

    y_pred_bin = (y_pred_fam != 0).astype(np.int64)
    attack_score = np.clip(1.0 - proba[:, 0], 0.0, 1.0)

    cm_bin = confusion_matrix(y_true_bin, y_pred_bin, labels=[0, 1])
    tn, fp, fn, tp = int(cm_bin[0, 0]), int(cm_bin[0, 1]), int(cm_bin[1, 0]), int(cm_bin[1, 1])

    benign_fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    attack_recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    attack_precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    attack_f1 = (
        float(2.0 * attack_precision * attack_recall / (attack_precision + attack_recall))
        if (attack_precision + attack_recall) > 0
        else 0.0
    )

    pr_auc = float(average_precision_score(y_true_bin, attack_score))
    roc_auc = float(roc_auc_score(y_true_bin, attack_score))
    macro_f1 = float(f1_score(y_true_fam, y_pred_fam, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true_fam, y_pred_fam, average="weighted", zero_division=0))

    class_indices = list(range(len(KNOWN_CLASSES)))
    p_arr, r_arr, f1_arr, sup_arr = precision_recall_fscore_support(
        y_true_fam,
        y_pred_fam,
        labels=class_indices,
        zero_division=0,
    )
    p_vals = np.asarray(p_arr, dtype=np.float64)
    r_vals = np.asarray(r_arr, dtype=np.float64)
    f1_vals = np.asarray(f1_arr, dtype=np.float64)
    sup_vals = np.asarray(sup_arr, dtype=np.int64)

    per_class: dict[str, dict[str, Any]] = {}
    for idx, cls_name in enumerate(KNOWN_CLASSES):
        per_class[cls_name] = {
            "precision": round(float(p_vals[idx]), 4),
            "recall": round(float(r_vals[idx]), 4),
            "f1": round(float(f1_vals[idx]), 4),
            "support": int(sup_vals[idx]),
        }

    raw_labels = metadata["raw_label"].astype(str).to_numpy()
    per_raw_label: dict[str, dict[str, Any]] = {}
    for label_name in sorted(set(raw_labels.tolist())):
        if label_name == "BENIGN":
            continue
        mask = raw_labels == label_name
        per_raw_label[label_name] = {
            "support": int(np.sum(mask)),
            "binary_detection_recall": round(float(np.mean(y_pred_bin[mask] == 1)), 4),
            "family_match_recall": round(float(np.mean(y_pred_fam[mask] == y_true_fam[mask])), 4),
        }

    n_rows = max(len(y_true_bin), 1)
    ms_per_1k = float((predict_seconds / n_rows) * 1_000_000.0)

    return {
        "exp_id": exp_id,
        "model": model_name,
        "pipeline": pipeline_label,
        "balancing": balancing,
        "split": split_name,
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "attack_precision": round(attack_precision, 4),
        "attack_recall": round(attack_recall, 4),
        "attack_f1": round(attack_f1, 4),
        "benign_fpr": round(benign_fpr, 5),
        "pr_auc": round(pr_auc, 4),
        "roc_auc": round(roc_auc, 4),
        "binary_confusion": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "train_seconds": round(float(train_seconds), 2),
        "ms_per_1k_flows": round(ms_per_1k, 3),
        "notes": notes,
        "per_class": per_class,
        "per_raw_label": per_raw_label,
    }


def upsert_experiment_log_csv(
    new_rows: list[dict[str, Any]],
    csv_path: Path = EXPERIMENT_LOG_CSV,
) -> pd.DataFrame:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    if csv_path.exists():
        existing_df = pd.read_csv(csv_path)
    else:
        existing_df = pd.DataFrame(columns=LOG_COLUMNS)

    new_df = pd.DataFrame(new_rows, columns=LOG_COLUMNS)
    combined = pd.concat([existing_df, new_df], ignore_index=True)
    combined = combined.drop_duplicates(subset=["Exp ID", "Split"], keep="last").reset_index(drop=True)
    combined.to_csv(csv_path, index=False)
    return combined


def save_confusion_matrix_plot(
    y_true_family: np.ndarray,
    y_pred_family: np.ndarray,
    title: str,
    out_path: Path,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    indices = list(range(len(KNOWN_CLASSES)))
    cm = confusion_matrix(y_true_family, y_pred_family, labels=indices)
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm.astype(np.float64), np.where(row_sums == 0, 1, row_sums))

    fig, ax = plt.subplots(figsize=(8.5, 6.5))
    im = ax.imshow(cm_norm, interpolation="nearest", cmap="Blues", vmin=0.0, vmax=1.0)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Row Recall")
    ax.set_xticks(indices)
    ax.set_yticks(indices)
    ax.set_xticklabels(KNOWN_CLASSES, rotation=30, ha="right")
    ax.set_yticklabels(KNOWN_CLASSES)
    ax.set_xlabel("Predicted Family")
    ax.set_ylabel("True Family")
    ax.set_title(title)

    for i in range(len(KNOWN_CLASSES)):
        for j in range(len(KNOWN_CLASSES)):
            text_color = "white" if cm_norm[i, j] > 0.55 else "black"
            ax.text(
                j,
                i,
                f"{cm_norm[i, j] * 100.0:.1f}%\n({int(cm[i, j]):,})",
                ha="center",
                va="center",
                color=text_color,
                fontsize=8,
            )

    plt.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)