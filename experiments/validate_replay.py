"""experiments/validate_replay.py

Replay-based validation for your IDS + proactive warning pipeline.

Goal
----
Simulate realistic attack scenarios WITHOUT generating real attack traffic:
- Replays held-out CICIDS2017 / UNSW-NB15 samples sequentially (time order as stored)
- Runs your trained models (AE anomaly + RF attack-type)
- Produces:
  - alerts JSON (per-window/row)
  - a short text report with anomaly + attack-type metrics

Why this is useful
------------------
- It proves end-to-end behavior (data -> model -> alert) using labeled ground truth.
- It’s safe, reproducible, and thesis/demo friendly.

Usage examples
--------------
CICIDS (first 500 test windows):
  python experiments/validate_replay.py --dataset CICIDS --split test --end 500

UNSW (first 500 rows):
  python experiments/validate_replay.py --dataset UNSW --end 500

Outputs default to results/.
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_fscore_support
from tensorflow.keras.models import load_model


# -----------------------------
# CLI
# -----------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Replay-based validation (CICIDS/UNSW)")
    p.add_argument("--dataset", choices=["CICIDS", "UNSW"], required=True)

    # CICIDS only
    p.add_argument("--split", choices=["train", "val", "test"], default="test")

    # Range of samples to replay
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--end", type=int, default=-1, help="Exclusive end index. -1 = full.")

    # Output
    p.add_argument("--out_alerts", default="results/replay_alerts.json")
    p.add_argument("--out_report", default="results/replay_report.txt")

    # Proactive heuristic (optional)
    p.add_argument("--proactive_window", type=int, default=5)
    p.add_argument("--proactive_min_frac", type=float, default=0.6, help="Trigger proactive if mse > frac*threshold and rising")

    return p.parse_args()


# -----------------------------
# Paths
# -----------------------------


def base_dir() -> str:
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@dataclass(frozen=True)
class CicidsArtifacts:
    ae_path: str
    threshold_path: str
    rf_path: str
    data_dir: str


@dataclass(frozen=True)
class UnswArtifacts:
    ae_path: str
    threshold_path: str
    rf_path: str
    x_base_path: str
    y_path: str
    mse_path: str
    x_hybrid_path: str


def get_cicids_artifacts(root: str) -> CicidsArtifacts:
    return CicidsArtifacts(
        ae_path=os.path.join(root, "models", "autoencoders", "CICIDS", "ae_model.keras"),
        threshold_path=os.path.join(root, "models", "autoencoders", "CICIDS", "ae_threshold.json"),
        rf_path=os.path.join(root, "models", "attack_type_classifiers", "rf_stage2_attack_classifier_cicids.joblib"),
        data_dir=os.path.join(root, "data", "processed", "CICIDS"),
    )


def get_unsw_artifacts(root: str) -> UnswArtifacts:
    return UnswArtifacts(
        ae_path=os.path.join(root, "models", "autoencoders", "UNSW", "ae_unsw_normal_only.keras"),
        threshold_path=os.path.join(root, "models", "autoencoders", "UNSW", "ae_unsw_threshold.json"),
        rf_path=os.path.join(root, "models", "attack_type_classifiers", "rf_unsw_hybrid_v2.joblib"),
        x_base_path=os.path.join(root, "feature_engineering", "base_features", "X_unsw_base.npy"),
        y_path=os.path.join(root, "feature_engineering", "base_features", "y_unsw.npy"),
        mse_path=os.path.join(root, "feature_engineering", "hybrid_features", "mse_unsw_normalAE.npy"),
        x_hybrid_path=os.path.join(root, "feature_engineering", "hybrid_features", "X_hybrid_unsw_v2.npy"),
    )


# -----------------------------
# Helpers
# -----------------------------


def load_threshold(path: str) -> float:
    with open(path, "r", encoding="utf-8") as f:
        obj = json.load(f)
    thr = obj.get("threshold")
    if thr is None:
        raise ValueError(f"No 'threshold' in {path}")
    return float(thr)


def ensure_parent_dir(path: str) -> None:
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)


def decode_label_map(label_map_path: str) -> Dict[int, str]:
    with open(label_map_path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    return {int(k): str(v) for k, v in raw.items()}


def find_benign_id(label_map: Dict[int, str]) -> Optional[int]:
    for k, v in label_map.items():
        if str(v).upper() == "BENIGN":
            return int(k)
    return None


def classification_report_text(y_true: np.ndarray, y_pred: np.ndarray, label_names: Optional[List[str]] = None) -> str:
    # sklearn can accept strings or ints; keep as-is
    return classification_report(
        y_true,
        y_pred,
        labels=None,
        target_names=label_names,
        zero_division=0,
    )


def proactive_signal(mse_history: List[float], threshold: float, window: int, min_frac: float) -> Tuple[bool, float]:
    """Return (triggered, velocity).

    velocity is a simple slope approximation across the buffer.
    """
    if len(mse_history) < max(2, window):
        return False, 0.0
    buf = mse_history[-window:]
    velocity = (buf[-1] - buf[0]) / float(len(buf))
    triggered = (velocity > 0) and (buf[-1] > threshold * min_frac) and (buf[-1] < threshold)
    return triggered, float(velocity)


# -----------------------------
# CICIDS replay
# -----------------------------


def replay_cicids(
    art: CicidsArtifacts,
    split: str,
    start: int,
    end: int,
    proactive_window: int,
    proactive_min_frac: float,
) -> Tuple[List[dict], str]:
    label_map_path = os.path.join(art.data_dir, "label_map.json")
    label_map = decode_label_map(label_map_path)
    benign_id = find_benign_id(label_map)

    x_path = os.path.join(art.data_dir, f"X_{split}.npy")
    y_path = os.path.join(art.data_dir, f"y_{split}.npy")

    X = np.load(x_path)
    y_true = np.load(y_path)

    if end == -1 or end > len(X):
        end = len(X)

    X = X[start:end]
    y_true = y_true[start:end]

    ae = load_model(art.ae_path)
    threshold = load_threshold(art.threshold_path)
    rf = joblib.load(art.rf_path)

    mse_hist: List[float] = []
    alerts: List[dict] = []

    # Predict in modest batches for speed
    batch = 256
    recon = []
    for i in range(0, len(X), batch):
        recon.append(ae.predict(X[i:i + batch], verbose=0))
    X_rec = np.concatenate(recon, axis=0)

    # MSE per window
    mse = np.mean((X - X_rec) ** 2, axis=(1, 2))

    y_pred_full: List[int] = []
    anomaly_pred: List[int] = []
    anomaly_true: List[int] = []

    for i in range(len(X)):
        mse_i = float(mse[i])
        mse_hist.append(mse_i)

        is_anom = mse_i > threshold

        # Ground truth: attack if not BENIGN
        gt_id = int(y_true[i])
        gt_label = label_map.get(gt_id, str(gt_id))
        gt_is_attack = 0
        if benign_id is None:
            gt_is_attack = 0 if gt_label.upper() == "BENIGN" else 1
        else:
            gt_is_attack = 0 if gt_id == benign_id else 1

        pred_id = benign_id if benign_id is not None else 0
        pred_label = "BENIGN"

        # Optional proactive early warning (below threshold but rising)
        proactive, velocity = proactive_signal(mse_hist, threshold, proactive_window, proactive_min_frac)

        risk = "LOW"
        if proactive:
            risk = "PROACTIVE"
        if is_anom:
            risk = "MEDIUM"

        if is_anom:
            flat = X[i].reshape(1, -1)
            pred_id = int(rf.predict(flat)[0])
            pred_label = label_map.get(pred_id, str(pred_id))

        y_pred_full.append(pred_id)
        anomaly_pred.append(1 if (is_anom or proactive) else 0)
        anomaly_true.append(gt_is_attack)

        alerts.append(
            {
                "dataset": "CICIDS",
                "index": int(start + i),
                "mse": mse_i,
                "threshold": float(threshold),
                "anomaly": bool(is_anom),
                "proactive": bool(proactive),
                "velocity": float(velocity),
                "risk_level": risk,
                "predicted_attack": pred_label,
                "ground_truth": gt_label,
            }
        )

    # Reports
    y_pred = np.array(y_pred_full, dtype=int)

    report_lines: List[str] = []
    report_lines.append("=== CICIDS REPLAY REPORT ===")
    report_lines.append(f"Split: {split}")
    report_lines.append(f"Range: [{start}, {end})  (N={len(X)})")
    report_lines.append(f"AE threshold: {threshold:.8f}")
    report_lines.append("")

    # Anomaly-vs-attack (binary)
    p, r, f1, _ = precision_recall_fscore_support(anomaly_true, anomaly_pred, average="binary", zero_division=0)
    cm = confusion_matrix(anomaly_true, anomaly_pred, labels=[0, 1])
    report_lines.append("[Binary] Attack vs Not-Attack (using anomaly OR proactive as positive)")
    report_lines.append(f"Precision: {p:.4f}  Recall: {r:.4f}  F1: {f1:.4f}")
    report_lines.append(f"Confusion Matrix [[TN, FP],[FN, TP]]: {cm.tolist()}")
    report_lines.append("")

    # Multi-class classification (BENIGN + attacks)
    # Provide stable label order if available
    ordered_ids = sorted(label_map.keys())
    target_names = [label_map[i] for i in ordered_ids]
    report_lines.append("[Multiclass] Predicted label (RF on anomalies, else BENIGN)")
    report_lines.append(
        classification_report(
            y_true,
            y_pred,
            labels=ordered_ids,
            target_names=target_names,
            zero_division=0,
        )
    )

    return alerts, "\n".join(report_lines)


# -----------------------------
# UNSW replay
# -----------------------------


def replay_unsw(
    art: UnswArtifacts,
    start: int,
    end: int,
) -> Tuple[List[dict], str]:
    X_base = np.load(art.x_base_path)
    y_true = np.load(art.y_path, allow_pickle=True)
    mse = np.load(art.mse_path)
    X_hybrid = np.load(art.x_hybrid_path)

    threshold = load_threshold(art.threshold_path)
    rf = joblib.load(art.rf_path)

    if end == -1 or end > len(X_base):
        end = len(X_base)

    X_base = X_base[start:end]
    y_true = y_true[start:end]
    mse = mse[start:end]
    X_hybrid = X_hybrid[start:end]

    alerts: List[dict] = []

    y_pred: List[str] = []
    anomaly_pred: List[int] = []
    anomaly_true: List[int] = []

    for i in range(len(X_base)):
        mse_i = float(mse[i])
        is_anom = mse_i > threshold

        gt_label = str(y_true[i])
        gt_is_attack = 0 if gt_label.upper() == "BENIGN" else 1

        pred_label = "BENIGN"
        if is_anom:
            pred_label = str(rf.predict(X_hybrid[i].reshape(1, -1))[0])

        y_pred.append(pred_label)
        anomaly_pred.append(1 if is_anom else 0)
        anomaly_true.append(gt_is_attack)

        risk = "LOW" if not is_anom else "MEDIUM"

        alerts.append(
            {
                "dataset": "UNSW",
                "index": int(start + i),
                "mse": mse_i,
                "threshold": float(threshold),
                "anomaly": bool(is_anom),
                "risk_level": risk,
                "predicted_attack": pred_label,
                "ground_truth": gt_label,
            }
        )

    report_lines: List[str] = []
    report_lines.append("=== UNSW REPLAY REPORT ===")
    report_lines.append(f"Range: [{start}, {end})  (N={len(X_base)})")
    report_lines.append(f"AE threshold: {threshold:.8f}")
    report_lines.append("")

    p, r, f1, _ = precision_recall_fscore_support(anomaly_true, anomaly_pred, average="binary", zero_division=0)
    cm = confusion_matrix(anomaly_true, anomaly_pred, labels=[0, 1])
    report_lines.append("[Binary] Attack vs Not-Attack (using anomaly as positive)")
    report_lines.append(f"Precision: {p:.4f}  Recall: {r:.4f}  F1: {f1:.4f}")
    report_lines.append(f"Confusion Matrix [[TN, FP],[FN, TP]]: {cm.tolist()}")
    report_lines.append("")

    report_lines.append("[Multiclass] Predicted label (RF on anomalies, else BENIGN)")
    report_lines.append(classification_report(np.array(y_true, dtype=str), np.array(y_pred, dtype=str), zero_division=0))

    return alerts, "\n".join(report_lines)


# -----------------------------
# Main
# -----------------------------


def main() -> None:
    args = parse_args()
    root = base_dir()

    ensure_parent_dir(os.path.join(root, args.out_alerts))
    ensure_parent_dir(os.path.join(root, args.out_report))

    if args.dataset == "CICIDS":
        art = get_cicids_artifacts(root)
        alerts, report = replay_cicids(
            art=art,
            split=args.split,
            start=args.start,
            end=args.end,
            proactive_window=args.proactive_window,
            proactive_min_frac=args.proactive_min_frac,
        )
    else:
        art = get_unsw_artifacts(root)
        alerts, report = replay_unsw(
            art=art,
            start=args.start,
            end=args.end,
        )

    # Save outputs
    out_alerts_path = os.path.join(root, args.out_alerts)
    out_report_path = os.path.join(root, args.out_report)

    with open(out_alerts_path, "w", encoding="utf-8") as f:
        json.dump(alerts, f, indent=2)

    with open(out_report_path, "w", encoding="utf-8") as f:
        f.write(report)

    print(f"[OK] Alerts saved: {out_alerts_path} (N={len(alerts)})")
    print(f"[OK] Report saved: {out_report_path}")


if __name__ == "__main__":
    main()
