from __future__ import annotations

import json
import os
import time
from typing import Dict, Optional, Tuple

import joblib
import numpy as np
from tensorflow.keras.models import load_model

from siem_web.predictors.types import Prediction


def _load_threshold(path: str) -> float:
    with open(path, "r", encoding="utf-8") as f:
        obj = json.load(f)
    thr = obj.get("threshold")
    if thr is None:
        raise ValueError(f"No 'threshold' in {path}")
    return float(thr)


def _mse(x: np.ndarray, x_rec: np.ndarray) -> np.ndarray:
    # mean over all axes except batch axis
    axes = tuple(range(1, x.ndim))
    return np.mean((x - x_rec) ** 2, axis=axes)


class CicidsNetworkPredictor:
    """CICIDS2017 network log predictor.

    Expected payload:
      {"window": [[...],[...],...], "timestamp": "..."}

    Uses:
      - AE: models/autoencoders/CICIDS/ae_model.keras
      - threshold: models/autoencoders/CICIDS/ae_threshold.json
      - RF: models/attack_type_classifiers/rf_stage2_attack_classifier_cicids.joblib
      - label map: data/processed/CICIDS/label_map.json
    """

    def __init__(self, root_dir: str):
        self.root_dir = root_dir
        self._ae = None
        self._thr = None
        self._rf = None
        self._label_map = None

    def _ensure_loaded(self) -> None:
        if self._ae is not None:
            return

        ae_path = os.path.join(self.root_dir, "models", "autoencoders", "CICIDS", "ae_model.keras")
        thr_path = os.path.join(self.root_dir, "models", "autoencoders", "CICIDS", "ae_threshold.json")
        rf_path = os.path.join(self.root_dir, "models", "attack_type_classifiers", "rf_stage2_attack_classifier_cicids.joblib")
        label_map_path = os.path.join(self.root_dir, "data", "processed", "CICIDS", "label_map.json")

        self._ae = load_model(ae_path)
        self._thr = _load_threshold(thr_path)
        self._rf = joblib.load(rf_path)

        with open(label_map_path, "r", encoding="utf-8") as f:
            self._label_map = {int(k): str(v) for k, v in json.load(f).items()}

    def predict(self, payload: Dict) -> Prediction:
        self._ensure_loaded()

        ts = str(payload.get("timestamp") or "")
        window = payload.get("window")
        if window is None:
            raise ValueError("CICIDS expects payload.window (T x F)")

        X = np.array(window, dtype=np.float32)
        if X.ndim != 2:
            raise ValueError("payload.window must be 2D: (T, F)")

        Xb = X[None, :, :]  # (1,T,F)
        X_rec = self._ae.predict(Xb, verbose=0)
        mse_val = float(_mse(Xb, X_rec)[0])

        anomaly = mse_val > float(self._thr)
        attack_type = "BENIGN"
        confidence = 0.5

        if anomaly:
            flat = Xb.reshape(1, -1)
            pred_id = int(self._rf.predict(flat)[0])
            attack_type = self._label_map.get(pred_id, str(pred_id))
            confidence = 0.85

        risk = "LOW"
        if anomaly:
            risk = "MEDIUM"

        return Prediction(
            id=str(int(time.time() * 1000)),
            timestamp=ts,
            source="network_cicids",
            anomaly=bool(anomaly),
            risk_level=risk,
            attack_type=attack_type,
            confidence=float(confidence),
            details={"mse": mse_val, "threshold": float(self._thr), "ground_truth": payload.get("ground_truth")},
        )


class UnswNetworkPredictor:
    """UNSW-NB15 network log predictor (hybrid v2).

    Expected payload:
      {"features": [...], "timestamp": "..."}

    Uses:
      - AE: models/autoencoders/UNSW/ae_unsw_normal_only.keras (dense AE on base features)
      - threshold: models/autoencoders/UNSW/ae_unsw_threshold.json
      - RF: models/attack_type_classifiers/rf_unsw_hybrid_v2.joblib (base + mse)

    This supports *real-time* by computing mse on the incoming feature vector
    and then building hybrid = [features..., mse].
    """

    def __init__(self, root_dir: str):
        self.root_dir = root_dir
        self._ae = None
        self._thr = None
        self._rf = None

    def _ensure_loaded(self) -> None:
        if self._ae is not None:
            return

        ae_path = os.path.join(self.root_dir, "models", "autoencoders", "UNSW", "ae_unsw_normal_only.keras")
        thr_path = os.path.join(self.root_dir, "models", "autoencoders", "UNSW", "ae_unsw_threshold.json")
        rf_path = os.path.join(self.root_dir, "models", "attack_type_classifiers", "rf_unsw_hybrid_v2.joblib")

        self._ae = load_model(ae_path)
        self._thr = _load_threshold(thr_path)
        self._rf = joblib.load(rf_path)

    def predict(self, payload: Dict) -> Prediction:
        self._ensure_loaded()

        ts = str(payload.get("timestamp") or "")
        feats = payload.get("features")
        if feats is None:
            raise ValueError("UNSW expects payload.features (1D)")

        x = np.array(feats, dtype=np.float32)
        if x.ndim != 1:
            raise ValueError("payload.features must be 1D: (F,)")

        xb = x[None, :]  # (1,F)
        x_rec = self._ae.predict(xb, verbose=0)
        mse_val = float(np.mean((xb - x_rec) ** 2, axis=1)[0])

        anomaly = mse_val > float(self._thr)
        attack_type = "BENIGN"
        confidence = 0.5

        if anomaly:
            hybrid = np.hstack([x, np.array([mse_val], dtype=np.float32)])
            attack_type = str(self._rf.predict(hybrid.reshape(1, -1))[0])
            confidence = 0.85

        risk = "LOW"
        if anomaly:
            risk = "MEDIUM"

        return Prediction(
            id=str(int(time.time() * 1000)),
            timestamp=ts,
            source="network_unsw",
            anomaly=bool(anomaly),
            risk_level=risk,
            attack_type=attack_type,
            confidence=float(confidence),
            details={"mse": mse_val, "threshold": float(self._thr), "ground_truth": payload.get("ground_truth")},
        )
