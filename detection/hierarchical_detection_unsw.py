import os
import json
import numpy as np
import joblib
from collections import Counter

import argparse

# =========================================================
# CLI ARGUMENTS
# =========================================================
parser = argparse.ArgumentParser()
parser.add_argument("--input", help="Path to input data (not yet fully dynamic)")
parser.add_argument("--output", help="Path to save alerts")
args_cli = parser.parse_args()

# =========================================================
# PATH SETUP (ROBUST)
# =========================================================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__init__ if "__init__" in locals() else __file__)))

FEATURE_DIR = os.path.join(BASE_DIR, "feature_engineering", "hybrid_features")
MODELS_DIR = os.path.join(BASE_DIR, "models")
FUSION_DIR = os.path.join(BASE_DIR, "fusion")

os.makedirs(FUSION_DIR, exist_ok=True)

OUT_PATH = args_cli.output if args_cli.output else os.path.join(FUSION_DIR, "unsw_alerts.json")

# =========================================================
# LOAD ARTIFACTS (WHAT YOU ACTUALLY HAVE)
# =========================================================
print("Loading UNSW detection artifacts...")

# Precomputed binary probabilities (offline)
binary_probs = np.load(
    os.path.join(MODELS_DIR, "binary_classifiers", "binary_attack_probs.npy")
)

# Attack-type classifier (real model)
attack_rf = joblib.load(
    os.path.join(
        MODELS_DIR,
        "attack_type_classifiers",
        "rf_unified_attack_type_unsw.joblib"
    )
)

# Hybrid features (used only to align indices)
X_hybrid = np.load(
    os.path.join(FEATURE_DIR, "X_hybrid_unsw.npy")
)

print("Artifacts loaded successfully")

# =========================================================
# TEMPORAL VOTING CONFIG
# =========================================================
VOTE_THRESHOLD_MEDIUM = 3
VOTE_THRESHOLD_HIGH = 5

# =========================================================
# STEP 1: WINDOW-LEVEL DETECTION (INDEX-BASED)
# =========================================================
window_predictions = []

for i in range(len(X_hybrid)):
    # Binary decision from precomputed probabilities
    if binary_probs[i] >= 0.5:
        attack_type = attack_rf.predict(
            X_hybrid[i].reshape(1, -1)
        )[0]

        if attack_type != "BENIGN":
            window_predictions.append({
                "window_index": i,
                "attack_type": attack_type
            })

# =========================================================
# STEP 2: TEMPORAL VOTING
# =========================================================
alerts = []
current_group = []

for pred in window_predictions:
    if not current_group:
        current_group.append(pred)
        continue

    if pred["window_index"] == current_group[-1]["window_index"] + 1:
        current_group.append(pred)
    else:
        attacks = [p["attack_type"] for p in current_group]
        votes = Counter(attacks)
        top_attack, vote_count = votes.most_common(1)[0]

        if vote_count >= VOTE_THRESHOLD_MEDIUM:
            risk = "HIGH" if vote_count >= VOTE_THRESHOLD_HIGH else "MEDIUM"
            alerts.append({
                "window_index": current_group[0]["window_index"],
                "predicted_attack": top_attack,
                "votes": vote_count,
                "risk_level": risk,
                "prediction_horizon": "Next 30–60 seconds"
            })

        current_group = [pred]

# Last group
if current_group:
    attacks = [p["attack_type"] for p in current_group]
    votes = Counter(attacks)
    top_attack, vote_count = votes.most_common(1)[0]

    if vote_count >= VOTE_THRESHOLD_MEDIUM:
        risk = "HIGH" if vote_count >= VOTE_THRESHOLD_HIGH else "MEDIUM"
        alerts.append({
            "window_index": current_group[0]["window_index"],
            "predicted_attack": top_attack,
            "votes": vote_count,
            "risk_level": risk,
            "prediction_horizon": "Next 30–60 seconds"
        })

# =========================================================
# EXPORT FOR FUSION
# =========================================================
export_alerts = []

for alert in alerts:
    votes = alert["votes"]

    if votes >= 5:
        confidence = 0.95
    elif votes >= 3:
        confidence = 0.85
    else:
        confidence = 0.70

    export_alerts.append({
        "window_index": int(alert["window_index"]),
        "predicted_attack": alert["predicted_attack"],
        "risk_level": alert["risk_level"],
        "confidence": confidence,
        "prediction_horizon": alert["prediction_horizon"],
        "source": "UNSW"
    })

with open(OUT_PATH, "w") as f:
    json.dump(export_alerts, f, indent=2)

print("[OK] UNSW alerts saved:", len(export_alerts))
