import os
import json
import numpy as np
from tensorflow.keras.models import load_model

import argparse

# =========================================================
# CLI ARGUMENTS
# =========================================================
parser = argparse.ArgumentParser()
parser.add_argument("--input", default="live_input.npy", help="Path to input signal (.npy or .csv)")
parser.add_argument("--output", help="Path to save alerts (optional)")
args_cli = parser.parse_args()

# =========================================================
# PATH SETUP (ROBUST)
# =========================================================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

AE_DIR = os.path.join(BASE_DIR, "models", "autoencoders", "CICIDS")
FUSION_DIR = os.path.join(BASE_DIR, "fusion")
OUT_FILE = args_cli.output if args_cli.output else os.path.join(FUSION_DIR, "cicids_alerts.json")

os.makedirs(FUSION_DIR, exist_ok=True)

# =========================================================
# LOAD AE + THRESHOLD (ONCE)
# =========================================================
print("Loading CICIDS DoS Autoencoder...")

ae = load_model(os.path.join(AE_DIR, "ae_model.keras"))

with open(os.path.join(AE_DIR, "ae_threshold.json")) as f:
    threshold = json.load(f)["threshold"]

print("AE threshold:", threshold)

# =========================================================
# TEMPORAL BUFFER (IN-MEMORY)
# =========================================================
VOTE_THRESHOLD_MEDIUM = 3
VOTE_THRESHOLD_HIGH = 5

dos_vote_buffer = []

# =========================================================
# LOAD LIVE WINDOW (FROM REPLAY)
# =========================================================
LIVE_INPUT = args_cli.input

if not os.path.exists(LIVE_INPUT):
    print(f"Error: Input {LIVE_INPUT} not found.")
    exit(0)

if LIVE_INPUT.endswith(".npy"):
    X_live = np.load(LIVE_INPUT)   # shape: (1, T, F)
else:
    # Handle CSV or other formats if needed, for now assuming NPY sequence
    print(f"Unsupported format for {LIVE_INPUT}. Expected .npy sequence.")
    exit(0)

# =========================================================
# RECONSTRUCTION ERROR (SINGLE WINDOW)
# =========================================================
X_rec = ae.predict(X_live, verbose=0)
recon_err = np.mean((X_rec - X_live) ** 2)

# =========================================================
# ANOMALY CHECK
# =========================================================
alerts = []

if recon_err >= threshold:
    dos_vote_buffer.append(1)
else:
    dos_vote_buffer.clear()

votes = len(dos_vote_buffer)

if votes >= VOTE_THRESHOLD_MEDIUM:
    risk = "HIGH" if votes >= VOTE_THRESHOLD_HIGH else "MEDIUM"

    alerts.append({
        "window_index": votes,
        "attack_type": "DOS",
        "risk_level": risk,
        "confidence": 0.95 if risk == "HIGH" else 0.85,
        "prediction_horizon": "Next 30–60 seconds",
        "source": "CICIDS"
    })

# =========================================================
# SAVE OUTPUT
# =========================================================
with open(OUT_FILE, "w") as f:
    json.dump(alerts, f, indent=2)

if alerts:
    print("[OK] CICIDS DoS alert generated:", alerts[-1])
