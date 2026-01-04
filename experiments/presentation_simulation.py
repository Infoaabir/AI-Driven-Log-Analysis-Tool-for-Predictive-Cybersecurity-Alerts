import os
import numpy as np
import joblib

# =========================================================
# PATH SETUP
# =========================================================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

from tensorflow.keras.models import load_model
import json

# Base features (UNSW)
X_BASE_PATH = os.path.join(
    BASE_DIR, "feature_engineering", "base_features", "X_unsw_base.npy"
)

Y_PATH = os.path.join(
    BASE_DIR, "feature_engineering", "base_features", "y_unsw.npy"
)

# MSE from normal-only AE (UNSW)
MSE_PATH = os.path.join(
    BASE_DIR, "feature_engineering", "hybrid_features", "mse_unsw_normalAE.npy"
)

# Final RF model (UNSW)
RF_MODEL_PATH = os.path.join(
    BASE_DIR, "models", "attack_type_classifiers", "rf_unsw_hybrid_v2.joblib"
)

# Future Attack Predictor (LSTM)
LSTM_PREDICTOR_PATH = os.path.join(
    BASE_DIR, "models", "predictors", "lstm_future_attack.keras"
)

# ---------------- CICIDS PATHS ----------------
CICIDS_AE_PATH = os.path.join(
    BASE_DIR, "models", "autoencoders", "CICIDS", "ae_model.keras"
)
CICIDS_RF_PATH = os.path.join(
    BASE_DIR, "models", "attack_type_classifiers", "rf_stage2_attack_classifier_cicids.joblib"
)
CICIDS_X_PATH = os.path.join(
    BASE_DIR, "data", "processed", "CICIDS", "X_test.npy"
)
CICIDS_Y_PATH = os.path.join(
    BASE_DIR, "data", "processed", "CICIDS", "y_test.npy"
)
CICIDS_THRESH_PATH = os.path.join(
    BASE_DIR, "models", "autoencoders", "CICIDS", "ae_threshold.json"
)

# =========================================================
# LOAD DATA & MODEL
# =========================================================
print("Initializing Unified Simulation Engine...\n")

# UNSW Data
X_base = np.load(X_BASE_PATH)
mse = np.load(MSE_PATH).reshape(-1, 1)
y_true = np.load(Y_PATH, allow_pickle=True)
rf = joblib.load(RF_MODEL_PATH)

print("Loading LSTM Future Predictor...")
lstm_predictor = load_model(LSTM_PREDICTOR_PATH)

# CICIDS Loading (Lazy load later or here? Here is fine)
print("Loading CICIDS Models...")
cicids_ae = load_model(CICIDS_AE_PATH)
cicids_rf = joblib.load(CICIDS_RF_PATH)
with open(CICIDS_THRESH_PATH) as f:
    cicids_thresh = json.load(f)["threshold"]
print(f"CICIDS Threshold: {cicids_thresh:.4f}")

# =========================================================
# BUILD HYBRID FEATURES
# =========================================================
X_hybrid = np.hstack([X_base, mse])

# =========================================================
# SCENARIO 1 — BENIGN MONITORING
# =========================================================
print("=" * 80)
print("               SCENARIO 1: BENIGN TRAFFIC MONITORING")
print("=" * 80)

print(f"{'STEP':<6} | {'GROUND TRUTH':<14} | {'MSE':<8} | STATUS")
print("-" * 80)

benign_indices = np.where(y_true == "BENIGN")[0][:20]

for i in benign_indices:
    x = X_hybrid[i].reshape(1, -1)
    gt = y_true[i]
    err = mse[i][0]

    pred = rf.predict(x)[0]

    if pred == "BENIGN":
        status = "Normal Monitoring"
    else:
        status = f"[FALSE ALERT] ({pred})"

    print(f"{i+1:<6} | {gt:<14} | {err:<8.3f} | {status}")

# =========================================================
# SCENARIO 2 — ATTACK DETECTION
# =========================================================
print("\n" + "=" * 80)
print("               SCENARIO 2: ATTACK DETECTION")
print("=" * 80)

print(f"{'STEP':<6} | {'GROUND TRUTH':<14} | {'MSE':<8} | STATUS")
print("-" * 80)

# Redesigned for Early-Stage Attack Prediction: RECONNAISSANCE
# We use a constructed timeline: Benign Traffic -> Reconnaissance
benign_slice = list(range(100, 115))       # 15 steps of Normal
recon_slice = list(range(48184, 48200))    # 16 steps of Recon
unsw_slice_indices = benign_slice + recon_slice

mse_buffer = []

for i in unsw_slice_indices:
    x = X_hybrid[i].reshape(1, -1)
    gt = y_true[i]
    err = mse[i][0]

    # Buffer for LSTM
    mse_buffer.append(err)
    if len(mse_buffer) > 5:
        mse_buffer.pop(0)

    # 1. Reactive Detection (RF)
    pred = rf.predict(x)[0]

    if pred == "BENIGN":
        status = "Normal Monitoring"
    else:
        status = f"[ATTACK DETECTED] ({pred})"

    # 2. Proactive Prediction (LSTM)
    if len(mse_buffer) == 5 and pred == "BENIGN":
        # Format: (1, 5, 1)
        seq_input = np.array(mse_buffer).reshape(1, 5, 1)
        prob = lstm_predictor.predict(seq_input, verbose=0)[0][0]
        
        if prob > 0.5:
             status = f"PROACTIVE ALERT! [Fcst: Attack] (Prob={prob:.2f})"

    print(f"{i+1:<6} | {gt:<14} | {err:<8.3f} | {status}")

# =========================================================
# SCENARIO 3 — CICIDS ATTACK PREVENTION
# =========================================================
print("\n" + "=" * 80)
print("               SCENARIO 3: CICIDS ATTACK PREVENTION (DoS)")
print("=" * 80)

print("Loading CICIDS Test Slice (Indices 3090-3115)...")
X_cicids = np.load(CICIDS_X_PATH)[3090:3115]
y_cicids = np.load(CICIDS_Y_PATH)[3090:3115]

# Load Label Map to decode Integer -> Attack Name
LABEL_MAP_PATH = os.path.join(
    BASE_DIR, "data", "processed", "CICIDS", "label_map.json"
)

int_label_map = {0: "BENIGN"} # Default fallback

if os.path.exists(LABEL_MAP_PATH):
    with open(LABEL_MAP_PATH, "r") as f:
        label_map = json.load(f)
        int_label_map = {int(k): v for k, v in label_map.items()}
else:
    print("[WARNING] CICIDS label_map.json not found. Using default mapping (0=BENIGN).")

print(f"{'STEP':<6} | {'GROUND TRUTH':<18} | {'MSE':<8} | STATUS")
print("-" * 80)

error_buffer = []

for i in range(len(X_cicids)):
    seq = X_cicids[i:i+1] # Shape (1, 30, 85)
    gt_int = y_cicids[i]
    gt_str = int_label_map.get(gt_int, str(gt_int))
    
    # 1. Anomaly Check (LSTM-AE)
    rec = cicids_ae.predict(seq, verbose=0)
    err = np.mean((seq - rec) ** 2)
    
    # Maintain buffer for velocity
    error_buffer.append(err)
    if len(error_buffer) > 5:
        error_buffer.pop(0)

    velocity = 0.0
    if len(error_buffer) >= 2:
        velocity = (error_buffer[-1] - error_buffer[0]) / len(error_buffer)
    
    status = "Normal Monitoring"
    
    if err > cicids_thresh:
        # 2. Attack Classification (RF)
        flat_seq = seq.reshape(1, -1)
        pred_int = cicids_rf.predict(flat_seq)[0]
        pred_str = int_label_map.get(pred_int, str(pred_int))
        
        status = f"[ALERT] {pred_str} Detected"
    
    # 3. Proactive Check (Velocity) - Only if not already an alert
    elif velocity > 0.02 and err > (cicids_thresh * 0.1):
         status = f"PROACTIVE ALERT! [Fcst: DoS] (Vel={velocity:.3f})"
    
    print(f"{i+1:<6} | {gt_str:<18} | {err:<8.3f} | {status}")

print("\n" + "=" * 80)
print("                   END OF PRESENTATION SIMULATION")
print("=" * 80)
