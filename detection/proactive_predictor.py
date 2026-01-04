import os
import json
import numpy as np
from tensorflow.keras.models import load_model

import argparse

# =========================================================
# CLI ARGUMENTS
# =========================================================
parser = argparse.ArgumentParser()
parser.add_argument("--input", help="Path to input sequence (.npy)")
parser.add_argument("--output", help="Path to save alerts (optional)")
args_cli = parser.parse_args()

# =========================================================
# PATH SETUP
# =========================================================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__init__ if "__init__" in locals() else __file__)))
AE_DIR = os.path.join(BASE_DIR, "models", "autoencoders", "CICIDS")
DATA_DIR = os.path.join(BASE_DIR, "data", "processed", "CICIDS")
FUSION_DIR = os.path.join(BASE_DIR, "fusion")
OUT_FILE = args_cli.output if args_cli.output else os.path.join(FUSION_DIR, "proactive_alerts.json")

os.makedirs(FUSION_DIR, exist_ok=True)

# =========================================================
# LOAD ARTIFACTS
# =========================================================
print("Loading Proactive Predictor artifacts...")
ae = load_model(os.path.join(AE_DIR, "ae_model.keras"))
with open(os.path.join(AE_DIR, "ae_threshold.json")) as f:
    threshold = json.load(f)["threshold"]

# Load test data for a simulated "live" run
X_test = np.load(os.path.join(DATA_DIR, "X_test.npy"))
y_test = np.load(os.path.join(DATA_DIR, "y_test.npy"))

# =========================================================
# PREDICTION LOGIC
# =========================================================
def run_proactive_analysis(X_data, threshold, window_size=5):
    """
    Analyzes reconstruction error velocity to forecast attacks.
    """
    print(f"Analyzing {len(X_data)} windows...")
    
    # 1. Get reconstruction errors for all windows (simulated batch)
    X_rec = ae.predict(X_data, batch_size=512, verbose=1)
    errors = np.mean((X_rec - X_data) ** 2, axis=(1, 2))
    
    alerts = []
    error_buffer = []
    
    for i in range(len(errors)):
        err = errors[i]
        error_buffer.append(err)
        
        if len(error_buffer) > window_size:
            error_buffer.pop(0)
        
        if len(error_buffer) < window_size:
            continue
            
        # Calculate velocity (slope)
        velocity = (error_buffer[-1] - error_buffer[0]) / window_size
        
        # PROACTIVE TRIGGER: 
        # Error is rising AND it's at least 60% of the threshold 
        # but hasn't necessarily crossed it yet.
        is_rising = velocity > 0
        if is_rising and err > (threshold * 0.6):
            
            # Predict "Lead Time" based on velocity
            # time_to_hit = (threshold - err) / velocity if velocity > 0 else 0
            # Simplified: Each window is ~10s (based on step 10 in preprocessing)
            lead_time_est = max(10, int((threshold - err) / (velocity + 1e-9) * 10))
            
            risk = "MEDIUM" if err > threshold else "PROACTIVE"
            
            alerts.append({
                "window_index": i,
                "attack_type": "Potential Attack (Velocity Signal)",
                "risk_level": risk,
                "confidence": round(min(0.9, 0.5 + (err / threshold) * 0.3), 2),
                "prediction_horizon": f"Forecasted in ~{lead_time_est}s",
                "recon_error": float(err),
                "error_velocity": float(velocity),
                "source": "ProactivePredictor"
            })
            
    return alerts

# =========================================================
# RUN & SAVE
# =========================================================
# We run on a slice of test data for demonstration
demo_slice = X_test[:1000]
proactive_alerts = run_proactive_analysis(demo_slice, threshold)

with open(OUT_FILE, "w") as f:
    json.dump(proactive_alerts, f, indent=2)

print(f"\n[OK] Generated {len(proactive_alerts)} proactive alerts.")
print(f"Results saved to: {OUT_FILE}")
