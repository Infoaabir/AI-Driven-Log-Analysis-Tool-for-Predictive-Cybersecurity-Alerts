import os
import numpy as np
import joblib
import json
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# =========================================================
# PATH SETUP
# =========================================================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# UNSW Paths
UNSW_X_PATH = os.path.join(BASE_DIR, "feature_engineering", "hybrid_features", "X_hybrid_unsw_v2.npy")
UNSW_Y_PATH = os.path.join(BASE_DIR, "feature_engineering", "hybrid_features", "y_hybrid_unsw_v2.npy")
UNSW_MODEL = os.path.join(BASE_DIR, "models", "attack_type_classifiers", "rf_unsw_hybrid_v2.joblib")

# CICIDS Paths
CICIDS_X_PATH = os.path.join(BASE_DIR, "data", "processed", "CICIDS", "X_test.npy")
CICIDS_Y_PATH = os.path.join(BASE_DIR, "data", "processed", "CICIDS", "y_test.npy")
CICIDS_MODEL = os.path.join(BASE_DIR, "models", "attack_type_classifiers", "rf_stage2_attack_classifier_cicids.joblib")
CICIDS_AE_PATH = os.path.join(BASE_DIR, "models", "autoencoders", "CICIDS", "ae_model.keras")
CICIDS_THRESH_PATH = os.path.join(BASE_DIR, "models", "autoencoders", "CICIDS", "ae_threshold.json")
CICIDS_LABEL_MAP = os.path.join(BASE_DIR, "data", "processed", "CICIDS", "label_map.json")

def print_header(title):
    print("\n" + "="*60)
    print(f" {title}")
    print("="*60)

# =========================================================
# UNSW VALIDATION
# =========================================================
def validate_unsw():
    print_header("UNSW-NB15 VALIDATION (Behavioral + Hybrid)")
    
    print("[+] Loading Data...")
    X = np.load(UNSW_X_PATH)
    y = np.load(UNSW_Y_PATH, allow_pickle=True)
    
    # Filter out DOS as per new architecture
    mask = y != "DOS"
    X = X[mask]
    y = y[mask]
    
    print(f"[+] Samples: {len(X)}")
    print(f"[+] Loading Model: {os.path.basename(UNSW_MODEL)}")
    rf = joblib.load(UNSW_MODEL)
    
    print("[+] Running Inference...")
    y_pred = rf.predict(X)
    
    print("\n>>> CLASSIFICATION REPORT:")
    print(classification_report(y, y_pred, digits=4))
    
    print("\n>>> CONFUSION MATRIX:")
    print(confusion_matrix(y, y_pred))
    
    acc = accuracy_score(y, y_pred)
    print(f"\n[OK] UNSW Accuracy: {acc:.4f}")

# =========================================================
# CICIDS VALIDATION
# =========================================================
def validate_cicids():
    print_header("CICIDS2017 VALIDATION (Hierarchical: LSTM-AE + RF)")
    
    from tensorflow.keras.models import load_model
    
    print("[+] Loading Data (Test Set)...")
    X = np.load(CICIDS_X_PATH)
    y_indices = np.load(CICIDS_Y_PATH)
    
    # Flatten X for RF (N, 30, 85) -> (N, 2550)
    N, T, F = X.shape
    X_flat = X.reshape(N, T*F)
    
    print(f"[+] Samples: {N}")
    
    print("[+] Loading Models...")
    rf = joblib.load(CICIDS_MODEL)
    ae = load_model(CICIDS_AE_PATH)
    with open(CICIDS_THRESH_PATH) as f:
        threshold = json.load(f)["threshold"]
    print(f"    AE Threshold: {threshold:.4f}")
    
    # Load labels
    labels_map = {0: "BENIGN"}
    if os.path.exists(CICIDS_LABEL_MAP):
        with open(CICIDS_LABEL_MAP) as f:
            lm = json.load(f)
            labels_map = {int(k): v for k, v in lm.items()}
            
    # Map integer y to string
    y_str = np.array([labels_map.get(i, str(i)) for i in y_indices])
    
    print("[+] Running Hierarchical Inference...")
    
    # 1. Anomaly Gating
    print("    Step 1: Autoencoder Anomaly Detection...")
    X_rec = ae.predict(X, batch_size=512, verbose=1)
    mse = np.mean(np.square(X - X_rec), axis=(1, 2))
    
    is_anomaly = mse > threshold
    
    # 2. Attack Classification
    print("    Step 2: RF Attack Classification (on anomalies)...")
    y_pred_indices = np.zeros_like(y_indices) # Default 0 = BENIGN
    
    if np.any(is_anomaly):
        # Only predict on anomalies
        anom_preds = rf.predict(X_flat[is_anomaly])
        y_pred_indices[is_anomaly] = anom_preds
        
    y_pred_str = np.array([labels_map.get(i, str(i)) for i in y_pred_indices])
    
    print("\n>>> CLASSIFICATION REPORT:")
    # Use unique labels present in the data
    unique_labels = np.unique(np.concatenate([y_str, y_pred_str]))
    print(classification_report(y_str, y_pred_str, labels=unique_labels, digits=4))
    
    print("\n>>> CONFUSION MATRIX:")
    print(confusion_matrix(y_str, y_pred_str, labels=unique_labels))
    
    acc = accuracy_score(y_str, y_pred_str)
    print(f"\n[OK] CICIDS Accuracy: {acc:.4f}")

if __name__ == "__main__":
    validate_unsw()
    validate_cicids()
