import os
import json
import numpy as np
import tensorflow as tf

# =========================================================
# PATH SETUP
# =========================================================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

BASE_FEATURES = os.path.join(
    BASE_DIR, "feature_engineering", "base_features", "X_unsw_base.npy"
)

AE_MODEL_PATH = os.path.join(
    BASE_DIR, "models", "autoencoders", "UNSW", "ae_unsw_normal_only.keras"
)

AE_THRESHOLD_PATH = os.path.join(
    BASE_DIR, "models", "autoencoders", "UNSW", "ae_unsw_threshold.json"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR, "feature_engineering", "hybrid_features"
)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# =========================================================
# LOAD DATA & MODEL
# =========================================================
print("📥 Loading base features...")
X = np.load(BASE_FEATURES)

print("🤖 Loading normal-only Dense Autoencoder...")
ae = tf.keras.models.load_model(AE_MODEL_PATH)

# =========================================================
# AE INFERENCE (MSE)
# =========================================================
print("⚙️ Computing reconstruction error (MSE)...")
X_rec = ae.predict(X, batch_size=1024, verbose=1)

mse = np.mean(np.square(X - X_rec), axis=1)

# =========================================================
# SAVE MSE
# =========================================================
mse_path = os.path.join(OUTPUT_DIR, "mse_unsw_normalAE.npy")
np.save(mse_path, mse)

# =========================================================
# LOAD THRESHOLD (FOR INFO / LOGGING)
# =========================================================
if os.path.exists(AE_THRESHOLD_PATH):
    with open(AE_THRESHOLD_PATH) as f:
        thr = json.load(f).get("threshold", None)
else:
    thr = None

print("\n✅ STEP 1 COMPLETE")
print(f"MSE shape: {mse.shape}")
print(f"Saved to: {mse_path}")
if thr is not None:
    print(f"Reference AE threshold: {thr:.6f}")
