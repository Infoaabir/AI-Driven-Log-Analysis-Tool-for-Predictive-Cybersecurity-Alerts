import os
import numpy as np

# =========================================================
# PATH SETUP
# =========================================================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

BASE_FEATURES = os.path.join(
    BASE_DIR, "feature_engineering", "base_features", "X_unsw_base.npy"
)

MSE_PATH = os.path.join(
    BASE_DIR, "feature_engineering", "hybrid_features", "mse_unsw_normalAE.npy"
)

LABEL_PATH = os.path.join(
    BASE_DIR, "feature_engineering", "base_features", "y_unsw.npy"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR, "feature_engineering", "hybrid_features"
)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# =========================================================
# LOAD DATA
# =========================================================
print("📥 Loading base features...")
X_base = np.load(BASE_FEATURES)

print("📥 Loading MSE features...")
mse = np.load(MSE_PATH).reshape(-1, 1)

print("📥 Loading labels...")
y = np.load(LABEL_PATH, allow_pickle=True)

# =========================================================
# SANITY CHECK
# =========================================================
assert X_base.shape[0] == mse.shape[0] == y.shape[0], \
    "❌ Sample count mismatch between base, MSE, and labels"

# =========================================================
# BUILD HYBRID FEATURES
# =========================================================
X_hybrid = np.hstack([X_base, mse])

# =========================================================
# SAVE OUTPUT
# =========================================================
X_OUT = os.path.join(OUTPUT_DIR, "X_hybrid_unsw_v2.npy")
Y_OUT = os.path.join(OUTPUT_DIR, "y_hybrid_unsw_v2.npy")

np.save(X_OUT, X_hybrid)
np.save(Y_OUT, y)

print("\n✅ STEP 2 COMPLETE")
print(f"Hybrid feature shape: {X_hybrid.shape}")
print(f"Saved to: {OUTPUT_DIR}")
