import os
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

# =========================================================
# PATH SETUP
# =========================================================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

X_PATH = os.path.join(
    BASE_DIR, "feature_engineering", "hybrid_features", "X_hybrid_unsw_v2.npy"
)

Y_PATH = os.path.join(
    BASE_DIR, "feature_engineering", "hybrid_features", "y_hybrid_unsw_v2.npy"
)

MODEL_OUT = os.path.join(
    BASE_DIR, "models", "attack_type_classifiers", "rf_unsw_hybrid_v2.joblib"
)
os.makedirs(os.path.dirname(MODEL_OUT), exist_ok=True)

# =========================================================
# LOAD DATA
# =========================================================
# =========================================================
# LOAD DATA
# =========================================================
print("[+] Loading hybrid features...")
X = np.load(X_PATH)
y = np.load(Y_PATH, allow_pickle=True)

print(f"Feature shape (original): {X.shape}")
print(f"Classes (original): {np.unique(y)}")

# =========================================================
# FILTER OUT DOS (Handled by CICIDS)
# =========================================================
print("[*] Filtering out 'DOS' samples (Delegated to CICIDS)...")
mask = y != "DOS"
X = X[mask]
y = y[mask]

print(f"Feature shape (filtered): {X.shape}")
print(f"Classes (filtered): {np.unique(y)}")

# =========================================================
# TRAIN / TEST SPLIT
# =========================================================
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# =========================================================
# RANDOM FOREST TRAINING
# =========================================================
print("[+] Training Random Forest (hybrid v2)...")

rf = RandomForestClassifier(
    n_estimators=300,
    max_depth=None,
    min_samples_split=2,
    min_samples_leaf=1,
    class_weight="balanced",
    n_jobs=-1,
    random_state=42
)

rf.fit(X_train, y_train)

# =========================================================
# EVALUATION
# =========================================================
print("\n[=] Evaluation on test set:")
y_pred = rf.predict(X_test)
print(classification_report(y_test, y_pred))

# =========================================================
# SAVE MODEL
# =========================================================
joblib.dump(rf, MODEL_OUT)

print("\n[OK] STEP 3 COMPLETE")
print(f"Model saved to: {MODEL_OUT}")
