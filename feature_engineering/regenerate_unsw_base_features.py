import os
import numpy as np
import pandas as pd
import joblib
from sklearn.preprocessing import LabelEncoder

# =========================================================
# PATH SETUP
# =========================================================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

RAW_CSV = os.path.join(
    BASE_DIR, "data", "raw", "UNSW_NB15_unified_attacks.csv"
)

FEATURE_MAP_DIR = os.path.join(
    BASE_DIR, "preprocessing", "feature_maps"
)
os.makedirs(FEATURE_MAP_DIR, exist_ok=True)

OUTPUT_DIR = os.path.join(
    BASE_DIR, "feature_engineering", "base_features"
)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# =========================================================
# LOAD RAW DATA
# =========================================================
print("Loading UNSW raw CSV...")
df = pd.read_csv(RAW_CSV, low_memory=False)

# =========================================================
# LABEL EXTRACTION
# =========================================================
if "Label" in df.columns:
    y = df["Label"].values
    df = df.drop(columns=["Label"])
elif "label" in df.columns:
    y = df["label"].values
    df = df.drop(columns=["label"])
elif "attack_cat" in df.columns:
    y = df["attack_cat"].values
    df = df.drop(columns=["attack_cat"])
else:
    # Look for any column that isn't a feature
    potential_labels = ["Unified_Attack", "attack_cat", "Label", "label"]
    found = False
    for pl in potential_labels:
        if pl in df.columns:
            y = df[pl].values
            df = df.drop(columns=[pl])
            found = True
            break
    if not found:
        raise ValueError("No label column found")

# =========================================================
# DROP NON-FEATURE COLUMNS
# =========================================================
drop_cols = ["id", "srcip", "dstip", "stime", "ltime"]
df = df.drop(columns=[c for c in drop_cols if c in df.columns])

# =========================================================
# CATEGORICAL ENCODING
# =========================================================
categorical_cols = ["proto", "service", "state"]

for col in categorical_cols:
    if col not in df.columns: continue
    encoder_path = os.path.join(FEATURE_MAP_DIR, f"{col}_encoder.save")
    
    if os.path.exists(encoder_path):
        print(f"Loading existing encoder for {col}...")
        encoder = joblib.load(encoder_path)
    else:
        print(f"Creating new encoder for {col}...")
        encoder = LabelEncoder()
        # Convert to string to handle NaN or numeric noise
        df[col] = df[col].astype(str)
        encoder.fit(df[col])
        joblib.dump(encoder, encoder_path)
    
    df[col] = encoder.transform(df[col].astype(str))

# =========================================================
# SCALING
# =========================================================
scaler_path = os.path.join(FEATURE_MAP_DIR, "scaler_unsw_base.save")

print("Fitting fresh StandardScaler for Base Features (44 columns)...")
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()

# Ensure all columns are numeric
for col in df.columns:
    df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)

X = scaler.fit_transform(df.values)
joblib.dump(scaler, scaler_path)

# =========================================================
# SAVE OUTPUT
# =========================================================
np.save(os.path.join(OUTPUT_DIR, "X_unsw_base.npy"), X)
np.save(os.path.join(OUTPUT_DIR, "y_unsw.npy"), y)

print("\nSTEP 0 COMPLETE")
print(f"Base feature matrix shape: {X.shape}")
print(f"Saved to: {OUTPUT_DIR}")
print(f"Scaler saved to: {scaler_path}")
