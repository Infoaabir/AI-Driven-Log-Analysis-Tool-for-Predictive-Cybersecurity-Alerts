"""
UNSW-NB15 Multiclass LSTM Preprocessing Script
---------------------------------------------

Creates time-ordered sequences compatible with:
- Stage-1 Binary LSTM
- Stage-2 Attack-Type Random Forest

Input:
- ../data/raw/UNSW_NB15_unified_attacks.csv

Output:
- X_train.npy, y_train.npy
- X_val.npy, y_val.npy
- X_test.npy, y_test.npy
- label_map.json
- class_weights.json

IMPORTANT:
- Uses `stime` as timestamp (UNIX epoch)
- Uses `srcip` for flow grouping
- Uses `Unified_Attack` as label
"""

import os
import json
import argparse
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight

# ------------------------------------------------
# Argument parser
# ------------------------------------------------
parser = argparse.ArgumentParser()
parser.add_argument("--csv", required=True, help="UNSW unified CSV")
parser.add_argument("--out", default="data/processed/UNSW", help="Output directory")
parser.add_argument("--T", type=int, default=20, help="Sequence length")
parser.add_argument("--step", type=int, default=5, help="Sliding window step")
args = parser.parse_args()

CSV_PATH = args.csv
OUT_DIR = args.out
T = args.T
STEP = args.step

os.makedirs(OUT_DIR, exist_ok=True)

# ------------------------------------------------
# Load CSV
# ------------------------------------------------
print("Loading CSV...")
df = pd.read_csv(CSV_PATH, low_memory=False)

# ------------------------------------------------
# Required columns (UNSW specific)
# ------------------------------------------------
TIME_COL = "stime"
GROUP_COL = "srcip"
LABEL_COL = "Unified_Attack"

required_cols = [TIME_COL, GROUP_COL, LABEL_COL]
for col in required_cols:
    if col not in df.columns:
        raise ValueError(f"Missing required column: {col}")

# ------------------------------------------------
# Convert UNIX time → datetime
# ------------------------------------------------
print("Parsing timestamps...")
df[TIME_COL] = pd.to_datetime(df[TIME_COL], unit="s", errors="coerce")
df = df.dropna(subset=[TIME_COL])
df = df.sort_values(TIME_COL).reset_index(drop=True)

# ------------------------------------------------
# Encode labels
# ------------------------------------------------
print("Encoding labels...")
labels = sorted(df[LABEL_COL].unique())
label_to_id = {label: i for i, label in enumerate(labels)}
id_to_label = {i: label for label, i in label_to_id.items()}

df["label_id"] = df[LABEL_COL].map(label_to_id)

with open(os.path.join(OUT_DIR, "label_map.json"), "w") as f:
    json.dump(id_to_label, f, indent=2)

print("Label map:", id_to_label)

# ------------------------------------------------
# Feature selection
# ------------------------------------------------
DROP_COLS = [
    LABEL_COL, "label_id",
    TIME_COL, GROUP_COL,
    "dstip", "sport", "dsport"  # non-numeric or identity fields
]

FEATURE_COLS = [c for c in df.columns if c not in DROP_COLS]

# Convert all features to numeric
for c in FEATURE_COLS:
    df[c] = pd.to_numeric(df[c], errors="coerce")

df[FEATURE_COLS] = df[FEATURE_COLS].fillna(0.0)

# ------------------------------------------------
# Build sequences
# ------------------------------------------------
print("Building sequences...")
X_seq, y_seq, seq_times = [], [], []

groups = df.groupby(GROUP_COL).indices

for _, idxs in groups.items():
    idxs = sorted(idxs)
    if len(idxs) < T:
        continue

    for start in range(0, len(idxs) - T + 1, STEP):
        window = idxs[start:start + T]
        X_seq.append(df.loc[window, FEATURE_COLS].values)
        y_seq.append(df.loc[window[-1], "label_id"])
        seq_times.append(df.loc[window[-1], TIME_COL])

X = np.array(X_seq, dtype=np.float32)
y = np.array(y_seq, dtype=np.int64)
seq_times = np.array(seq_times)

print("Total sequences:", X.shape)

# ------------------------------------------------
# Time-based split (70 / 15 / 15)
# ------------------------------------------------
order = np.argsort(seq_times)
X = X[order]
y = y[order]

N = len(X)
train_end = int(0.7 * N)
val_end = int(0.85 * N)

X_train, y_train = X[:train_end], y[:train_end]
X_val,   y_val   = X[train_end:val_end], y[train_end:val_end]
X_test,  y_test  = X[val_end:], y[val_end:]

# ------------------------------------------------
# Scaling (fit on train only)
# ------------------------------------------------
print("Scaling features...")
scaler = StandardScaler()
F = X_train.shape[2]

X_train_f = X_train.reshape(-1, F)
scaler.fit(X_train_f)

def scale(X):
    return scaler.transform(X.reshape(-1, F)).reshape(X.shape)

X_train = scale(X_train)
X_val   = scale(X_val)
X_test  = scale(X_test)

# ------------------------------------------------
# Save arrays
# ------------------------------------------------
np.save(os.path.join(OUT_DIR, "X_train.npy"), X_train)
np.save(os.path.join(OUT_DIR, "y_train.npy"), y_train)
np.save(os.path.join(OUT_DIR, "X_val.npy"), X_val)
np.save(os.path.join(OUT_DIR, "y_val.npy"), y_val)
np.save(os.path.join(OUT_DIR, "X_test.npy"), X_test)
np.save(os.path.join(OUT_DIR, "y_test.npy"), y_test)

# ------------------------------------------------
# Class weights (for Stage-1 if needed)
# ------------------------------------------------
classes = np.unique(y_train)
weights = compute_class_weight("balanced", classes=classes, y=y_train)
class_weights = {int(c): float(w) for c, w in zip(classes, weights)}

with open(os.path.join(OUT_DIR, "class_weights.json"), "w") as f:
    json.dump(class_weights, f, indent=2)

print("Class weights:", class_weights)

print("\n✅ UNSW preprocessing COMPLETE")
print("Saved to:", OUT_DIR)
