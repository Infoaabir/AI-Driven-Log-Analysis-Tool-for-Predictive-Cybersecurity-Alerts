"""
Multiclass preprocessing pipeline to convert per-flow CSV
into LSTM-ready sequences using Unified_Attack labels.

Outputs (saved in OUTPUT_DIR):
  - X_train.npy, y_train.npy
  - X_val.npy,   y_val.npy
  - X_test.npy,  y_test.npy
  - scaler.save
  - protocol_ohe.save (if protocol column exists)
  - class_weights.save
  - label_encoder.save
  - label_map.json
  - feature_index_map.json

Usage:
  python preprocess_sequences_multiclass.py \
      --csv ../data/raw/CICIDS2017_unified_attacks.csv \
      --out preprocessed \
      --T 30 \
      --step 10
"""

import os
import argparse
import json
from datetime import datetime
import numpy as np
import pandas as pd
import joblib
import warnings

from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.utils.class_weight import compute_class_weight

warnings.filterwarnings("ignore", category=FutureWarning)
np.set_printoptions(suppress=True, precision=6)

# -------------------------------------------------------------------
# Helpers
# -------------------------------------------------------------------
def try_onehot_encoder():
    try:
        return OneHotEncoder(sparse_output=False, handle_unknown="ignore")
    except TypeError:
        return OneHotEncoder(sparse=False, handle_unknown="ignore")


def parse_time_best(x):
    if pd.isna(x):
        return pd.NaT
    s = str(x).strip()
    fmts = [
        "%m/%d/%Y %H:%M:%S",
        "%m/%d/%Y %H:%M",
        "%d/%m/%Y %H:%M:%S",
        "%d/%m/%Y %H:%M",
        "%Y-%m-%d %H:%M:%S",
        "%Y/%m/%d %H:%M:%S",
    ]
    for fmt in fmts:
        try:
            return datetime.strptime(s, fmt)
        except Exception:
            pass
    return pd.to_datetime(s, errors="coerce")


def clean_inf_and_clip(X_train, X_val, X_test,
                       clip_lower_q=0.001, clip_upper_q=0.999):
    print("Cleaning INF/NaN and clipping outliers ...")

    n_train, T, F = X_train.shape
    Xtr = X_train.reshape(-1, F).astype("float64")
    Xva = X_val.reshape(-1, F).astype("float64")
    Xte = X_test.reshape(-1, F).astype("float64")

    for arr in (Xtr, Xva, Xte):
        arr[np.isposinf(arr)] = np.nan
        arr[np.isneginf(arr)] = np.nan

    lo = np.nanquantile(Xtr, clip_lower_q, axis=0)
    hi = np.nanquantile(Xtr, clip_upper_q, axis=0)

    def clip(arr):
        out = arr.copy()
        for j in range(F):
            if np.isnan(lo[j]) or np.isnan(hi[j]):
                continue
            if lo[j] == hi[j]:
                lo[j] -= 1e-6
                hi[j] += 1e-6
            out[:, j] = np.clip(out[:, j], lo[j], hi[j])
        return out

    Xtr = clip(Xtr)
    Xva = clip(Xva)
    Xte = clip(Xte)

    med = np.nanmedian(Xtr, axis=0)
    med = np.where(np.isnan(med), 0.0, med)

    for arr in (Xtr, Xva, Xte):
        inds = np.where(np.isnan(arr))
        if inds[0].size > 0:
            arr[inds] = np.take(med, inds[1])

    return (
        Xtr.reshape(n_train, T, F),
        Xva.reshape(X_val.shape),
        Xte.reshape(X_test.shape),
    )

# -------------------------------------------------------------------
# Core pipeline
# -------------------------------------------------------------------
def preprocess(csv_path,
               output_dir="preprocessed",
               group_by="Source IP",
               time_col="Timestamp",
               label_col="Unified_Attack",
               T=30,
               step=10,
               train_frac=0.7,
               val_frac=0.15,
               clip_lower_q=0.001,
               clip_upper_q=0.999):

    os.makedirs(output_dir, exist_ok=True)

    print("Loading CSV ...")
    df = pd.read_csv(csv_path, low_memory=False)
    df.columns = [c.strip() for c in df.columns]

    print("Parsing timestamps ...")
    df[time_col] = df[time_col].apply(parse_time_best)
    df = df.dropna(subset=[time_col]).sort_values(time_col).reset_index(drop=True)

    # ------------------------------------------------------------
    # Feature selection
    # ------------------------------------------------------------
    drop_cols = [
        label_col,
        time_col,
        group_by,
        "Flow ID",
        "Source IP",
        "Destination IP",
    ]
    drop_cols = [c for c in drop_cols if c in df.columns]
    feature_cols = [c for c in df.columns if c not in drop_cols]

    for c in feature_cols:
        if df[c].dtype == object:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df[feature_cols] = df[feature_cols].fillna(0.0)

    # ------------------------------------------------------------
    # Protocol one-hot (optional)
    # ------------------------------------------------------------
    protocol_col = None
    for c in ["Protocol", "protocol", "PROTO", "PROTOCOL"]:
        if c in df.columns:
            protocol_col = c
            break

    if protocol_col:
        print(f"One-hot encoding protocol: {protocol_col}")
        ohe = try_onehot_encoder()
        prot_ohe = ohe.fit_transform(df[[protocol_col]].astype(str))
        prot_cols = [f"PROT_{p}" for p in ohe.categories_[0]]
        X_df = pd.concat(
            [df[feature_cols].reset_index(drop=True),
             pd.DataFrame(prot_ohe, columns=prot_cols)],
            axis=1
        )
        joblib.dump(ohe, os.path.join(output_dir, "protocol_ohe.save"))
    else:
        X_df = df[feature_cols].copy()

    # Save feature index map
    feature_index_map = {i: c for i, c in enumerate(X_df.columns)}
    with open(os.path.join(output_dir, "feature_index_map.json"), "w") as f:
        json.dump(feature_index_map, f, indent=2)

    # ------------------------------------------------------------
    # Build sequences (MULTI-CLASS)
    # ------------------------------------------------------------
    print("Building sequences ...")
    groups = df.groupby(group_by).indices

    X_seqs, y_seqs, start_times = [], [], []

    for _, idxs in groups.items():
        idxs = sorted(idxs)
        if len(idxs) < T:
            continue
        for s in range(0, len(idxs) - T + 1, step):
            win = idxs[s:s+T]
            X_seqs.append(X_df.loc[win].values)

            labels = df.loc[win, label_col].astype(str)
            if (labels != "BENIGN").any():
                y_seqs.append(labels[labels != "BENIGN"].value_counts().idxmax())
            else:
                y_seqs.append("BENIGN")

            start_times.append(df.loc[win[0], time_col])

    X_seqs = np.array(X_seqs)
    y_seqs = np.array(y_seqs)
    start_times = np.array(start_times)

    print("Total sequences:", X_seqs.shape)

    # ------------------------------------------------------------
    # Encode labels
    # ------------------------------------------------------------
    le = LabelEncoder()
    y_encoded = le.fit_transform(y_seqs)

    joblib.dump(le, os.path.join(output_dir, "label_encoder.save"))
    label_map = {int(i): c for i, c in enumerate(le.classes_)}
    with open(os.path.join(output_dir, "label_map.json"), "w") as f:
        json.dump(label_map, f, indent=2)

    # ------------------------------------------------------------
    # Time-aware split
    # ------------------------------------------------------------
    order = np.argsort(start_times)
    X_seqs = X_seqs[order]
    y_encoded = y_encoded[order]

    N = len(X_seqs)
    tr_end = int(train_frac * N)
    va_end = int((train_frac + val_frac) * N)

    X_train, X_val, X_test = X_seqs[:tr_end], X_seqs[tr_end:va_end], X_seqs[va_end:]
    y_train, y_val, y_test = y_encoded[:tr_end], y_encoded[tr_end:va_end], y_encoded[va_end:]

    # ------------------------------------------------------------
    # Clean & scale
    # ------------------------------------------------------------
    X_train, X_val, X_test = clean_inf_and_clip(
        X_train, X_val, X_test,
        clip_lower_q=clip_lower_q,
        clip_upper_q=clip_upper_q
    )

    scaler = StandardScaler()
    F = X_train.shape[2]
    scaler.fit(X_train.reshape(-1, F))

    def scale(X):
        return scaler.transform(X.reshape(-1, F)).reshape(X.shape)

    X_train = scale(X_train)
    X_val = scale(X_val)
    X_test = scale(X_test)

    joblib.dump(scaler, os.path.join(output_dir, "scaler.save"))

    # ------------------------------------------------------------
    # Class weights
    # ------------------------------------------------------------
    classes = np.unique(y_train)
    weights = compute_class_weight("balanced", classes=classes, y=y_train)
    class_weights = {int(c): float(w) for c, w in zip(classes, weights)}
    joblib.dump(class_weights, os.path.join(output_dir, "class_weights.save"))

    # ------------------------------------------------------------
    # Save arrays
    # ------------------------------------------------------------
    np.save(os.path.join(output_dir, "X_train.npy"), X_train)
    np.save(os.path.join(output_dir, "y_train.npy"), y_train)
    np.save(os.path.join(output_dir, "X_val.npy"), X_val)
    np.save(os.path.join(output_dir, "y_val.npy"), y_val)
    np.save(os.path.join(output_dir, "X_test.npy"), X_test)
    np.save(os.path.join(output_dir, "y_test.npy"), y_test)

    print("Preprocessing COMPLETE")
    print("Label map:", label_map)
    print("Class weights:", class_weights)


# -------------------------------------------------------------------
# CLI
# -------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True)
    parser.add_argument("--out", default="preprocessed")
    parser.add_argument("--group", default="Source IP")
    parser.add_argument("--time_col", default="Timestamp")
    parser.add_argument("--label_col", default="Unified_Attack")
    parser.add_argument("--T", type=int, default=30)
    parser.add_argument("--step", type=int, default=10)
    args = parser.parse_args()

    preprocess(
        csv_path=args.csv,
        output_dir=args.out,
        group_by=args.group,
        time_col=args.time_col,
        label_col=args.label_col,
        T=args.T,
        step=args.step
    )
