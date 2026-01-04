import numpy as np
import json
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.optimizers import Adam

# =========================================================
# PATH SETUP
# =========================================================
import os
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
DATA_DIR = os.path.join(BASE_DIR, "feature_engineering", "base_features")
MODEL_DIR = os.path.dirname(os.path.abspath(__file__))

X_PATH = os.path.join(DATA_DIR, "X_unsw_base.npy")
Y_PATH = os.path.join(DATA_DIR, "y_unsw.npy")

# =========================================================
# LOAD DATA
# =========================================================
print(f"Loading base features from: {X_PATH}")
X = np.load(X_PATH)
y = np.load(Y_PATH)

# Keep ONLY NORMAL traffic
# UNSW-NB15 Label column: 0 = Normal, 1 = Attack
normal_mask = (y == 0)
X_normal = X[normal_mask]

print(f"Total samples: {X.shape[0]}")
print(f"Normal samples used for AE training: {X_normal.shape[0]}")

# =========================================================
# AUTOENCODER ARCHITECTURE (SIMPLE & STABLE)
# =========================================================
input_dim = X_normal.shape[1]

input_layer = Input(shape=(input_dim,))
encoded = Dense(128, activation="relu")(input_layer)
encoded = Dense(64, activation="relu")(encoded)
encoded = Dense(32, activation="relu")(encoded)

decoded = Dense(64, activation="relu")(encoded)
decoded = Dense(128, activation="relu")(decoded)
output_layer = Dense(input_dim, activation="linear")(decoded)

autoencoder = Model(inputs=input_layer, outputs=output_layer)
autoencoder.compile(
    optimizer=Adam(learning_rate=0.001),
    loss="mse"
)

autoencoder.summary()

# =========================================================
# TRAIN AUTOENCODER (NORMAL-ONLY)
# =========================================================
early_stop = EarlyStopping(
    monitor="val_loss",
    patience=5,
    restore_best_weights=True
)

history = autoencoder.fit(
    X_normal,
    X_normal,
    epochs=50,
    batch_size=256,
    validation_split=0.1,
    shuffle=True,
    callbacks=[early_stop],
    verbose=1
)

# =========================================================
# SAVE MODEL & CALCULATE THRESHOLD
# =========================================================
SAVE_PATH = os.path.join(MODEL_DIR, "ae_unsw_normal_only.keras")
autoencoder.save(SAVE_PATH)

# Calculate threshold for prediction
X_pred = autoencoder.predict(X_normal)
mse = np.mean(np.power(X_normal - X_pred, 2), axis=1)
threshold = np.percentile(mse, 95)

info = {
    "threshold": float(threshold),
    "samples": int(X_normal.shape[0])
}

with open(os.path.join(MODEL_DIR, "ae_unsw_threshold.json"), "w") as f:
    json.dump(info, f, indent=2)

print(f"✅ Autoencoder trained on NORMAL traffic only.")
print(f"✅ Model saved to: {SAVE_PATH}")
print(f"✅ Threshold calculated: {threshold:.6f}")
