import os
import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.model_selection import train_test_split

# =========================================================
# PATH SETUP
# =========================================================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MSE_PATH = os.path.join(
    BASE_DIR, "feature_engineering", "hybrid_features", "mse_unsw_normalAE.npy"
)

LABEL_PATH = os.path.join(
    BASE_DIR, "feature_engineering", "base_features", "y_unsw.npy"
)

OUT_MODEL_PATH = os.path.join(
    BASE_DIR, "models", "predictors", "lstm_future_attack.keras"
)

os.makedirs(os.path.dirname(OUT_MODEL_PATH), exist_ok=True)

# =========================================================
# PARAMETERS
# =========================================================
SEQUENCE_LENGTH = 5   # T
FORECAST_HORIZON = 3  # K
TEST_SIZE = 0.2
RANDOM_STATE = 42

# =========================================================
# LOAD DATA
# =========================================================
print("[+] Loading AE reconstruction errors...")
errors = np.load(MSE_PATH)

print("[+] Loading ground truth labels...")
labels_raw = np.load(LABEL_PATH, allow_pickle=True)

# Convert labels to binary (0=BENIGN, 1=ATTACK)
labels = np.array([0 if l == "BENIGN" else 1 for l in labels_raw])

# =========================================================
# BUILD FORECASTING LABELS
# =========================================================
print("[+] Building future-attack labels...")

future_attack = np.zeros(len(labels))

for i in range(len(labels)):
    future_window = labels[i+1:i+1+FORECAST_HORIZON]
    future_attack[i] = 1 if np.any(future_window == 1) else 0

# =========================================================
# BUILD SEQUENCES
# =========================================================
def build_sequences(errors, future_labels, T):
    X, y = [], []
    for i in range(len(errors) - T):
        X.append(errors[i:i+T])
        y.append(future_labels[i+T])
    return np.array(X), np.array(y)

X, y = build_sequences(errors, future_attack, SEQUENCE_LENGTH)

# Reshape for LSTM: (samples, timesteps, features)
X = X.reshape(X.shape[0], X.shape[1], 1)

print(f"[+] Total sequences: {X.shape[0]}")

# =========================================================
# TRAIN / TEST SPLIT
# =========================================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y
)

# =========================================================
# MODEL DEFINITION
# =========================================================
print("[+] Building LSTM predictor model...")

model = Sequential([
    LSTM(32, input_shape=(SEQUENCE_LENGTH, 1)),
    Dropout(0.3),
    Dense(1, activation="sigmoid")
])

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# =========================================================
# TRAINING
# =========================================================
early_stop = EarlyStopping(
    monitor="val_loss",
    patience=5,
    restore_best_weights=True
)

print("[+] Training model...")
history = model.fit(
    X_train, y_train,
    validation_split=0.2,
    epochs=50,
    batch_size=64,
    callbacks=[early_stop],
    verbose=1
)

# =========================================================
# EVALUATION
# =========================================================
loss, acc = model.evaluate(X_test, y_test, verbose=0)
print(f"[✓] Test Accuracy: {acc:.4f}")

# =========================================================
# SAVE MODEL
# =========================================================
model.save(OUT_MODEL_PATH)
print(f"[✓] Model saved to: {OUT_MODEL_PATH}")
