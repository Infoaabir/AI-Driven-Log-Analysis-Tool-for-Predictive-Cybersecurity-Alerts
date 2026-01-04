import os
import json
import argparse
import numpy as np
import joblib
from datetime import datetime
from collections import deque
from tensorflow.keras.models import load_model

# =========================================================
# ARGUMENT PARSER
# =========================================================
def parse_args():
    parser = argparse.ArgumentParser(
        description="Unified Predictive IDS Pipeline"
    )
    parser.add_argument(
        "--dataset", choices=["UNSW", "CICIDS"], required=True,
        help="Dataset to run pipeline on"
    )
    parser.add_argument(
        "--input", required=True,
        help="Path to input windowed data (.npy)"
    )
    parser.add_argument(
        "--out", default="results/final_fused_alerts.json",
        help="Output alert file"
    )
    return parser.parse_args()


# =========================================================
# LOAD MODELS
# =========================================================
def load_models(dataset):
    models = {}

    if dataset == "UNSW":
        models["ae"] = load_model(
            "models/autoencoders/UNSW/ae_unsw_normal_only.keras"
        )
        models["rf_binary"] = joblib.load(
            "models/binary_classifiers/rf_binary_confirmation_unsw.joblib"
        )
        models["rf_attack"] = joblib.load(
            "models/attack_type_classifiers/rf_unsw_hybrid_v2.joblib"
        )
        with open("models/autoencoders/UNSW/ae_unsw_threshold.json") as f:
            models["threshold"] = json.load(f)["threshold"]

        models["hybrid_features"] = np.load(
            "feature_engineering/hybrid_features/X_hybrid_unsw_v2.npy"
        )

    else:  # CICIDS
        models["ae"] = load_model(
            "models/autoencoders/CICIDS/ae_model.keras"
        )
        models["rf_attack"] = joblib.load(
            "models/attack_type_classifiers/rf_stage2_attack_classifier_cicids.joblib"
        )
        with open("models/autoencoders/CICIDS/ae_threshold.json") as f:
            models["threshold"] = json.load(f)["threshold"]

        label_map_path = "data/processed/CICIDS/label_map.json"
        if os.path.exists(label_map_path):
            with open(label_map_path) as f:
                models["label_map"] = {
                    int(k): v for k, v in json.load(f).items()
                }
        else:
            models["label_map"] = {0: "BENIGN"}

    # Shared future-attack predictor
    models["future_predictor"] = load_model(
        "models/predictors/lstm_future_attack.keras"
    )

    return models


# =========================================================
# MAIN PIPELINE
# =========================================================
def main():
    args = parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    print(f"[+] Running predictive IDS pipeline for {args.dataset}")

    X = np.load(args.input)
    models = load_models(args.dataset)

    future_model = models["future_predictor"]
    threshold = models["threshold"]

    ERROR_SEQ_LEN = 5
    error_buffer = deque(maxlen=ERROR_SEQ_LEN)

    alerts = []

    for i in range(len(X)):
        timestamp = datetime.utcnow().isoformat()

        # =================================================
        # AUTOENCODER ANOMALY DETECTION
        # =================================================
        if args.dataset == "UNSW":
            x = X[i:i+1]
            recon = models["ae"].predict(x, verbose=0)
            err = np.mean((x - recon) ** 2)

        else:  # CICIDS (sequence)
            seq = X[i:i+1]
            recon = models["ae"].predict(seq, verbose=0)
            err = np.mean((seq - recon) ** 2)

        error_buffer.append(err)

        # =================================================
        # FUTURE ATTACK PREDICTION (LSTM)
        # =================================================
        future_risk = None
        if len(error_buffer) == ERROR_SEQ_LEN:
            err_seq = np.array(error_buffer).reshape(1, ERROR_SEQ_LEN, 1)
            future_risk = future_model.predict(err_seq, verbose=0)[0][0]

        # =================================================
        # DECISION LOGIC
        # =================================================
        status = "Normal Monitoring"
        attack_type = None
        confidence = None

        # 1️⃣ Confirmed attack
        if err > threshold:
            if args.dataset == "UNSW":
                hybrid_x = models["hybrid_features"][i:i+1]
                attack_type = models["rf_attack"].predict(hybrid_x)[0]
            else:
                flat_seq = seq.reshape(1, -1)
                pred_int = models["rf_attack"].predict(flat_seq)[0]
                attack_type = models["label_map"].get(pred_int, str(pred_int))

            status = "CONFIRMED ATTACK"

        # 2️⃣ Proactive alert
        elif future_risk is not None and future_risk > 0.7:
            status = "PROACTIVE ALERT"
            confidence = float(future_risk)

        # =================================================
        # RECORD ALERT
        # =================================================
        if status != "Normal Monitoring":
            alert = {
                "timestamp": timestamp,
                "window_id": int(i),
                "dataset": args.dataset,
                "mse": float(err),
                "status": status,
                "future_risk": confidence
            }

            if attack_type:
                alert["attack_type"] = attack_type

            alerts.append(alert)

    # =====================================================
    # SAVE RESULTS
    # =====================================================
    with open(args.out, "w") as f:
        json.dump(alerts, f, indent=2)

    print(f"[✓] Alerts saved to {args.out}")
    print(f"[✓] Total alerts generated: {len(alerts)}")


# =========================================================
# ENTRY POINT
# =========================================================
if __name__ == "__main__":
    main()
