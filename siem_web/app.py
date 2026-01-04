from __future__ import annotations

import json
import os
import threading
import time
from collections import deque
from dataclasses import asdict
from datetime import datetime, timezone
from typing import Deque, Dict, Optional

import numpy as np
from flask import Flask, jsonify, render_template, request

from siem_web.predictors.registry import ModelRegistry
from siem_web.predictors.types import Prediction


def create_app() -> Flask:
    app = Flask(__name__)

    root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    registry = ModelRegistry(root_dir=root_dir)

    # In-memory store for recent predictions (demo-friendly)
    predictions: Deque[Prediction] = deque(maxlen=500)

    # Auto-replay state
    auto_state = {
        "enabled": False,
        "profile": "network_cicids",  # network_cicids | network_unsw
        "interval_sec": 1.0,
        "cursor": 0,
        "thread": None,
        "stop_event": threading.Event(),
    }

    def utc_now_iso() -> str:
        return datetime.now(timezone.utc).isoformat()

    def load_replay_source(profile: str):
        if profile == "network_cicids":
            x_path = os.path.join(root_dir, "data", "processed", "CICIDS", "X_test.npy")
            y_path = os.path.join(root_dir, "data", "processed", "CICIDS", "y_test.npy")
            label_map_path = os.path.join(root_dir, "data", "processed", "CICIDS", "label_map.json")

            X = np.load(x_path)
            y = np.load(y_path)
            with open(label_map_path, "r", encoding="utf-8") as f:
                label_map = {int(k): str(v) for k, v in json.load(f).items()}

            return {"X": X, "y": y, "label_map": label_map}

        if profile == "network_unsw":
            x_path = os.path.join(root_dir, "feature_engineering", "base_features", "X_unsw_base.npy")
            y_path = os.path.join(root_dir, "feature_engineering", "base_features", "y_unsw.npy")
            X = np.load(x_path)
            y = np.load(y_path, allow_pickle=True)
            return {"X": X, "y": y, "label_map": None}

        raise ValueError(f"Unknown profile: {profile}")

    replay_cache: Dict[str, dict] = {}

    def auto_worker() -> None:
        while not auto_state["stop_event"].is_set():
            profile = auto_state["profile"]
            if profile not in replay_cache:
                replay_cache[profile] = load_replay_source(profile)

            data = replay_cache[profile]
            X = data["X"]
            y = data["y"]
            label_map = data.get("label_map")

            i = auto_state["cursor"] % len(X)
            auto_state["cursor"] = i + 1

            # Build request-like payloads for predictors
            if profile == "network_cicids":
                window = X[i].tolist()  # (T,F)
                gt = label_map.get(int(y[i]), str(int(y[i]))) if label_map else str(int(y[i]))
                payload = {"window": window, "timestamp": utc_now_iso(), "ground_truth": gt}
            else:
                feats = X[i].tolist()  # (F,)
                gt = str(y[i])
                payload = {"features": feats, "timestamp": utc_now_iso(), "ground_truth": gt}

            try:
                pred = registry.predict(profile=profile, payload=payload)
                predictions.appendleft(pred)
            except Exception as e:
                predictions.appendleft(
                    Prediction(
                        id=str(int(time.time() * 1000)),
                        timestamp=utc_now_iso(),
                        source=profile,
                        anomaly=False,
                        risk_level="ERROR",
                        attack_type="MODEL_ERROR",
                        confidence=0.0,
                        details={"error": str(e)},
                    )
                )

            time.sleep(float(auto_state["interval_sec"]))

    @app.get("/")
    def index():
        return render_template(
            "index.html",
            auto_enabled=auto_state["enabled"],
            auto_profile=auto_state["profile"],
            recent=[asdict(p) for p in list(predictions)[:25]],
            profiles=registry.list_profiles(),
        )

    @app.get("/how")
    def how():
        return render_template("how.html")

    @app.get("/api/status")
    def api_status():
        return jsonify(
            {
                "ok": True,
                "auto": {
                    "enabled": auto_state["enabled"],
                    "profile": auto_state["profile"],
                    "interval_sec": auto_state["interval_sec"],
                    "cursor": auto_state["cursor"],
                },
                "profiles": registry.list_profiles(),
            }
        )

    @app.get("/api/predictions")
    def api_predictions():
        limit = int(request.args.get("limit", "50"))
        limit = max(1, min(500, limit))
        return jsonify([asdict(p) for p in list(predictions)[:limit]])

    @app.post("/api/predict/<profile>")
    def api_predict(profile: str):
        payload = request.get_json(force=True, silent=False)
        pred = registry.predict(profile=profile, payload=payload)
        predictions.appendleft(pred)
        return jsonify(asdict(pred))

    @app.post("/api/auto_predict")
    def api_auto_predict():
        body = request.get_json(force=True, silent=False)
        enabled = bool(body.get("enabled"))
        profile = str(body.get("profile", auto_state["profile"]))
        interval_sec = float(body.get("interval_sec", auto_state["interval_sec"]))

        if profile not in registry.list_profiles():
            return jsonify({"ok": False, "error": f"Unknown profile '{profile}'"}), 400

        interval_sec = max(0.1, min(10.0, interval_sec))

        # Stop if running
        if auto_state["enabled"] and not enabled:
            auto_state["enabled"] = False
            auto_state["stop_event"].set()
            t = auto_state.get("thread")
            if t and t.is_alive():
                t.join(timeout=2.0)
            auto_state["thread"] = None
            auto_state["stop_event"] = threading.Event()

        # Start if requested
        if (not auto_state["enabled"]) and enabled:
            auto_state["profile"] = profile
            auto_state["interval_sec"] = interval_sec
            auto_state["enabled"] = True
            auto_state["stop_event"] = threading.Event()
            t = threading.Thread(target=auto_worker, daemon=True)
            auto_state["thread"] = t
            t.start()

        # Update config if already running
        if auto_state["enabled"] and enabled:
            auto_state["profile"] = profile
            auto_state["interval_sec"] = interval_sec

        return jsonify({"ok": True, "auto": {"enabled": auto_state["enabled"], "profile": auto_state["profile"], "interval_sec": auto_state["interval_sec"]}})

    return app


if __name__ == "__main__":
    app = create_app()
    # For development. For Windows demo deployment, use waitress.
    app.run(host="127.0.0.1", port=5000, debug=True)
