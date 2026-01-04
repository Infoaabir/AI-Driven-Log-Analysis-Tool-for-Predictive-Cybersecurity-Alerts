import os
import json

# =========================================================
# PATH SETUP (ROBUST, WORKS FROM ANY DIRECTORY)
# =========================================================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

UNSW_PATH = os.path.join(BASE_DIR, "fusion", "unsw_alerts.json")
CICIDS_PATH = os.path.join(BASE_DIR, "fusion", "cicids_alerts.json")
PROACTIVE_PATH = os.path.join(BASE_DIR, "fusion", "proactive_alerts.json")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

os.makedirs(RESULTS_DIR, exist_ok=True)

OUTPUT_PATH = os.path.join(RESULTS_DIR, "final_fused_alerts.json")

# =========================================================
# LOAD ALERTS
# =========================================================
unsw_alerts = []
cicids_alerts = []
proactive_alerts = []

if os.path.exists(UNSW_PATH):
    with open(UNSW_PATH, "r") as f:
        unsw_alerts = json.load(f)

if os.path.exists(CICIDS_PATH):
    with open(CICIDS_PATH, "r") as f:
        cicids_alerts = json.load(f)

if os.path.exists(PROACTIVE_PATH):
    with open(PROACTIVE_PATH, "r") as f:
        proactive_alerts = json.load(f)

print(f"Loaded {len(unsw_alerts)} UNSW alerts")
print(f"Loaded {len(cicids_alerts)} CICIDS alerts")
print(f"Loaded {len(proactive_alerts)} PROACTIVE alerts")

# =========================================================
# RISK ESCALATION LOGIC
# =========================================================
RISK_ORDER = {
    "PROACTIVE": 1,
    "LOW": 2,
    "MEDIUM": 3,
    "HIGH": 4
}

def max_risk(r1, r2):
    return r1 if RISK_ORDER.get(r1, 0) >= RISK_ORDER.get(r2, 0) else r2

# =========================================================
# FUSION LOGIC
# =========================================================
fused = {}

def add_alert(alert, source):
    idx = alert.get("window_index")

    if idx is None:
        return

    attack = alert.get("predicted_attack") or alert.get("attack_type")
    prediction = alert.get("prediction_horizon", "N/A")

    if idx not in fused:
        fused[idx] = {
            "window_index": idx,
            "attack_type": attack,
            "risk_level": alert.get("risk_level", "PROACTIVE"),
            "confidence": alert.get("confidence", 0.0),
            "prediction_horizon": prediction,
            "sources": [source]
        }
    else:
        # Increase confidence if multiple sources agree
        fused[idx]["confidence"] = max(
            fused[idx]["confidence"],
            alert.get("confidence", 0.0)
        )

        fused[idx]["risk_level"] = max_risk(
            fused[idx]["risk_level"],
            alert.get("risk_level", "PROACTIVE")
        )

        # Prefer specific prediction horizons over "N/A"
        if prediction != "N/A":
            fused[idx]["prediction_horizon"] = prediction

        if source not in fused[idx]["sources"]:
            fused[idx]["sources"].append(source)

# Add Proactive signals first
for alert in proactive_alerts:
    add_alert(alert, "ProactivePredictor")

# Add UNSW alerts
for alert in unsw_alerts:
    add_alert(alert, "UNSW")

# Add CICIDS alerts (DoS signals)
for alert in cicids_alerts:
    add_alert(alert, "CICIDS")

final_alerts = list(fused.values())

# =========================================================
# SAVE OUTPUT
# =========================================================
with open(OUTPUT_PATH, "w") as f:
    json.dump(final_alerts, f, indent=2)

print("\n[OK] FINAL FUSED ALERTS GENERATED")
print("Total alerts:", len(final_alerts))

# Print a few alerts for demo visibility
for alert in final_alerts[:10]:
    print(alert)
