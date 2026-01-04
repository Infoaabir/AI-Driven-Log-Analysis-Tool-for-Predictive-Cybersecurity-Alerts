# Mini SIEM (Flask)

This folder contains a small Flask web app that acts like a SIEM-style dashboard:
- Receives log payloads via an API
- Runs your trained models to detect anomalies + predict attack types
- Shows recent alerts in a GUI
- Can replay your held-out CICIDS/UNSW data as "real-time" traffic via an auto-predict toggle

## Model folders
You asked for folders to place trained models. These were created at the project root:
- models/system_logs/
- models/network_logs/
- models/database_logs/
- models/webserver_logs/

The web app currently uses your existing trained *network* models already in this repo:
- CICIDS: models/autoencoders/CICIDS + models/attack_type_classifiers/rf_stage2_attack_classifier_cicids.joblib
- UNSW: models/autoencoders/UNSW + models/attack_type_classifiers/rf_unsw_hybrid_v2.joblib

## Run
1) Install deps:
- pip install -r requirements.txt

2) Start the server:
- python -m siem_web.app

Open:
- http://127.0.0.1:5000/

## API
- POST /api/predict/network_cicids
  - {"timestamp":"...","window":[[...],[...],...]}

- POST /api/predict/network_unsw
  - {"timestamp":"...","features":[...]}

- POST /api/auto_predict
  - {"enabled": true, "profile": "network_cicids", "interval_sec": 1.0}
