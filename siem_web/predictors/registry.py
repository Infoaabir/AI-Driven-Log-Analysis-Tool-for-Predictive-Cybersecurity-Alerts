from __future__ import annotations

import os
from typing import Dict, List

from siem_web.predictors.network import CicidsNetworkPredictor, UnswNetworkPredictor


class ModelRegistry:
    """Small registry that maps a profile -> predictor.

    Profiles are intentionally explicit (network_cicids, network_unsw)
    to match your two different datasets/pipelines.

    You can add more profiles later:
      - system_logs
      - database_logs
      - webserver_logs
    """

    def __init__(self, root_dir: str):
        self.root_dir = root_dir
        self._predictors = {
            "network_cicids": CicidsNetworkPredictor(root_dir=root_dir),
            "network_unsw": UnswNetworkPredictor(root_dir=root_dir),
        }

    def list_profiles(self) -> List[str]:
        return sorted(self._predictors.keys())

    def predict(self, profile: str, payload: Dict) -> "Prediction":
        if profile not in self._predictors:
            raise ValueError(f"Unknown profile: {profile}")
        return self._predictors[profile].predict(payload)
