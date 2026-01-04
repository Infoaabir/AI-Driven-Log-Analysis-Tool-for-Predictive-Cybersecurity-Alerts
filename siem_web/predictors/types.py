from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict


@dataclass
class Prediction:
    id: str
    timestamp: str
    source: str
    anomaly: bool
    risk_level: str
    attack_type: str
    confidence: float
    details: Dict[str, Any]
