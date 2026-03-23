from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import joblib
import numpy as np


@dataclass
class ModelManager:
    classifier_path: str
    regressor_path: str

    classifier: Optional[object] = None
    regressor: Optional[object] = None

    def __post_init__(self) -> None:
        self._load()

    def _load(self) -> None:
        clf_p = Path(self.classifier_path)
        reg_p = Path(self.regressor_path)

        if clf_p.exists():
            self.classifier = joblib.load(str(clf_p))
        if reg_p.exists():
            self.regressor = joblib.load(str(reg_p))

    def predict(self, x: np.ndarray) -> tuple[float, float]:
        """
        Returns (probability_up, expected_return).
        """
        prob_up: float
        exp_ret: float

        if self.classifier is not None and hasattr(self.classifier, "predict_proba"):
            proba = self.classifier.predict_proba(x)
            # Assume binary classifier with classes [0,1]
            prob_up = float(proba[0][1]) if isinstance(proba, np.ndarray) else float(proba[0][1])
        else:
            # If no classifier, degrade gracefully with sigmoid of regressor residual-like signal.
            z = 0.0
            if self.regressor is not None and hasattr(self.regressor, "predict"):
                z = float(self.regressor.predict(x)[0])
            prob_up = float(1.0 / (1.0 + np.exp(-z)))

        if self.regressor is not None and hasattr(self.regressor, "predict"):
            exp_ret = float(self.regressor.predict(x)[0])
        else:
            # Basic expected return: scale probability away from 0.5.
            exp_ret = float((prob_up - 0.5) * 0.02)

        return prob_up, exp_ret

