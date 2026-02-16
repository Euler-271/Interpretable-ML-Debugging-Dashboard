"""
Confidence Drift Tracker — monitors prediction confidence over time.

Detects:
- Sudden confidence drops / spikes
- Variance spikes
- High-confidence incorrect predictions

Also provides confusion data for matrix visualisation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np


@dataclass
class _Record:
    """A single prediction record."""

    step: int
    confidence: float
    correct: bool
    label: str = ""
    ground_truth: str = ""


class ConfidenceTracker:
    """Track rolling prediction confidence and flag anomalies.

    Parameters
    ----------
    window : int
        Rolling window size for average / variance calculations.
    drop_threshold : float
        A confidence drop larger than this between consecutive steps
        triggers an anomaly.
    variance_threshold : float
        Rolling variance above this value triggers an anomaly.
    high_conf_threshold : float
        Predictions above this confidence that are *wrong* are flagged.
    """

    def __init__(
        self,
        window: int = 10,
        drop_threshold: float = 0.3,
        variance_threshold: float = 0.05,
        high_conf_threshold: float = 0.9,
    ) -> None:
        self.window = window
        self.drop_threshold = drop_threshold
        self.variance_threshold = variance_threshold
        self.high_conf_threshold = high_conf_threshold

        self._history: list[_Record] = []
        self._step: int = 0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def update(
        self,
        confidence: float,
        correct: bool,
        label: str = "",
        ground_truth: str = "",
    ) -> None:
        """Record a new prediction.

        Parameters
        ----------
        confidence : float
            Predicted class probability (0-1).
        correct : bool
            Whether the prediction matches the ground-truth label.
        label : str, optional
            Human-readable predicted label for display.
        ground_truth : str, optional
            Ground-truth label (for confusion matrix).
        """
        self._step += 1
        self._history.append(
            _Record(
                step=self._step,
                confidence=confidence,
                correct=correct,
                label=label,
                ground_truth=ground_truth,
            )
        )

    def detect_anomaly(self) -> list[str]:
        """Return a list of human-readable anomaly descriptions."""
        alerts: list[str] = []
        if not self._history:
            return alerts

        latest = self._history[-1]

        # 1. High-confidence wrong prediction
        if latest.confidence >= self.high_conf_threshold and not latest.correct:
            alerts.append(
                f"Step {latest.step}: High-confidence WRONG prediction "
                f"(confidence={latest.confidence:.2%}, label='{latest.label}')"
            )

        # 2. Sudden confidence drop
        if len(self._history) >= 2:
            prev = self._history[-2]
            drop = prev.confidence - latest.confidence
            if drop >= self.drop_threshold:
                alerts.append(
                    f"Step {latest.step}: Sudden confidence DROP "
                    f"({prev.confidence:.2%} -> {latest.confidence:.2%})"
                )

        # 3. Sudden confidence spike
        if len(self._history) >= 2:
            prev = self._history[-2]
            spike = latest.confidence - prev.confidence
            if spike >= self.drop_threshold:
                alerts.append(
                    f"Step {latest.step}: Sudden confidence SPIKE "
                    f"({prev.confidence:.2%} -> {latest.confidence:.2%})"
                )

        # 4. Variance spike in rolling window
        window_confs = self._recent_confidences()
        if len(window_confs) >= 3:
            var = float(np.var(window_confs))
            if var >= self.variance_threshold:
                alerts.append(
                    f"Step {latest.step}: Rolling variance spike "
                    f"(var={var:.4f} over last {len(window_confs)} steps)"
                )

        return alerts

    def get_history(self) -> list[dict]:
        """Return the full history as a list of dicts for display."""
        return [
            {
                "step": r.step,
                "confidence": r.confidence,
                "correct": r.correct,
                "label": r.label,
                "ground_truth": r.ground_truth,
            }
            for r in self._history
        ]

    def get_suspicious(self) -> list[dict]:
        """Return only records flagged as suspicious."""
        suspicious: list[dict] = []
        for i, r in enumerate(self._history):
            reasons: list[str] = []

            if r.confidence >= self.high_conf_threshold and not r.correct:
                reasons.append("high-confidence wrong")

            if i > 0:
                prev = self._history[i - 1]
                if prev.confidence - r.confidence >= self.drop_threshold:
                    reasons.append("sudden drop")
                if r.confidence - prev.confidence >= self.drop_threshold:
                    reasons.append("sudden spike")

            if reasons:
                suspicious.append(
                    {
                        "step": r.step,
                        "confidence": r.confidence,
                        "correct": r.correct,
                        "label": r.label,
                        "reason": ", ".join(reasons),
                    }
                )
        return suspicious

    def get_confusion_data(self) -> tuple[list[str], list[str]]:
        """Return ``(true_labels, pred_labels)`` for confusion matrix.

        Only includes records that have a non-empty ground_truth.
        """
        true_labels: list[str] = []
        pred_labels: list[str] = []
        for r in self._history:
            if r.ground_truth:
                true_labels.append(r.ground_truth)
                pred_labels.append(r.label)
        return true_labels, pred_labels

    def rolling_average(self) -> Optional[float]:
        """Return the rolling average confidence, or None if empty."""
        confs = self._recent_confidences()
        return float(np.mean(confs)) if confs else None

    def rolling_variance(self) -> Optional[float]:
        """Return the rolling variance, or None if insufficient data."""
        confs = self._recent_confidences()
        return float(np.var(confs)) if len(confs) >= 2 else None

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _recent_confidences(self) -> list[float]:
        """Extract confidence values for the most recent *window* steps."""
        recent = self._history[-self.window :]
        return [r.confidence for r in recent]
