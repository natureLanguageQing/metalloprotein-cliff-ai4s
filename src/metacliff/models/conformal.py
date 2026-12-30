"""Split Conformal Prediction (Standard, Normalized, and Mondrian) with finite-sample coverage guarantee."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional, Tuple
import numpy as np


@dataclass
class ConformalPredictionResult:
    y_pred: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    half_width: np.ndarray
    uncertainty_scale: np.ndarray
    alpha: float
    nominal_coverage: float
    quantile: float


class SplitConformalRegressor:
    """Distribution-free Split Conformal Prediction wrapper for regression models.

    Guarantees finite-sample marginal coverage:
        P(Y_test in [lower, upper]) >= 1 - alpha
    under exchangeability of calibration and test samples.

    Modes:
    - "standard": Constant-width intervals using |y - y_hat|.
    - "normalized": Locally-adaptive intervals scaled by ensemble disagreement sigma(x) + beta,
      giving tighter bounds in smooth SAR regions and wider bounds near activity cliffs.
    - "mondrian_cliff": Two-bin Mondrian calibration splitting calibration points by median
      predicted uncertainty (low-uncertainty smooth vs high-uncertainty cliff-prone regime).
    """

    def __init__(
        self,
        base_model,
        alpha: float = 0.10,
        mode: Literal["standard", "normalized", "mondrian_cliff"] = "normalized",
        beta: float = 0.15,
    ) -> None:
        if not (0.0 < alpha < 1.0):
            raise ValueError("alpha must be strictly between 0 and 1.")
        if mode not in ("standard", "normalized", "mondrian_cliff"):
            raise ValueError(f"Unsupported conformal mode: {mode}")
        self.base_model = base_model
        self.alpha = alpha
        self.mode = mode
        self.beta = beta
        self.quantile_: Optional[float] = None
        self.mondrian_threshold_: Optional[float] = None
        self.mondrian_quantiles_: Optional[Tuple[float, float]] = None

    @staticmethod
    def _finite_sample_quantile(scores: np.ndarray, alpha: float) -> float:
        n = len(scores)
        if n == 0:
            raise ValueError("Calibration set cannot be empty.")
        level = min(1.0, np.ceil((n + 1) * (1.0 - alpha)) / n)
        return float(np.quantile(scores, level, method="higher"))

    def _predict_point_and_scale(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if hasattr(self.base_model, "predict_with_std"):
            y_hat, sigma = self.base_model.predict_with_std(X)
        else:
            y_hat = self.base_model.predict(X)
            sigma = np.ones_like(y_hat, dtype=float)
        return np.asarray(y_hat, dtype=float), np.asarray(sigma, dtype=float)

    def calibrate(self, X_calib: np.ndarray, y_calib: np.ndarray) -> "SplitConformalRegressor":
        y_calib = np.asarray(y_calib, dtype=float)
        y_hat, sigma = self._predict_point_and_scale(X_calib)
        abs_res = np.abs(y_calib - y_hat)

        if self.mode == "standard":
            self.quantile_ = self._finite_sample_quantile(abs_res, self.alpha)
        elif self.mode == "normalized":
            norm_scores = abs_res / (sigma + self.beta)
            self.quantile_ = self._finite_sample_quantile(norm_scores, self.alpha)
        elif self.mode == "mondrian_cliff":
            norm_scores = abs_res / (sigma + self.beta)
            self.quantile_ = self._finite_sample_quantile(norm_scores, self.alpha)
            if len(sigma) >= 10:
                thresh = float(np.median(sigma))
                low_mask = sigma <= thresh
                high_mask = ~low_mask
                if np.sum(low_mask) >= 3 and np.sum(high_mask) >= 3:
                    q_low = self._finite_sample_quantile(norm_scores[low_mask], self.alpha)
                    q_high = self._finite_sample_quantile(norm_scores[high_mask], self.alpha)
                    self.mondrian_threshold_ = thresh
                    self.mondrian_quantiles_ = (q_low, q_high)
                else:
                    self.mondrian_threshold_ = None
                    self.mondrian_quantiles_ = None
            else:
                self.mondrian_threshold_ = None
                self.mondrian_quantiles_ = None
        return self

    def predict_interval(self, X: np.ndarray) -> ConformalPredictionResult:
        if self.quantile_ is None:
            raise RuntimeError("SplitConformalRegressor must be calibrated before predict_interval().")

        y_hat, sigma = self._predict_point_and_scale(X)
        if self.mode == "standard":
            scale = np.ones_like(y_hat, dtype=float)
            half_width = np.full_like(y_hat, self.quantile_, dtype=float)
        elif self.mode == "normalized" or self.mondrian_quantiles_ is None:
            scale = sigma + self.beta
            half_width = self.quantile_ * scale
        else:
            q_low, q_high = self.mondrian_quantiles_
            scale = sigma + self.beta
            q_vec = np.where(sigma <= self.mondrian_threshold_, q_low, q_high)
            half_width = q_vec * scale

        lower = y_hat - half_width
        upper = y_hat + half_width
        return ConformalPredictionResult(
            y_pred=y_hat,
            lower=lower,
            upper=upper,
            half_width=half_width,
            uncertainty_scale=scale,
            alpha=self.alpha,
            nominal_coverage=1.0 - self.alpha,
            quantile=float(self.quantile_),
        )
