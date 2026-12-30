"""Comprehensive regression, activity-cliff, and conformal uncertainty evaluation metrics."""

from __future__ import annotations

from typing import Dict, Optional
import numpy as np
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error


def winkler_interval_score(
    y_true: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    alpha: float = 0.10,
) -> float:
    """Winkler interval score (lower is better): rewards narrow intervals and penalizes miscoverage."""
    width = upper - lower
    below = np.maximum(0.0, lower - y_true)
    above = np.maximum(0.0, y_true - upper)
    penalty = (2.0 / alpha) * (below + above)
    return float(np.mean(width + penalty))


def evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    lower: Optional[np.ndarray] = None,
    upper: Optional[np.ndarray] = None,
    cliff_mask: Optional[np.ndarray] = None,
    alpha: float = 0.10,
) -> Dict[str, Optional[float]]:
    """Compute overall RMSE/MAE/R2, Cliff-RMSE vs Non-Cliff-RMSE, and Conformal PICP/MPIW/Winkler."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    metrics: Dict[str, Optional[float]] = {
        "n_test": int(len(y_true)),
        "rmse": float(root_mean_squared_error(y_true, y_pred)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)) if len(y_true) >= 2 else None,
        "cliff_rmse": None,
        "non_cliff_rmse": None,
        "n_cliff_test": 0,
        "picp": None,
        "mpiw": None,
        "winkler_score": None,
        "cliff_picp": None,
    }

    if cliff_mask is not None:
        cm = np.asarray(cliff_mask, dtype=bool)
        metrics["n_cliff_test"] = int(cm.sum())
        if np.any(cm):
            metrics["cliff_rmse"] = float(root_mean_squared_error(y_true[cm], y_pred[cm]))
        if np.any(~cm):
            metrics["non_cliff_rmse"] = float(root_mean_squared_error(y_true[~cm], y_pred[~cm]))

    if lower is not None and upper is not None:
        lower = np.asarray(lower, dtype=float)
        upper = np.asarray(upper, dtype=float)
        covered = (y_true >= lower) & (y_true <= upper)
        metrics["picp"] = float(np.mean(covered))
        metrics["mpiw"] = float(np.mean(upper - lower))
        metrics["winkler_score"] = winkler_interval_score(y_true, lower, upper, alpha=alpha)
        if cliff_mask is not None and np.any(cliff_mask):
            metrics["cliff_picp"] = float(np.mean(covered[np.asarray(cliff_mask, dtype=bool)]))

    return metrics
