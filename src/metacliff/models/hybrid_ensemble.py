"""Heterogeneous hybrid ensemble regressor with ensemble-disagreement uncertainty estimation."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple
import numpy as np
from scipy.optimize import minimize
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

try:
    from lightgbm import LGBMRegressor

    _HAS_LGBM = True
except ImportError:
    _HAS_LGBM = False


class HybridMetalloproteinEnsemble(BaseEstimator, RegressorMixin):
    """Multi-model heterogeneous ensemble tailored for few-shot metalloprotein activity cliffs.

    Combines linear (Ridge), kernel (RBF-SVR), and tree-based (ExtraTrees, RandomForest, optional
    LightGBM) learners with OOF-optimized convex stacking weights. Exposes both point predictions
    and ensemble disagreement standard deviations for downstream Normalized Conformal Prediction.
    """

    def __init__(
        self,
        random_state: int = 42,
        use_lightgbm: bool = True,
        n_estimators: int = 120,
        cv_folds: int = 5,
    ) -> None:
        self.random_state = random_state
        self.use_lightgbm = use_lightgbm
        self.n_estimators = n_estimators
        self.cv_folds = cv_folds

    def _build_base_learners(self, n_samples: int) -> List[Tuple[str, BaseEstimator]]:
        learners: List[Tuple[str, BaseEstimator]] = [
            (
                "ridge",
                Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=10.0))]),
            ),
            (
                "svr_rbf",
                Pipeline([("scaler", StandardScaler()), ("model", SVR(C=5.0, epsilon=0.1, kernel="rbf"))]),
            ),
            (
                "extra_trees",
                ExtraTreesRegressor(
                    n_estimators=self.n_estimators,
                    max_features="sqrt",
                    min_samples_leaf=1,
                    random_state=self.random_state,
                    n_jobs=-1,
                ),
            ),
            (
                "random_forest",
                RandomForestRegressor(
                    n_estimators=self.n_estimators,
                    max_features="sqrt",
                    min_samples_leaf=1,
                    random_state=self.random_state + 1,
                    n_jobs=-1,
                ),
            ),
        ]
        if self.use_lightgbm and _HAS_LGBM and n_samples >= 20:
            learners.append(
                (
                    "lightgbm",
                    LGBMRegressor(
                        n_estimators=max(50, self.n_estimators),
                        learning_rate=0.05,
                        num_leaves=15,
                        min_child_samples=max(3, min(10, n_samples // 8)),
                        subsample=0.8,
                        colsample_bytree=0.6,
                        random_state=self.random_state + 2,
                        verbose=-1,
                        n_jobs=-1,
                    ),
                )
            )
        return learners

    @staticmethod
    def _fit_estimator(est: BaseEstimator, X: np.ndarray, y: np.ndarray, sample_weight: Optional[np.ndarray]) -> None:
        if sample_weight is None:
            est.fit(X, y)
            return
        if isinstance(est, Pipeline):
            est.fit(X, y, model__sample_weight=sample_weight)
        else:
            est.fit(X, y, sample_weight=sample_weight)

    @staticmethod
    def _optimize_weights(oof_preds: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Find non-negative simplex weights minimizing OOF MSE with slight entropy-like smoothing."""
        m = oof_preds.shape[1]
        init_w = np.ones(m, dtype=float) / m

        def loss(w: np.ndarray) -> float:
            pred = oof_preds @ w
            mse = float(np.mean((y - pred) ** 2))
            # Mild L2 shrinkage toward uniform weights for few-shot stability
            reg = 0.02 * float(np.sum((w - init_w) ** 2))
            return mse + reg

        constraints = {"type": "eq", "fun": lambda w: np.sum(w) - 1.0}
        bounds = [(0.0, 1.0) for _ in range(m)]
        res = minimize(loss, init_w, method="SLSQP", bounds=bounds, constraints=constraints)
        if not res.success:
            return init_w
        w = np.clip(res.x, 0.0, 1.0)
        return w / np.sum(w)

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        sample_weight: Optional[np.ndarray] = None,
    ) -> "HybridMetalloproteinEnsemble":
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=float)
        n_samples = X.shape[0]
        learners = self._build_base_learners(n_samples)
        n_models = len(learners)

        # OOF predictions for optimal convex stacking weights
        n_splits = min(self.cv_folds, max(2, n_samples // 4))
        if n_samples >= 8 and n_splits >= 2:
            kf = KFold(n_splits=n_splits, shuffle=True, random_state=self.random_state)
            oof = np.zeros((n_samples, n_models), dtype=float)
            for tr_idx, va_idx in kf.split(X):
                sw_tr = sample_weight[tr_idx] if sample_weight is not None else None
                for m_idx, (_, template) in enumerate(learners):
                    est = clone(template)
                    self._fit_estimator(est, X[tr_idx], y[tr_idx], sw_tr)
                    oof[va_idx, m_idx] = est.predict(X[va_idx])
            self.weights_ = self._optimize_weights(oof, y)
        else:
            self.weights_ = np.ones(n_models, dtype=float) / n_models

        # Refit all base learners on full training data
        self.fitted_learners_: List[Tuple[str, BaseEstimator]] = []
        for name, template in learners:
            est = clone(template)
            self._fit_estimator(est, X, y, sample_weight)
            self.fitted_learners_.append((name, est))

        self.weight_dict_: Dict[str, float] = {
            name: float(w) for (name, _), w in zip(self.fitted_learners_, self.weights_)
        }
        return self

    def predict_members(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float32)
        preds = [est.predict(X) for _, est in self.fitted_learners_]
        return np.column_stack(preds)

    def predict(self, X: np.ndarray) -> np.ndarray:
        member_preds = self.predict_members(X)
        return member_preds @ self.weights_

    def predict_with_std(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Return (weighted_mean_prediction, ensemble_disagreement_std)."""
        member_preds = self.predict_members(X)
        mean_pred = member_preds @ self.weights_
        # Weighted standard deviation across heterogeneous base learners
        var = np.sum(((member_preds - mean_pred[:, None]) ** 2) * self.weights_[None, :], axis=1)
        std_pred = np.sqrt(np.maximum(var, 1e-8))
        return mean_pred, std_pred
