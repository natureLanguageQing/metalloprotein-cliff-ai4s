"""End-to-end few-shot metalloprotein activity cliff & conformal UQ benchmark pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence
import numpy as np

from .data.scaffold_split import bemis_murcko_scaffold_split
from .data.activity_cliff import (
    annotate_activity_cliffs,
    annotate_cross_split_cliffs,
    compute_cliff_sample_weights,
)
from .features.hybrid_featurizer import HybridMetalloproteinFeaturizer
from .models.hybrid_ensemble import HybridMetalloproteinEnsemble
from .models.conformal import SplitConformalRegressor, ConformalPredictionResult
from .evaluation.metrics import evaluate_predictions


@dataclass
class ExperimentOutput:
    mode_name: str
    metrics: Dict[str, Optional[float]]
    ensemble_weights: Dict[str, float]
    conformal_result: ConformalPredictionResult
    y_test: np.ndarray
    test_cliff_mask: np.ndarray
    split_sizes: Dict[str, int]
    n_unique_scaffolds: int
    n_train_cliff_pairs: int


def run_single_experiment(
    smiles_list: Sequence[str],
    y: Sequence[float],
    mode_name: str = "Full_Hybrid_2D_MBG_3D",
    use_2d: bool = True,
    use_mbg: bool = True,
    use_3d: bool = True,
    alpha: float = 0.10,
    conformal_mode: str = "normalized",
    few_shot_train_limit: Optional[int] = None,
    tanimoto_threshold: float = 0.85,
    delta_activity_threshold: float = 1.0,
    seed: int = 42,
    n_estimators: int = 100,
    use_lightgbm: bool = True,
) -> ExperimentOutput:
    """Execute one complete scaffold-split -> cliff-weighted hybrid ensemble -> conformal UQ run."""
    smiles_arr = list(smiles_list)
    y_arr = np.asarray(y, dtype=float)

    split = bemis_murcko_scaffold_split(
        smiles_arr,
        train_ratio=0.60,
        calib_ratio=0.20,
        test_ratio=0.20,
        seed=seed,
        balanced=True,
        few_shot_train_limit=few_shot_train_limit,
    )

    featurizer = HybridMetalloproteinFeaturizer(
        use_2d=use_2d,
        use_mbg=use_mbg,
        use_3d=use_3d,
        conformer_seed=seed,
    )
    X_all = featurizer.transform(smiles_arr)

    X_train, y_train = X_all[split.train_idx], y_arr[split.train_idx]
    X_calib, y_calib = X_all[split.calib_idx], y_arr[split.calib_idx]
    X_test, y_test = X_all[split.test_idx], y_arr[split.test_idx]

    train_smiles = [smiles_arr[i] for i in split.train_idx]
    test_smiles = [smiles_arr[i] for i in split.test_idx]

    # Annotate intra-train cliffs for cliff-aware sample weighting
    train_cliffs = annotate_activity_cliffs(
        train_smiles,
        y_train,
        tanimoto_threshold=tanimoto_threshold,
        delta_activity_threshold=delta_activity_threshold,
    )
    sample_weights = compute_cliff_sample_weights(train_cliffs)

    # Annotate test cliffs (union of intra-test cliffs and cross-split train-test cliffs)
    intra_test_cliffs = annotate_activity_cliffs(
        test_smiles,
        y_test,
        tanimoto_threshold=tanimoto_threshold,
        delta_activity_threshold=delta_activity_threshold,
    )
    cross_test_cliffs = annotate_cross_split_cliffs(
        test_smiles,
        y_test,
        train_smiles,
        y_train,
        tanimoto_threshold=max(0.65, tanimoto_threshold - 0.15),
        delta_activity_threshold=delta_activity_threshold,
    )
    test_cliff_mask = intra_test_cliffs.is_cliff | cross_test_cliffs

    # Train hybrid ensemble + Split Conformal calibration
    ensemble = HybridMetalloproteinEnsemble(
        random_state=seed,
        use_lightgbm=use_lightgbm,
        n_estimators=n_estimators,
    )
    ensemble.fit(X_train, y_train, sample_weight=sample_weights)

    conformal = SplitConformalRegressor(
        base_model=ensemble,
        alpha=alpha,
        mode=conformal_mode,
    ).calibrate(X_calib, y_calib)
    cp_res = conformal.predict_interval(X_test)

    metrics = evaluate_predictions(
        y_true=y_test,
        y_pred=cp_res.y_pred,
        lower=cp_res.lower,
        upper=cp_res.upper,
        cliff_mask=test_cliff_mask,
        alpha=alpha,
    )

    return ExperimentOutput(
        mode_name=mode_name,
        metrics=metrics,
        ensemble_weights=ensemble.weight_dict_,
        conformal_result=cp_res,
        y_test=y_test,
        test_cliff_mask=test_cliff_mask,
        split_sizes={
            "train": int(len(split.train_idx)),
            "calib": int(len(split.calib_idx)),
            "test": int(len(split.test_idx)),
        },
        n_unique_scaffolds=split.n_unique_scaffolds,
        n_train_cliff_pairs=len(train_cliffs.pairs),
    )
