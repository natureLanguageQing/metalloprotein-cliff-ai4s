"""End-to-end smoke test for Hybrid Ensemble + Split Conformal 90% coverage guarantee."""

import numpy as np
from metacliff.models.hybrid_ensemble import HybridMetalloproteinEnsemble
from metacliff.models.conformal import SplitConformalRegressor
from metacliff.pipeline import run_single_experiment


def test_split_conformal_finite_sample_coverage_synthetic():
    """Verify empirical coverage >= ~0.90 on exchangeable synthetic heteroscedastic data."""
    rng = np.random.default_rng(42)
    n_train, n_calib, n_test = 120, 100, 200
    d = 12
    X = rng.normal(size=(n_train + n_calib + n_test, d)).astype(np.float32)
    beta = rng.normal(size=d)
    noise_scale = 0.25 + 0.5 * np.abs(X[:, 0])
    y = X @ beta + rng.normal(scale=noise_scale)

    X_tr, y_tr = X[:n_train], y[:n_train]
    X_cal, y_cal = X[n_train : n_train + n_calib], y[n_train : n_train + n_calib]
    X_te, y_te = X[n_train + n_calib :], y[n_train + n_calib :]

    ens = HybridMetalloproteinEnsemble(random_state=42, use_lightgbm=False, n_estimators=40, cv_folds=3)
    ens.fit(X_tr, y_tr)

    for mode in ("standard", "normalized", "mondrian_cliff"):
        cp = SplitConformalRegressor(ens, alpha=0.10, mode=mode).calibrate(X_cal, y_cal)
        res = cp.predict_interval(X_te)
        coverage = float(np.mean((y_te >= res.lower) & (y_te <= res.upper)))
        # Under finite sample (n_calib=100, n_test=200), 90% nominal coverage should stay well above 0.84
        assert coverage >= 0.84, f"Mode {mode} coverage too low: {coverage:.3f}"
        assert np.all(res.upper >= res.lower)


def test_end_to_end_pipeline_smoke():
    """Lightweight end-to-end smoke test on 24 realistic metalloprotein inhibitor SMILES."""
    dataset = [
        ("NS(=O)(=O)c1ccccc1", 6.1),
        ("NS(=O)(=O)c1ccc(C)cc1", 6.5),
        ("NS(=O)(=O)c1ccc(Cl)cc1", 7.8),
        ("NS(=O)(=O)c1ccc(F)cc1", 7.4),
        ("NS(=O)(=O)c1ccc2ccccc2c1", 8.1),
        ("NS(=O)(=O)c1nnc(NC(C)=O)s1", 7.9),
        ("NS(=O)(=O)c1nnc(NC(=O)CC)s1", 8.2),
        ("NS(=O)(=O)c1cc2ccccc2s1", 7.7),
        ("NS(=O)(=O)c1ccc(NC(=O)c2ccccc2)cc1", 8.5),
        ("NS(=O)(=O)c1ccc(OCC)cc1", 6.9),
        ("O=C(NO)CCCCCCC(=O)Nc1ccccc1", 7.6),
        ("O=C(NO)CCCCCC(=O)Nc1ccc(C)cc1", 7.2),
        ("O=C(NO)c1ccc(-c2ccccc2)cc1", 8.0),
        ("O=C(NO)c1ccc(CNc2ccccc2)cc1", 8.4),
        ("O=C(NO)c1cccs1", 5.8),
        ("O=C(NO)c1ccc2ccccc2c1", 7.3),
        ("Nc1ccccc1NC(=O)c1cccnc1", 6.4),
        ("Nc1ccccc1NC(=O)c1ccc(-c2ccccc2)cc1", 7.1),
        ("O=C(O)c1ccc2[nH]ccc2c1", 5.2),
        ("O=C(O)c1ccc(NS(=O)(=O)c2ccccc2)cc1", 5.9),
        ("Sc1ccc2ccccc2c1", 5.5),
        ("Sc1nnc(-c2ccccc2)s1", 6.0),
        ("O=C(O)CCc1ccc(O)c(O)c1", 5.4),
        ("NS(=O)(=O)c1ccc(S(=O)(=O)N)cc1", 7.5),
    ]
    smiles = [s for s, _ in dataset]
    y = [v for _, v in dataset]

    out = run_single_experiment(
        smiles_list=smiles,
        y=y,
        mode_name="Full_Hybrid_Smoke",
        use_2d=True,
        use_mbg=True,
        use_3d=True,
        alpha=0.10,
        conformal_mode="normalized",
        seed=42,
        n_estimators=25,
        use_lightgbm=False,
    )
    assert out.metrics["rmse"] is not None and np.isfinite(out.metrics["rmse"])
    assert out.metrics["picp"] is not None and 0.0 <= out.metrics["picp"] <= 1.0
    assert out.metrics["mpiw"] is not None and out.metrics["mpiw"] > 0.0
    assert sum(out.split_sizes.values()) == len(dataset)
    assert np.isclose(sum(out.ensemble_weights.values()), 1.0)
