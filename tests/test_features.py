"""Unit tests for 2D fingerprints, Metal-Binding Group (MBG) features, and 3D coordination priors."""

import numpy as np
from metacliff.features.metal_chelators import MetalChelatorFeaturizer
from metacliff.features.geometry_3d import Coordination3DFeaturizer
from metacliff.features.hybrid_featurizer import HybridMetalloproteinFeaturizer


def test_mbg_chelator_detection_ca2_and_hdac6():
    featurizer = MetalChelatorFeaturizer()
    names = featurizer.feature_names
    smiles = [
        "NS(=O)(=O)c1nnc(NC(C)=O)s1",          # Acetazolamide (CA-II primary sulfonamide ZBG)
        "O=C(NO)CCCCCCC(=O)Nc1ccccc1",         # Vorinostat / SAHA (HDAC hydroxamic acid ZBG)
        "Nc1ccccc1NC(=O)c1ccc(CN)cc1",         # Ortho-aminoanilide ZBG
        "CCCCCC",                              # Alkane control (no ZBG)
    ]
    X = featurizer.transform(smiles)
    assert X.shape == (4, len(names))

    idx_prim_sulf = names.index("mbg_count_primary_sulfonamide")
    idx_hydrox = names.index("mbg_count_hydroxamic_acid")
    idx_oaa = names.index("mbg_count_ortho_aminoanilide")
    idx_has_any = names.index("mbg_has_any")

    assert X[0, idx_prim_sulf] >= 1.0
    assert X[1, idx_hydrox] >= 1.0
    assert X[2, idx_oaa] >= 1.0
    assert X[3, idx_has_any] == 0.0


def test_3d_coordination_geometry_priors():
    geom = Coordination3DFeaturizer(random_seed=42)
    smiles = [
        "NS(=O)(=O)c1ccc(C(=O)Nc2ccccc2)cc1",
        "O=C(NO)CCCCCCC(=O)Nc1ccccc1",
    ]
    X3d = geom.transform(smiles)
    assert X3d.shape == (2, len(geom.feature_names))
    assert np.all(np.isfinite(X3d))
    # Both drug-like ligands should successfully embed in 3D and yield non-zero radius of gyration
    assert np.all(X3d[:, 0] == 1.0)
    rg_idx = geom.feature_names.index("geom3d_radius_of_gyration")
    assert np.all(X3d[:, rg_idx] > 0.0)


def test_hybrid_featurizer_ablation_modes():
    smiles = [
        "NS(=O)(=O)c1ccccc1",
        "O=C(NO)c1ccc(-c2ccccc2)cc1",
    ]
    f_2d = HybridMetalloproteinFeaturizer(use_2d=True, use_mbg=False, use_3d=False, ecfp_bits=256)
    f_full = HybridMetalloproteinFeaturizer(use_2d=True, use_mbg=True, use_3d=True, ecfp_bits=256)

    X_2d = f_2d.transform(smiles)
    X_full = f_full.transform(smiles)
    assert X_full.shape[1] > X_2d.shape[1]
    assert set(f_full.spec.block_slices.keys()) == {"2d", "mbg", "3d"}
    assert np.all(np.isfinite(X_full))
