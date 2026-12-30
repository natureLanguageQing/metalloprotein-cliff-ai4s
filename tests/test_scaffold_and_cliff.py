"""Unit tests for strict Bemis-Murcko scaffold splitting and activity cliff detection."""

import numpy as np
from metacliff.data.scaffold_split import bemis_murcko_scaffold_split, compute_murcko_scaffold
from metacliff.data.activity_cliff import annotate_activity_cliffs, compute_cliff_sample_weights


def test_bemis_murcko_zero_scaffold_leakage():
    # 12 diverse scaffolds covering sulfonamides, hydroxamates, benzamides, heterocycles
    smiles = [
        "NS(=O)(=O)c1ccccc1",
        "NS(=O)(=O)c1ccc(C)cc1",
        "NS(=O)(=O)c1ccc(Cl)cc1",
        "NS(=O)(=O)c1ccc2ccccc2c1",
        "NS(=O)(=O)c1nnc(NC(C)=O)s1",
        "O=C(NO)c1ccccc1",
        "O=C(NO)CCCCCC(=O)Nc1ccccc1",
        "O=C(NO)c1ccc(-c2ccccc2)cc1",
        "Nc1ccccc1NC(=O)c1cccnc1",
        "O=C(O)c1ccc2[nH]ccc2c1",
        "Sc1ccc2ccccc2c1",
        "O=C(NO)c1cccs1",
    ]
    split = bemis_murcko_scaffold_split(smiles, train_ratio=0.5, calib_ratio=0.25, test_ratio=0.25, seed=42)
    assert split.verify_zero_leakage()
    assert len(split.train_idx) + len(split.calib_idx) + len(split.test_idx) == len(smiles)
    assert len(set(split.train_idx) & set(split.calib_idx)) == 0
    assert len(set(split.train_idx) & set(split.test_idx)) == 0
    assert len(set(split.calib_idx) & set(split.test_idx)) == 0


def test_few_shot_subsample_preserves_zero_leakage():
    smiles = [
        "NS(=O)(=O)c1ccccc1",
        "NS(=O)(=O)c1ccc(F)cc1",
        "NS(=O)(=O)c1ccc2ccccc2c1",
        "NS(=O)(=O)c1nnc(NC(C)=O)s1",
        "O=C(NO)c1ccccc1",
        "O=C(NO)c1ccc(-c2ccccc2)cc1",
        "Nc1ccccc1NC(=O)c1cccnc1",
        "O=C(O)c1ccc2[nH]ccc2c1",
        "Sc1ccc2ccccc2c1",
        "O=C(NO)c1cccs1",
    ]
    split = bemis_murcko_scaffold_split(smiles, few_shot_train_limit=3, seed=7)
    assert len(split.train_idx) == 3
    assert split.verify_zero_leakage()


def test_activity_cliff_detection_and_weights():
    # Two near-identical sulfonamides with ΔpActivity = 2.5 (cliff) + one unrelated molecule
    smiles = [
        "NS(=O)(=O)c1ccc(CCc2ccccc2)cc1",
        "NS(=O)(=O)c1ccc(CCc2ccc(F)cc2)cc1",
        "O=C(NO)CCCCCC(=O)Nc1ccc2ccccc2c1",
    ]
    y = [8.5, 6.0, 7.2]
    summary = annotate_activity_cliffs(smiles, y, tanimoto_threshold=0.55, delta_activity_threshold=1.0)
    assert summary.is_cliff[0] and summary.is_cliff[1]
    assert not summary.is_cliff[2]
    assert len(summary.pairs) == 1
    assert np.isclose(summary.pairs[0].delta_activity, 2.5)

    weights = compute_cliff_sample_weights(summary)
    assert np.isclose(weights.mean(), 1.0)
    assert weights[0] > weights[2]
