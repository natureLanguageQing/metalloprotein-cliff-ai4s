"""Automatic activity cliff detection and cliff-aware sample weighting."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence
import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator


@dataclass
class ActivityCliffPair:
    idx_i: int
    idx_j: int
    tanimoto: float
    delta_activity: float


@dataclass
class ActivityCliffSummary:
    is_cliff: np.ndarray
    max_cliff_delta: np.ndarray
    cliff_degree: np.ndarray
    pairs: List[ActivityCliffPair]
    cliff_fraction: float


def _compute_ecfp_fps(smiles_list: Sequence[str], radius: int = 2, n_bits: int = 2048):
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)
    fps = []
    for smi in smiles_list:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            raise ValueError(f"Invalid SMILES for cliff detection: {smi}")
        fps.append(gen.GetFingerprint(mol))
    return fps


def annotate_activity_cliffs(
    smiles_list: Sequence[str],
    y: Sequence[float],
    tanimoto_threshold: float = 0.85,
    delta_activity_threshold: float = 1.0,
    radius: int = 2,
    n_bits: int = 2048,
) -> ActivityCliffSummary:
    """Identify intra-set activity cliffs where Tanimoto >= threshold and |Δy| >= delta_threshold."""
    y_arr = np.asarray(y, dtype=float)
    n = len(smiles_list)
    if len(y_arr) != n:
        raise ValueError("smiles_list and y must have identical length.")

    fps = _compute_ecfp_fps(smiles_list, radius=radius, n_bits=n_bits)
    is_cliff = np.zeros(n, dtype=bool)
    max_delta = np.zeros(n, dtype=float)
    degree = np.zeros(n, dtype=int)
    pairs: List[ActivityCliffPair] = []

    for i in range(n):
        if i + 1 >= n:
            break
        sims = DataStructs.BulkTanimotoSimilarity(fps[i], fps[i + 1 :])
        for offset, sim in enumerate(sims):
            if sim >= tanimoto_threshold:
                j = i + 1 + offset
                delta = float(abs(y_arr[i] - y_arr[j]))
                if delta >= delta_activity_threshold:
                    is_cliff[i] = True
                    is_cliff[j] = True
                    degree[i] += 1
                    degree[j] += 1
                    if delta > max_delta[i]:
                        max_delta[i] = delta
                    if delta > max_delta[j]:
                        max_delta[j] = delta
                    pairs.append(ActivityCliffPair(idx_i=i, idx_j=j, tanimoto=float(sim), delta_activity=delta))

    return ActivityCliffSummary(
        is_cliff=is_cliff,
        max_cliff_delta=max_delta,
        cliff_degree=degree,
        pairs=pairs,
        cliff_fraction=float(is_cliff.mean()) if n > 0 else 0.0,
    )


def annotate_cross_split_cliffs(
    query_smiles: Sequence[str],
    query_y: Sequence[float],
    ref_smiles: Sequence[str],
    ref_y: Sequence[float],
    tanimoto_threshold: float = 0.70,
    delta_activity_threshold: float = 1.0,
    radius: int = 2,
    n_bits: int = 2048,
) -> np.ndarray:
    """Flag query (e.g. test) molecules that form an activity cliff with any reference (train) molecule.

    Under strict scaffold split, cross-split Tanimoto similarity is typically lower than intra-scaffold
    similarity, so a configurable threshold (e.g. 0.70) or combined intra-test cliffs can be evaluated.
    """
    q_y = np.asarray(query_y, dtype=float)
    r_y = np.asarray(ref_y, dtype=float)
    q_fps = _compute_ecfp_fps(query_smiles, radius=radius, n_bits=n_bits)
    r_fps = _compute_ecfp_fps(ref_smiles, radius=radius, n_bits=n_bits)

    flags = np.zeros(len(query_smiles), dtype=bool)
    for i, qfp in enumerate(q_fps):
        sims = DataStructs.BulkTanimotoSimilarity(qfp, r_fps)
        for j, sim in enumerate(sims):
            if sim >= tanimoto_threshold and abs(q_y[i] - r_y[j]) >= delta_activity_threshold:
                flags[i] = True
                break
    return flags


def compute_cliff_sample_weights(
    cliff_summary: ActivityCliffSummary,
    cliff_weight_multiplier: float = 2.0,
    delta_scale: float = 0.25,
) -> np.ndarray:
    """Compute sample weights emphasizing activity-cliff molecules during training."""
    weights = np.ones(len(cliff_summary.is_cliff), dtype=float)
    cliff_mask = cliff_summary.is_cliff
    if np.any(cliff_mask):
        weights[cliff_mask] = cliff_weight_multiplier + delta_scale * cliff_summary.max_cliff_delta[cliff_mask]
    # Normalize mean weight to 1.0 for numerical stability across estimators
    return weights / np.mean(weights)
