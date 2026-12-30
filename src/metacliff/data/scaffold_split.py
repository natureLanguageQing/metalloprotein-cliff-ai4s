"""Strict Bemis-Murcko scaffold splitting with zero scaffold leakage across train/calib/test."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence
import numpy as np
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold


@dataclass
class ScaffoldSplitResult:
    train_idx: np.ndarray
    calib_idx: np.ndarray
    test_idx: np.ndarray
    scaffolds: List[str]
    n_unique_scaffolds: int

    def verify_zero_leakage(self) -> bool:
        """Return True iff train, calibration, and test sets share zero Murcko scaffolds."""
        train_scaf = {self.scaffolds[i] for i in self.train_idx}
        calib_scaf = {self.scaffolds[i] for i in self.calib_idx}
        test_scaf = {self.scaffolds[i] for i in self.test_idx}
        return (
            len(train_scaf & calib_scaf) == 0
            and len(train_scaf & test_scaf) == 0
            and len(calib_scaf & test_scaf) == 0
        )


def compute_murcko_scaffold(smiles: str, include_chirality: bool = False) -> str:
    """Compute canonical Bemis-Murcko scaffold SMILES; fallback to canonical SMILES for acyclic mols."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles}")
    scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=include_chirality)
    if not scaffold:
        return f"ACYCLIC::{Chem.MolToSmiles(mol, canonical=True)}"
    return scaffold


def bemis_murcko_scaffold_split(
    smiles_list: Sequence[str],
    train_ratio: float = 0.60,
    calib_ratio: float = 0.20,
    test_ratio: float = 0.20,
    seed: Optional[int] = 42,
    balanced: bool = True,
    few_shot_train_limit: Optional[int] = None,
) -> ScaffoldSplitResult:
    """Partition molecules into disjoint train / calibration / test sets by Murcko scaffold.

    Parameters
    ----------
    smiles_list : Sequence[str]
        List of SMILES strings.
    train_ratio, calib_ratio, test_ratio : float
        Target proportions summing to 1.0.
    seed : Optional[int]
        Random seed used for tie-breaking / balanced scaffold shuffling and few-shot subsampling.
    balanced : bool
        If True, large scaffolds go to train first while medium/small scaffolds are shuffled
        so calibration and test sets receive diverse chemical series.
        If False, deterministic size-descending greedy assignment (classic MoleculeNet style).
    few_shot_train_limit : Optional[int]
        If set and smaller than the train split size, subsamples the training indices
        strictly within the train scaffold pool (preserving zero leakage).
    """
    if not np.isclose(train_ratio + calib_ratio + test_ratio, 1.0, atol=1e-6):
        raise ValueError("train_ratio + calib_ratio + test_ratio must equal 1.0")

    n_total = len(smiles_list)
    if n_total < 3:
        raise ValueError("Need at least 3 molecules to create train/calib/test splits.")

    scaffolds = [compute_murcko_scaffold(s) for s in smiles_list]
    scaffold_to_indices: Dict[str, List[int]] = defaultdict(list)
    for idx, scaf in enumerate(scaffolds):
        scaffold_to_indices[scaf].append(idx)

    groups = list(scaffold_to_indices.values())
    if len(groups) < 3:
        raise ValueError(
            f"Only {len(groups)} unique scaffolds found; at least 3 are required for strict 3-way scaffold split."
        )

    rng = np.random.default_rng(seed)
    if balanced:
        # Sort descending, keep very large scaffolds first, shuffle smaller buckets for diversity
        groups.sort(key=lambda g: (-len(g), g[0]))
        large_cutoff = max(2, int(0.05 * n_total))
        large_groups = [g for g in groups if len(g) >= large_cutoff]
        small_groups = [g for g in groups if len(g) < large_cutoff]
        perm = rng.permutation(len(small_groups))
        ordered_groups = large_groups + [small_groups[i] for i in perm]
    else:
        ordered_groups = sorted(groups, key=lambda g: (-len(g), g[0]))

    n_train_target = max(1, int(round(train_ratio * n_total)))
    n_calib_target = max(1, int(round(calib_ratio * n_total)))

    train_idx: List[int] = []
    calib_idx: List[int] = []
    test_idx: List[int] = []

    # Reserve at least 1 group for each split when possible
    for i, grp in enumerate(ordered_groups):
        remaining_groups = len(ordered_groups) - i
        if len(test_idx) == 0 and remaining_groups == 1:
            test_idx.extend(grp)
        elif len(calib_idx) == 0 and remaining_groups <= 2 and len(train_idx) > 0:
            calib_idx.extend(grp)
        elif len(train_idx) + len(grp) <= n_train_target or len(train_idx) == 0:
            train_idx.extend(grp)
        elif len(calib_idx) + len(grp) <= n_calib_target or len(calib_idx) == 0:
            calib_idx.extend(grp)
        else:
            test_idx.extend(grp)

    if few_shot_train_limit is not None and few_shot_train_limit < len(train_idx):
        chosen = rng.choice(train_idx, size=few_shot_train_limit, replace=False)
        train_idx = sorted(int(x) for x in chosen)

    result = ScaffoldSplitResult(
        train_idx=np.array(sorted(train_idx), dtype=int),
        calib_idx=np.array(sorted(calib_idx), dtype=int),
        test_idx=np.array(sorted(test_idx), dtype=int),
        scaffolds=scaffolds,
        n_unique_scaffolds=len(groups),
    )
    assert result.verify_zero_leakage(), "Scaffold leakage detected!"
    return result
