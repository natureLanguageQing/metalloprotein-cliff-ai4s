"""Domain-specific Metal-Binding Group (MBG / ZBG) SMARTS & HSAB coordination descriptors."""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple
import numpy as np
from rdkit import Chem


# 16 canonical metalloprotein chelator / zinc-binding group (ZBG) SMARTS patterns
MBG_SMARTS_LIBRARY: List[Tuple[str, str, int]] = [
    ("primary_sulfonamide", "[SX4](=O)(=O)[NH2]", 1),
    ("secondary_sulfonamide", "[SX4](=O)(=O)[NH1][#6]", 1),
    ("sulfamate", "[OX2][SX4](=O)(=O)[NH2]", 1),
    ("hydroxamic_acid", "[CX3](=O)[NH1][OH1]", 2),
    ("n_substituted_hydroxamate", "[CX3](=O)N([#6])[OH1]", 2),
    ("carboxylic_acid", "[CX3](=O)[OX2H1,OX1-]", 2),
    ("thiol", "[SX2H1]", 1),
    ("ortho_aminoanilide", "c1([NH2])c([NH1][CX3]=O)cccc1", 2),
    ("catechol", "c1([OH1])c([OH1])cccc1", 2),
    ("phosphonic_acid", "[PX4](=O)([OX2H1,OX1-])[OX2H1,OX1-]", 2),
    ("beta_diketone", "[CX3](=O)[CH2,CH1][CX3](=O)", 2),
    ("hydroxypyridinone", "c1cc(=O)c([OH1])c[nH,n]1", 2),
    ("imidazole_n_donor", "c1cnc[nH]1", 1),
    ("triazole_tetrazole", "[nX2]1[nX2][nX2,c][nX2,c][nX2,nH,c]1", 1),
    ("thiourea_thione", "[NX3][CX3](=[SX1])[NX3]", 2),
    ("hydrazide_acylhydrazone", "[CX3](=O)[NH1][NX3,NX2]", 2),
]

# Donor atoms for HSAB (Hard/Soft Acid-Base) coordination profiling
HARD_DONOR_SMARTS = Chem.MolFromSmarts("[#8,#7;H0,H1,H2;!-1,!+1]")
SOFT_DONOR_SMARTS = Chem.MolFromSmarts("[#16,#15;X1,X2,X3]")
DONOR_ATOM_SMARTS = Chem.MolFromSmarts("[#7,#8,#16,#15]")


class MetalChelatorFeaturizer:
    """Extract metalloprotein-specific Metal-Binding Group (MBG/ZBG) and HSAB features."""

    def __init__(self) -> None:
        self._compiled: List[Tuple[str, Chem.Mol, int]] = []
        for name, smarts, denticity in MBG_SMARTS_LIBRARY:
            patt = Chem.MolFromSmarts(smarts)
            if patt is None:
                raise RuntimeError(f"Failed to compile MBG SMARTS: {name} -> {smarts}")
            self._compiled.append((name, patt, denticity))

    @property
    def feature_names(self) -> List[str]:
        names = [f"mbg_count_{name}" for name, _, _ in self._compiled]
        names.extend(
            [
                "mbg_has_any",
                "mbg_total_hits",
                "mbg_max_denticity",
                "mbg_atom_fraction",
                "hsab_hard_donors",
                "hsab_soft_donors",
                "hsab_soft_ratio",
                "mbg_terminal_exposure",
            ]
        )
        return names

    def get_mbg_atom_indices(self, mol: Chem.Mol) -> List[int]:
        """Return sorted unique atom indices belonging to any matched MBG pattern."""
        matched_atoms = set()
        for _, patt, _ in self._compiled:
            for match in mol.GetSubstructMatches(patt):
                matched_atoms.update(match)
        if not matched_atoms:
            # Fallback to potential heteroatom donors if no canonical ZBG is present
            for match in mol.GetSubstructMatches(DONOR_ATOM_SMARTS):
                matched_atoms.update(match)
        return sorted(matched_atoms)

    def featurize_mol(self, mol: Chem.Mol) -> np.ndarray:
        n_heavy = max(1, mol.GetNumHeavyAtoms())
        counts = []
        matched_atoms = set()
        max_denticity = 0

        for _, patt, denticity in self._compiled:
            matches = mol.GetSubstructMatches(patt)
            c = len(matches)
            counts.append(float(c))
            if c > 0:
                max_denticity = max(max_denticity, denticity)
                for m in matches:
                    matched_atoms.update(m)

        total_hits = float(sum(counts))
        has_any = 1.0 if total_hits > 0 else 0.0
        mbg_atom_frac = float(len(matched_atoms)) / float(n_heavy)

        hard_donors = float(len(mol.GetSubstructMatches(HARD_DONOR_SMARTS)))
        soft_donors = float(len(mol.GetSubstructMatches(SOFT_DONOR_SMARTS)))
        soft_ratio = soft_donors / max(1.0, hard_donors + soft_donors)

        # Terminal exposure proxy: fraction of MBG atoms with degree <= 2 (sterically accessible for metal coordination)
        if matched_atoms:
            exposed = sum(1 for idx in matched_atoms if mol.GetAtomWithIdx(idx).GetDegree() <= 2)
            terminal_exposure = float(exposed) / float(len(matched_atoms))
        else:
            terminal_exposure = 0.0

        summary = [
            has_any,
            total_hits,
            float(max_denticity),
            mbg_atom_frac,
            hard_donors / 10.0,
            soft_donors / 5.0,
            soft_ratio,
            terminal_exposure,
        ]
        return np.array(counts + summary, dtype=np.float32)

    def transform(self, smiles_list: Sequence[str]) -> np.ndarray:
        rows = []
        for smi in smiles_list:
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                raise ValueError(f"Invalid SMILES in MetalChelatorFeaturizer: {smi}")
            rows.append(self.featurize_mol(mol))
        return np.vstack(rows)
