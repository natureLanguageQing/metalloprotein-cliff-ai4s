"""2D molecular fingerprint featurizer (ECFP4 + MACCS keys + basic physchem)."""

from __future__ import annotations

from typing import List, Sequence
import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors, MACCSkeys, rdFingerprintGenerator


class FingerprintFeaturizer:
    """Extract 2D ECFP4 (Morgan) and MACCS fingerprints from SMILES."""

    def __init__(
        self,
        radius: int = 2,
        n_bits: int = 1024,
        use_maccs: bool = True,
        use_physchem: bool = True,
    ) -> None:
        self.radius = radius
        self.n_bits = n_bits
        self.use_maccs = use_maccs
        self.use_physchem = use_physchem
        self._morgan_gen = rdFingerprintGenerator.GetMorganGenerator(
            radius=self.radius, fpSize=self.n_bits
        )

    @property
    def feature_names(self) -> List[str]:
        names = [f"ecfp{self.radius * 2}_{i}" for i in range(self.n_bits)]
        if self.use_maccs:
            names.extend([f"maccs_{i}" for i in range(167)])
        if self.use_physchem:
            names.extend(
                [
                    "physchem_mw",
                    "physchem_logp",
                    "physchem_tpsa",
                    "physchem_hbd",
                    "physchem_hba",
                    "physchem_rotbonds",
                    "physchem_aromatic_rings",
                    "physchem_fsp3",
                ]
            )
        return names

    def featurize_mol(self, mol: Chem.Mol) -> np.ndarray:
        parts = [self._morgan_gen.GetFingerprintAsNumPy(mol).astype(np.float32)]
        if self.use_maccs:
            maccs_fp = MACCSkeys.GenMACCSKeys(mol)
            arr = np.zeros((167,), dtype=np.float32)
            for idx in maccs_fp.GetOnBits():
                arr[idx] = 1.0
            parts.append(arr)
        if self.use_physchem:
            physchem = np.array(
                [
                    Descriptors.MolWt(mol) / 500.0,
                    Descriptors.MolLogP(mol) / 5.0,
                    Descriptors.TPSA(mol) / 140.0,
                    Descriptors.NumHDonors(mol) / 5.0,
                    Descriptors.NumHAcceptors(mol) / 10.0,
                    Descriptors.NumRotatableBonds(mol) / 10.0,
                    Descriptors.NumAromaticRings(mol) / 5.0,
                    Descriptors.FractionCSP3(mol),
                ],
                dtype=np.float32,
            )
            parts.append(physchem)
        return np.concatenate(parts, axis=0)

    def transform(self, smiles_list: Sequence[str]) -> np.ndarray:
        rows = []
        for smi in smiles_list:
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                raise ValueError(f"Invalid SMILES in FingerprintFeaturizer: {smi}")
            rows.append(self.featurize_mol(mol))
        return np.vstack(rows)
