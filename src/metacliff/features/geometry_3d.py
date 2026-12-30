"""3D physical geometry and metal-coordination spatial prior featurizer."""

from __future__ import annotations

from typing import List, Optional, Sequence
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors3D, rdMolDescriptors
from .metal_chelators import MetalChelatorFeaturizer


class Coordination3DFeaturizer:
    """Generate ETKDGv3+MMFF94 3D conformers and extract coordination-geometry + 3D shape priors.

    Features capture:
    1. Donor-donor 3D bite distances (2.2-3.4 A window optimal for 5/6-membered chelate rings).
    2. MBG centroid offset from molecular centroid (captures warhead/linker protrusion into narrow
       metalloprotein catalytic tunnels such as CA-II and HDAC6).
    3. 3D molecular shape descriptors (RadiusOfGyration, Asphericity, Eccentricity, NPR1/NPR2,
       SpherocityIndex, LabuteASA, 3D bounding-box span).
    """

    def __init__(
        self,
        random_seed: int = 42,
        max_embed_attempts: int = 3,
        optimize_mmff: bool = True,
    ) -> None:
        self.random_seed = random_seed
        self.max_embed_attempts = max_embed_attempts
        self.optimize_mmff = optimize_mmff
        self._mbg = MetalChelatorFeaturizer()

    @property
    def feature_names(self) -> List[str]:
        return [
            "geom3d_embed_success",
            "geom3d_donor_dist_min",
            "geom3d_donor_dist_mean",
            "geom3d_donor_dist_max",
            "geom3d_donor_dist_std",
            "geom3d_chelate_bite_pairs",
            "geom3d_mbg_centroid_offset",
            "geom3d_mbg_max_radial_reach",
            "geom3d_radius_of_gyration",
            "geom3d_asphericity",
            "geom3d_eccentricity",
            "geom3d_npr1",
            "geom3d_npr2",
            "geom3d_spherocity",
            "geom3d_labute_asa",
            "geom3d_bbox_span_max",
            "geom3d_bbox_aspect_ratio",
        ]

    def _embed_3d(self, mol: Chem.Mol) -> Optional[Chem.Mol]:
        mol_h = Chem.AddHs(mol)
        params = AllChem.ETKDGv3()
        params.randomSeed = self.random_seed
        params.useSmallRingTorsions = True
        params.useMacrocycleTorsions = True

        cid = -1
        for attempt in range(self.max_embed_attempts):
            params.randomSeed = self.random_seed + attempt * 17
            cid = AllChem.EmbedMolecule(mol_h, params)
            if cid >= 0:
                break
        if cid < 0:
            # Fallback to random coordinates
            params.useRandomCoords = True
            cid = AllChem.EmbedMolecule(mol_h, params)
        if cid < 0:
            return None

        if self.optimize_mmff:
            try:
                if AllChem.MMFFHasAllMoleculeParams(mol_h):
                    AllChem.MMFFOptimizeMolecule(mol_h, maxIters=150)
                else:
                    AllChem.UFFOptimizeMolecule(mol_h, maxIters=150)
            except Exception:
                pass
        return Chem.RemoveHs(mol_h)

    def featurize_mol(self, mol: Chem.Mol) -> np.ndarray:
        mol3d = self._embed_3d(mol)
        labute_asa = float(rdMolDescriptors.CalcLabuteASA(mol)) / 200.0

        if mol3d is None or mol3d.GetNumConformers() == 0:
            vec = np.zeros(len(self.feature_names), dtype=np.float32)
            vec[14] = labute_asa
            return vec

        conf = mol3d.GetConformer()
        n_atoms = mol3d.GetNumAtoms()
        coords = np.array(
            [[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z] for i in range(n_atoms)],
            dtype=np.float64,
        )

        mol_centroid = coords.mean(axis=0)
        radial_dists = np.linalg.norm(coords - mol_centroid, axis=1)
        max_mol_radius = max(1e-6, float(radial_dists.max()))

        # Donor / MBG atom 3D spatial geometry
        mbg_indices = [i for i in self._mbg.get_mbg_atom_indices(mol3d) if i < n_atoms]
        donor_indices = [
            i
            for i in mbg_indices
            if mol3d.GetAtomWithIdx(i).GetAtomicNum() in (7, 8, 15, 16)
        ]
        if len(donor_indices) < 2:
            donor_indices = [
                i for i in range(n_atoms) if mol3d.GetAtomWithIdx(i).GetAtomicNum() in (7, 8, 15, 16)
            ]

        if len(donor_indices) >= 2:
            d_coords = coords[donor_indices]
            diff = d_coords[:, None, :] - d_coords[None, :, :]
            dmat = np.linalg.norm(diff, axis=-1)
            triu = dmat[np.triu_indices(len(donor_indices), k=1)]
            d_min = float(triu.min())
            d_mean = float(triu.mean())
            d_max = float(triu.max())
            d_std = float(triu.std())
            # Optimal 5/6-membered chelate ring donor-donor bite distance window: 2.2 - 3.4 A
            chelate_bite_pairs = float(np.sum((triu >= 2.2) & (triu <= 3.4)))
        else:
            d_min = d_mean = d_max = d_std = chelate_bite_pairs = 0.0

        if mbg_indices:
            mbg_coords = coords[mbg_indices]
            mbg_centroid = mbg_coords.mean(axis=0)
            mbg_offset = float(np.linalg.norm(mbg_centroid - mol_centroid)) / max_mol_radius
            mbg_max_reach = float(np.linalg.norm(mbg_coords - mol_centroid, axis=1).max()) / max_mol_radius
        else:
            mbg_offset = 0.0
            mbg_max_reach = 0.0

        # 3D shape descriptors
        try:
            rg = float(Descriptors3D.RadiusOfGyration(mol3d)) / 10.0
            asph = float(Descriptors3D.Asphericity(mol3d))
            ecc = float(Descriptors3D.Eccentricity(mol3d))
            npr1 = float(Descriptors3D.NPR1(mol3d))
            npr2 = float(Descriptors3D.NPR2(mol3d))
            spher = float(Descriptors3D.SpherocityIndex(mol3d))
        except Exception:
            rg = asph = ecc = npr1 = npr2 = spher = 0.0

        # 3D bounding box via PCA principal axes
        centered = coords - mol_centroid
        if centered.shape[0] >= 3:
            _, _, vt = np.linalg.svd(centered, full_matrices=False)
            proj = centered @ vt.T
            spans = proj.max(axis=0) - proj.min(axis=0)
            span_max = float(spans[0]) / 20.0
            aspect = float(spans[0] / max(0.5, spans[1]))
        else:
            span_max = 0.0
            aspect = 1.0

        vec = np.array(
            [
                1.0,
                d_min / 5.0,
                d_mean / 10.0,
                d_max / 15.0,
                d_std / 5.0,
                chelate_bite_pairs / 5.0,
                mbg_offset,
                mbg_max_reach,
                rg,
                asph,
                ecc,
                npr1,
                npr2,
                spher,
                labute_asa,
                span_max,
                min(aspect, 10.0) / 10.0,
            ],
            dtype=np.float32,
        )
        return np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)

    def transform(self, smiles_list: Sequence[str]) -> np.ndarray:
        rows = []
        for smi in smiles_list:
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                raise ValueError(f"Invalid SMILES in Coordination3DFeaturizer: {smi}")
            rows.append(self.featurize_mol(mol))
        return np.vstack(rows)
