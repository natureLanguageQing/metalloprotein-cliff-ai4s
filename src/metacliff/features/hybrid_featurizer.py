"""Unified multi-modal featurizer fusing 2D fingerprints, MBG chelator features, and 3D coordination priors."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple
import numpy as np
from .fingerprints import FingerprintFeaturizer
from .metal_chelators import MetalChelatorFeaturizer
from .geometry_3d import Coordination3DFeaturizer


@dataclass
class FeatureBlockSpec:
    block_slices: Dict[str, Tuple[int, int]]
    feature_names: List[str]


class HybridMetalloproteinFeaturizer:
    """Fuse 2D (ECFP4 + MACCS), Metal-Binding Group (MBG), and 3D Coordination Priors."""

    def __init__(
        self,
        use_2d: bool = True,
        use_mbg: bool = True,
        use_3d: bool = True,
        ecfp_radius: int = 2,
        ecfp_bits: int = 1024,
        use_maccs: bool = True,
        conformer_seed: int = 42,
    ) -> None:
        if not (use_2d or use_mbg or use_3d):
            raise ValueError("At least one feature modality (use_2d, use_mbg, use_3d) must be True.")
        self.use_2d = use_2d
        self.use_mbg = use_mbg
        self.use_3d = use_3d

        self.fp_featurizer = (
            FingerprintFeaturizer(radius=ecfp_radius, n_bits=ecfp_bits, use_maccs=use_maccs)
            if use_2d
            else None
        )
        self.mbg_featurizer = MetalChelatorFeaturizer() if use_mbg else None
        self.geom3d_featurizer = Coordination3DFeaturizer(random_seed=conformer_seed) if use_3d else None
        self._spec: FeatureBlockSpec = self._build_spec()

    def _build_spec(self) -> FeatureBlockSpec:
        slices: Dict[str, Tuple[int, int]] = {}
        names: List[str] = []
        cursor = 0
        if self.fp_featurizer is not None:
            n = len(self.fp_featurizer.feature_names)
            slices["2d"] = (cursor, cursor + n)
            names.extend(self.fp_featurizer.feature_names)
            cursor += n
        if self.mbg_featurizer is not None:
            n = len(self.mbg_featurizer.feature_names)
            slices["mbg"] = (cursor, cursor + n)
            names.extend(self.mbg_featurizer.feature_names)
            cursor += n
        if self.geom3d_featurizer is not None:
            n = len(self.geom3d_featurizer.feature_names)
            slices["3d"] = (cursor, cursor + n)
            names.extend(self.geom3d_featurizer.feature_names)
            cursor += n
        return FeatureBlockSpec(block_slices=slices, feature_names=names)

    @property
    def spec(self) -> FeatureBlockSpec:
        return self._spec

    @property
    def n_features(self) -> int:
        return len(self._spec.feature_names)

    def transform(self, smiles_list: Sequence[str]) -> np.ndarray:
        blocks = []
        if self.fp_featurizer is not None:
            blocks.append(self.fp_featurizer.transform(smiles_list))
        if self.mbg_featurizer is not None:
            blocks.append(self.mbg_featurizer.transform(smiles_list))
        if self.geom3d_featurizer is not None:
            blocks.append(self.geom3d_featurizer.transform(smiles_list))
        X = np.hstack(blocks).astype(np.float32)
        return np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
