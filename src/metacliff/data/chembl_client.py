"""Lightweight ChEMBL REST API client and molecular standardization utilities."""

from __future__ import annotations

from typing import Any, Dict, List, Optional
import time
import requests
import pandas as pd
from rdkit import Chem
from rdkit.Chem.MolStandardize import rdMolStandardize

CHEMBL_BASE_URL = "https://www.ebi.ac.uk/chembl/api/data"


def standardize_smiles(smiles: str, keep_largest_fragment: bool = True) -> Optional[str]:
    """Strip salts, canonicalize, and validate a SMILES string via RDKit.

    Returns None if the SMILES cannot be parsed or yields an empty molecule.
    """
    if not isinstance(smiles, str) or not smiles.strip():
        return None
    mol = Chem.MolFromSmiles(smiles.strip())
    if mol is None:
        return None
    if keep_largest_fragment:
        lfc = rdMolStandardize.LargestFragmentChooser()
        mol = lfc.choose(mol)
        if mol is None:
            return None
    if mol.GetNumHeavyAtoms() < 3:
        return None
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)


def fetch_target_summary(target_chembl_id: str, timeout: int = 20) -> Dict[str, Any]:
    """Fetch lightweight target metadata and exact pChEMBL record counts (IC50 & Ki)."""
    t_resp = requests.get(f"{CHEMBL_BASE_URL}/target/{target_chembl_id}.json", timeout=timeout)
    t_resp.raise_for_status()
    t_json = t_resp.json()

    counts: Dict[str, int] = {}
    for stype in ("IC50", "Ki"):
        a_resp = requests.get(
            f"{CHEMBL_BASE_URL}/activity.json",
            params={
                "target_chembl_id": target_chembl_id,
                "standard_type": stype,
                "standard_relation": "=",
                "pchembl_value__isnull": "false",
                "limit": 1,
            },
            timeout=timeout,
        )
        a_resp.raise_for_status()
        counts[stype] = int(a_resp.json()["page_meta"]["total_count"])

    return {
        "target_chembl_id": target_chembl_id,
        "pref_name": t_json.get("pref_name"),
        "organism": t_json.get("organism"),
        "target_type": t_json.get("target_type"),
        "exact_pchembl_counts": counts,
    }


def fetch_chembl_activities(
    target_chembl_id: str,
    standard_type: str = "IC50",
    max_records: int = 200,
    page_size: int = 100,
    timeout: int = 25,
    sleep_sec: float = 0.15,
) -> pd.DataFrame:
    """Fetch exact-relation pChEMBL activity records from ChEMBL API (bounded)."""
    records: List[Dict[str, Any]] = []
    offset = 0
    page_size = min(page_size, max_records, 1000)

    while len(records) < max_records:
        resp = requests.get(
            f"{CHEMBL_BASE_URL}/activity.json",
            params={
                "target_chembl_id": target_chembl_id,
                "standard_type": standard_type,
                "standard_relation": "=",
                "pchembl_value__isnull": "false",
                "limit": min(page_size, max_records - len(records)),
                "offset": offset,
            },
            timeout=timeout,
        )
        resp.raise_for_status()
        payload = resp.json()
        batch = payload.get("activities", [])
        if not batch:
            break
        for row in batch:
            smi = row.get("canonical_smiles")
            pval = row.get("pchembl_value")
            if smi and pval is not None:
                records.append(
                    {
                        "molecule_chembl_id": row.get("molecule_chembl_id"),
                        "raw_smiles": smi,
                        "standard_type": row.get("standard_type"),
                        "pchembl_value": float(pval),
                        "assay_chembl_id": row.get("assay_chembl_id"),
                    }
                )
        if not payload.get("page_meta", {}).get("next"):
            break
        offset += len(batch)
        if sleep_sec > 0:
            time.sleep(sleep_sec)

    return pd.DataFrame(records)


def curate_activity_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Standardize SMILES, deduplicate by canonical structure, and aggregate median pChEMBL."""
    if df.empty:
        return pd.DataFrame(
            columns=["smiles", "pchembl_value", "pchembl_std", "n_measurements", "molecule_chembl_id"]
        )

    work = df.copy()
    smiles_col = "raw_smiles" if "raw_smiles" in work.columns else "smiles"
    work["smiles"] = work[smiles_col].map(standardize_smiles)
    work = work.dropna(subset=["smiles", "pchembl_value"])

    grouped = (
        work.groupby("smiles", as_index=False)
        .agg(
            pchembl_value=("pchembl_value", "median"),
            pchembl_std=("pchembl_value", "std"),
            n_measurements=("pchembl_value", "count"),
            molecule_chembl_id=("molecule_chembl_id", "first")
            if "molecule_chembl_id" in work.columns
            else ("smiles", "first"),
        )
        .reset_index(drop=True)
    )
    grouped["pchembl_std"] = grouped["pchembl_std"].fillna(0.0)
    return grouped
