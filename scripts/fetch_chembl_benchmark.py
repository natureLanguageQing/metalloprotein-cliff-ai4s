#!/usr/bin/env python3
"""Fetch lightweight ChEMBL benchmark statistics or bounded activity datasets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from metacliff.data.chembl_client import (
    fetch_target_summary,
    fetch_chembl_activities,
    curate_activity_dataframe,
)
from metacliff.data.activity_cliff import annotate_activity_cliffs
from metacliff.data.scaffold_split import compute_murcko_scaffold


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch lightweight ChEMBL metalloprotein benchmark data.")
    parser.add_argument("--probe", action="store_true", help="Run lightweight API probe for CHEMBL205 & CHEMBL1865.")
    parser.add_argument("--target", type=str, default="CHEMBL205", help="Target ChEMBL ID.")
    parser.add_argument("--standard-type", type=str, default="Ki", choices=["Ki", "IC50"])
    parser.add_argument("--max-records", type=int, default=60, help="Bounded record limit.")
    parser.add_argument("--out", type=str, default="data/sample_chembl_probe.json", help="Output path (.json or .csv).")
    args = parser.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if args.probe:
        probe_report = {}
        for tid, stype in [("CHEMBL205", "Ki"), ("CHEMBL1865", "IC50")]:
            meta = fetch_target_summary(tid)
            raw_df = fetch_chembl_activities(tid, standard_type=stype, max_records=args.max_records, page_size=min(60, args.max_records))
            curated = curate_activity_dataframe(raw_df)
            scaffolds = {compute_murcko_scaffold(s) for s in curated["smiles"]}
            cliffs = annotate_activity_cliffs(
                curated["smiles"].tolist(),
                curated["pchembl_value"].tolist(),
                tanimoto_threshold=0.75,
                delta_activity_threshold=1.0,
            )
            probe_report[tid] = {
                "metadata": meta,
                "probe_standard_type": stype,
                "raw_fetched": int(len(raw_df)),
                "curated_unique_molecules": int(len(curated)),
                "unique_murcko_scaffolds": int(len(scaffolds)),
                "pchembl_min": float(curated["pchembl_value"].min()) if len(curated) else None,
                "pchembl_max": float(curated["pchembl_value"].max()) if len(curated) else None,
                "pchembl_median": float(curated["pchembl_value"].median()) if len(curated) else None,
                "probe_cliff_pairs_sim075": int(len(cliffs.pairs)),
                "probe_cliff_fraction_sim075": round(float(cliffs.cliff_fraction), 4),
                "sample_records": curated.head(5).to_dict(orient="records"),
            }
        out_path.write_text(json.dumps(probe_report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Saved lightweight ChEMBL probe report to {out_path}")
        print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "sample_records"} for k, v in probe_report.items()}, indent=2, ensure_ascii=False))
    else:
        raw_df = fetch_chembl_activities(args.target, standard_type=args.standard_type, max_records=args.max_records)
        curated = curate_activity_dataframe(raw_df)
        if out_path.suffix.lower() == ".csv":
            curated.to_csv(out_path, index=False)
        else:
            curated.to_json(out_path, orient="records", indent=2)
        print(f"Saved {len(curated)} curated molecules for {args.target} ({args.standard_type}) -> {out_path}")


if __name__ == "__main__":
    main()
