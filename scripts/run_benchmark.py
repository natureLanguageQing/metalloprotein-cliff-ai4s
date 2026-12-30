#!/usr/bin/env python3
"""Run cloud/local few-shot metalloprotein activity cliff benchmark & ablation suite."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from metacliff.data.chembl_client import fetch_chembl_activities, curate_activity_dataframe
from metacliff.pipeline import run_single_experiment
from metacliff.evaluation.plotting import plot_conformal_intervals, plot_ablation_comparison


ABLATION_MODES = [
    ("2D_only", True, False, False),
    ("2D_plus_MBG", True, True, False),
    ("2D_plus_3D", True, False, True),
    ("Full_Hybrid_2D_MBG_3D", True, True, True),
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run MetaCliff-AI4S benchmark & ablation suite.")
    parser.add_argument("--target", type=str, default="CHEMBL205", help="Target ChEMBL ID.")
    parser.add_argument("--standard-type", type=str, default="Ki", choices=["Ki", "IC50"])
    parser.add_argument("--max-records", type=int, default=600, help="ChEMBL fetch limit.")
    parser.add_argument("--few-shot-sizes", type=int, nargs="+", default=[50, 100, 200], help="Few-shot train budgets.")
    parser.add_argument("--alpha", type=float, default=0.10, help="Conformal miscoverage rate (0.10 -> 90% coverage).")
    parser.add_argument("--conformal-mode", type=str, default="normalized", choices=["standard", "normalized", "mondrian_cliff"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=str, default="results")
    args = parser.parse_args()

    out_dir = Path(args.out_dir) / f"{args.target}_{args.standard_type}"
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_df = fetch_chembl_activities(args.target, standard_type=args.standard_type, max_records=args.max_records)
    curated = curate_activity_dataframe(raw_df)
    curated.to_csv(out_dir / "curated_dataset.csv", index=False)

    smiles_list = curated["smiles"].tolist()
    y = curated["pchembl_value"].to_numpy()

    all_rows = []
    ablation_summary = []

    for mode_name, u2d, umbg, u3d in ABLATION_MODES:
        exp = run_single_experiment(
            smiles_list=smiles_list,
            y=y,
            mode_name=mode_name,
            use_2d=u2d,
            use_mbg=umbg,
            use_3d=u3d,
            alpha=args.alpha,
            conformal_mode=args.conformal_mode,
            few_shot_train_limit=None,
            seed=args.seed,
        )
        row = {"target": args.target, "few_shot_limit": "full", "mode": mode_name, **exp.metrics}
        all_rows.append(row)
        ablation_summary.append({"mode": mode_name, "rmse": exp.metrics["rmse"], "picp": exp.metrics["picp"]})

        if mode_name == "Full_Hybrid_2D_MBG_3D":
            plot_conformal_intervals(
                y_true=exp.y_test,
                y_pred=exp.conformal_result.y_pred,
                lower=exp.conformal_result.lower,
                upper=exp.conformal_result.upper,
                cliff_mask=exp.test_cliff_mask,
                title=f"{args.target} ({args.standard_type}) — Full Hybrid + 90% Conformal",
                save_path=out_dir / "conformal_intervals_full.png",
            )

    # Few-shot learning curve on Full Hybrid
    for n_shot in args.few_shot_sizes:
        exp_fs = run_single_experiment(
            smiles_list=smiles_list,
            y=y,
            mode_name=f"Full_Hybrid_N{n_shot}",
            use_2d=True,
            use_mbg=True,
            use_3d=True,
            alpha=args.alpha,
            conformal_mode=args.conformal_mode,
            few_shot_train_limit=n_shot,
            seed=args.seed,
        )
        all_rows.append({"target": args.target, "few_shot_limit": n_shot, "mode": "Full_Hybrid_2D_MBG_3D", **exp_fs.metrics})

    plot_ablation_comparison(
        ablation_summary,
        metric_key="rmse",
        title=f"{args.target} ({args.standard_type}) — Modality Ablation (Scaffold Split)",
        save_path=out_dir / "ablation_rmse.png",
    )

    pd.DataFrame(all_rows).to_csv(out_dir / "benchmark_metrics.csv", index=False)
    (out_dir / "benchmark_metrics.json").write_text(json.dumps(all_rows, indent=2), encoding="utf-8")
    print(f"Completed benchmark for {args.target}. Results saved to {out_dir}")


if __name__ == "__main__":
    main()
