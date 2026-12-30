"""Academic White-Red (#FFFFFF / #C8102E) visualization utilities for MetaCliff-AI4S."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ACADEMIC_BG = "#FFFFFF"
ACADEMIC_RED = "#C8102E"
ACADEMIC_RED_LIGHT = "#FCE7EA"
ACADEMIC_SLATE = "#1F2937"
ACADEMIC_GRAY = "#6B7280"
ACADEMIC_GRID = "#E5E7EB"


def _apply_academic_style(ax: plt.Axes) -> None:
    ax.set_facecolor(ACADEMIC_BG)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(ACADEMIC_SLATE)
    ax.spines["bottom"].set_color(ACADEMIC_SLATE)
    ax.tick_params(colors=ACADEMIC_SLATE, labelsize=9)
    ax.grid(True, linestyle="--", linewidth=0.6, color=ACADEMIC_GRID, alpha=0.9)


def plot_conformal_intervals(
    y_true: Sequence[float],
    y_pred: Sequence[float],
    lower: Sequence[float],
    upper: Sequence[float],
    cliff_mask: Optional[Sequence[bool]] = None,
    title: str = "Split Conformal 90% Prediction Intervals",
    save_path: Optional[str | Path] = None,
) -> Path:
    """Plot observed vs predicted pActivity with 90% conformal bands in academic white-red style."""
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_pred, dtype=float)
    lo = np.asarray(lower, dtype=float)
    hi = np.asarray(upper, dtype=float)
    order = np.argsort(y_t)

    fig, ax = plt.subplots(figsize=(7.5, 4.6), dpi=180, facecolor=ACADEMIC_BG)
    _apply_academic_style(ax)

    x_idx = np.arange(len(y_t))
    ax.fill_between(
        x_idx,
        lo[order],
        hi[order],
        color=ACADEMIC_RED_LIGHT,
        edgecolor="none",
        alpha=0.85,
        label="90% Conformal Interval",
    )
    ax.plot(x_idx, y_p[order], color=ACADEMIC_RED, linewidth=1.6, label="Hybrid Ensemble Pred")

    if cliff_mask is not None:
        cm = np.asarray(cliff_mask, dtype=bool)[order]
        ax.scatter(
            x_idx[~cm],
            y_t[order][~cm],
            color=ACADEMIC_SLATE,
            s=22,
            zorder=4,
            label="Observed (Smooth SAR)",
        )
        if np.any(cm):
            ax.scatter(
                x_idx[cm],
                y_t[order][cm],
                color=ACADEMIC_RED,
                marker="D",
                s=34,
                edgecolor=ACADEMIC_BG,
                linewidth=0.6,
                zorder=5,
                label="Observed (Activity Cliff)",
            )
    else:
        ax.scatter(x_idx, y_t[order], color=ACADEMIC_SLATE, s=22, zorder=4, label="Observed pChEMBL")

    picp = float(np.mean((y_t >= lo) & (y_t <= hi)))
    mpiw = float(np.mean(hi - lo))
    ax.set_title(f"{title}\nPICP = {picp:.3f} (Nominal 0.90) | MPIW = {mpiw:.3f}", color=ACADEMIC_SLATE, fontsize=11, fontweight="bold")
    ax.set_xlabel("Test Molecules (Sorted by Observed pChEMBL)", color=ACADEMIC_SLATE, fontsize=10)
    ax.set_ylabel("pChEMBL Activity", color=ACADEMIC_SLATE, fontsize=10)
    ax.legend(frameon=True, facecolor=ACADEMIC_BG, edgecolor=ACADEMIC_GRID, fontsize=8.5, loc="upper left")

    out = Path(save_path or "conformal_intervals.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, facecolor=ACADEMIC_BG)
    plt.close(fig)
    return out


def plot_ablation_comparison(
    ablation_results: List[Dict[str, float | str]],
    metric_key: str = "rmse",
    title: str = "Feature Modality Ablation (Scaffold Split)",
    save_path: Optional[str | Path] = None,
) -> Path:
    """Bar chart comparing ablation modes in academic white-red (#FFFFFF / #C8102E) palette."""
    labels = [str(r["mode"]) for r in ablation_results]
    values = [float(r[metric_key]) for r in ablation_results]

    fig, ax = plt.subplots(figsize=(6.8, 4.2), dpi=180, facecolor=ACADEMIC_BG)
    _apply_academic_style(ax)

    colors = [ACADEMIC_RED if i == len(labels) - 1 else "#9CA3AF" for i in range(len(labels))]
    bars = ax.bar(labels, values, color=colors, width=0.55, edgecolor=ACADEMIC_SLATE, linewidth=0.7)
    for bar, val in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 0.015 * max(values),
            f"{val:.3f}",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
            color=ACADEMIC_SLATE,
        )

    ax.set_title(title, color=ACADEMIC_SLATE, fontsize=11, fontweight="bold")
    ax.set_ylabel(metric_key.upper(), color=ACADEMIC_SLATE, fontsize=10)
    ax.tick_params(axis="x", rotation=15)

    out = Path(save_path or "ablation_comparison.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, facecolor=ACADEMIC_BG)
    plt.close(fig)
    return out
