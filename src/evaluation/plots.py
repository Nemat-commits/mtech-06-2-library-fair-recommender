"""Publication-clean Matplotlib plots for F4 trade-off analysis and subject skew."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def render_tradeoff_curve(
    points: list[dict[str, Any]],
    popularity_baseline: dict[str, float],
    output_path: Path,
) -> Path:
    """Render side-by-side accuracy vs. Gini/coverage trade-off curve to PNG."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    feasible = [p for p in points if p["feasible"]]
    infeasible = [p for p in points if not p["feasible"]]

    shares = [p["min_subject_share"] * 100.0 for p in feasible]
    recall = [p["recall_at_10"] for p in feasible]
    ndcg = [p["ndcg_at_10"] for p in feasible]
    gini = [p["gini_exposure"] for p in feasible]
    min_obs = [p["min_observed_share"] * 100.0 for p in feasible]
    subj_cov = [p["subject_coverage"] * 100.0 for p in feasible]

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=160)
    fig.patch.set_facecolor("#FAF9F6")

    # Panel A: Ranking accuracy & Gini inequality vs. min subject exposure floor
    ax1 = axes[0]
    ax1.set_facecolor("#FFFFFF")
    l1 = ax1.plot(shares, recall, marker="o", color="#1D5C4B", linewidth=2.2, label="wALS + MILP Recall@10")
    l2 = ax1.plot(shares, ndcg, marker="s", color="#2F6690", linewidth=1.8, linestyle="-.", label="wALS + MILP NDCG@10")
    l3 = ax1.axhline(
        popularity_baseline["recall_at_10"],
        color="#B0413E",
        linestyle="--",
        linewidth=1.5,
        label=f"Popularity Recall@10 ({popularity_baseline['recall_at_10']:.4f})",
    )
    ax1.set_xlabel("Requested Min Subject Share (%)", fontsize=10, color="#1F2933")
    ax1.set_ylabel("Ranking Accuracy (Recall@10 / NDCG@10)", fontsize=10, color="#1F2933")
    ax1.set_title("Accuracy vs. Fairness Floor", fontsize=11.5, fontweight="bold", color="#102A43", pad=10)
    ax1.grid(True, linestyle=":", color="#CBD2D9", alpha=0.8)

    ax1_r = ax1.twinx()
    l4 = ax1_r.plot(shares, gini, marker="^", color="#C47D18", linewidth=2.0, label="Exposure Gini (lower = fairer)")
    ax1_r.set_ylabel("Gini Exposure Inequality", fontsize=10, color="#8D580C")
    ax1_r.set_ylim(0.0, max(0.75, max(gini, default=0.5) * 1.15))

    if infeasible:
        inf_x = min(p["min_subject_share"] * 100.0 for p in infeasible)
        ax1.set_xlim(min(shares) - 0.35, inf_x + 1.1)
        ax1.axvspan(inf_x - 0.15, inf_x + 0.95, color="#FDECEC", alpha=0.85, label="Infeasible region (sum > 100%)")
        ax1.text(inf_x + 0.4, ax1.get_ylim()[1] * 0.86, "Infeasible\n(>100%)", fontsize=7.4, color="#912523", ha="center")

    lines = l1 + l2 + [l3] + l4
    labels = [ln.get_label() for ln in lines]
    ax1.legend(lines, labels, fontsize=7.6, loc="lower left", frameon=True, facecolor="#FFFFFF", edgecolor="#D9E2EC")

    # Panel B: Min observed share guarantee + subject coverage
    ax2 = axes[1]
    ax2.set_facecolor("#FFFFFF")
    ax2.plot(shares, min_obs, marker="o", color="#1D5C4B", linewidth=2.2, label="Observed Min Subject Share (%)")
    ax2.plot(shares, shares, color="#52606D", linestyle="--", linewidth=1.3, label="Constraint Floor (y = x)")
    ax2.set_xlabel("Requested Min Subject Share (%)", fontsize=10, color="#1F2933")
    ax2.set_ylabel("Observed Min Subject Share (%)", fontsize=10, color="#1D5C4B")
    ax2.set_title("Exposure Floor Guarantee & Coverage", fontsize=11.5, fontweight="bold", color="#102A43", pad=10)
    ax2.grid(True, linestyle=":", color="#CBD2D9", alpha=0.8)

    ax2_r = ax2.twinx()
    ax2_r.plot(shares, subj_cov, marker="d", color="#6B4C9A", linewidth=1.7, linestyle=":", label="Subject Coverage (%)")
    ax2_r.set_ylabel("Subject Coverage (%)", fontsize=10, color="#51367A")
    ax2_r.set_ylim(0, 108)

    lines2, labels2 = ax2.get_legend_handles_labels()
    lines2r, labels2r = ax2_r.get_legend_handles_labels()
    ax2.legend(lines2 + lines2r, labels2 + labels2r, fontsize=7.8, loc="lower right", frameon=True, facecolor="#FFFFFF", edgecolor="#D9E2EC")

    fig.suptitle("Project 06.2 — Accuracy vs. Exposure Fairness Trade-Off Curve", fontsize=12.5, fontweight="bold", color="#102A43", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def render_subject_skew_comparison(
    subject_codes: list[str],
    loan_shares: list[float],
    unconstrained_shares: list[float],
    fair_shares: list[float],
    target_floor: float,
    output_path: Path,
) -> Path:
    """Compare raw loan share vs. unconstrained ALS vs. constrained MILP exposure per subject."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    x = np.arange(len(subject_codes))
    width = 0.27

    fig, ax = plt.subplots(figsize=(11.2, 4.4), dpi=160)
    fig.patch.set_facecolor("#FAF9F6")
    ax.set_facecolor("#FFFFFF")

    ax.bar(x - width, [s * 100 for s in loan_shares], width=width, color="#829AB1", label="Historical Loan Share (%)")
    ax.bar(x, [s * 100 for s in unconstrained_shares], width=width, color="#C47D18", label="Unconstrained wALS Exposure (%)")
    ax.bar(x + width, [s * 100 for s in fair_shares], width=width, color="#1D5C4B", label=f"MILP Fair Exposure (floor {target_floor*100:.1f}%)")
    ax.axhline(target_floor * 100, color="#B0413E", linestyle="--", linewidth=1.4, label=f"Min Floor ({target_floor*100:.1f}%)")

    ax.set_xticks(x)
    ax.set_xticklabels(subject_codes, fontsize=9, fontweight="bold", color="#102A43")
    ax.set_ylabel("Share (%)", fontsize=10, color="#1F2933")
    ax.set_title("Subject Exposure Share: Historical Skew vs. Unconstrained ALS vs. Fair MILP", fontsize=11.5, fontweight="bold", color="#102A43")
    ax.grid(axis="y", linestyle=":", color="#CBD2D9", alpha=0.8)
    ax.legend(fontsize=8.4, loc="upper right", frameon=True, facecolor="#FFFFFF", edgecolor="#D9E2EC")

    plt.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path
