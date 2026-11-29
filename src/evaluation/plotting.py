from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

from src.evaluation.metrics import SCALAR_METRIC_NAMES
from src.training.nested_cv import NestedCVResult


def generate_nested_cv_figures(
    result: NestedCVResult, output_dir: str | Path
) -> dict[str, Path]:
    """Genera i grafici PNG (in modalità headless) per selezione inner-CV e risultati OOF."""
    fig_dir = Path(output_dir) / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    saved: dict[str, Path] = {}

    # 1. Confronto tra i candidati in CV interna (mean vs concat / griglia iperparametri)
    rows = result.canonical_m6_selection_table
    if rows:
        labels = [r["candidate_id"] for r in rows]
        x = np.arange(len(labels))
        width = 0.25

        fig, ax = plt.subplots(figsize=(max(6, len(labels) * 1.6), 4.5))
        offsets = np.linspace(-width, width, num=len(result.targets) + 1)

        for idx, target in enumerate(result.targets):
            vals = [float(r[f"{target}_roc_auc"]) for r in rows]
            ax.bar(x + offsets[idx], vals, width=width, label=f"{target} inner ROC-AUC")

        macro_vals = [float(r["macro_roc_auc"]) for r in rows]
        ax.bar(
            x + offsets[-1],
            macro_vals,
            width=width,
            label="Macro inner ROC-AUC",
            hatch="//",
            alpha=0.85,
        )
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=20, ha="right")
        ax.set_ylim(0.0, 1.05)
        ax.set_ylabel("Mean Inner-CV ROC-AUC (20 folds)")
        ax.set_title("Inner-CV Candidate Comparison (Real-Only Nested CV)")
        ax.axhline(0.5, linestyle="--", linewidth=1.0, color="gray", alpha=0.7)
        ax.legend(loc="lower right")
        fig.tight_layout()

        cand_path = fig_dir / "inner_cv_candidates.png"
        fig.savefig(cand_path, dpi=150)
        plt.close(fig)
        saved["inner_cv_candidates"] = cand_path

    # 2. Curve ROC OOF aggregate e riepilogo a barre delle 3 metriche (AUC, F1, Accuracy)
    n_targets = len(result.targets)
    fig, axes = plt.subplots(
        n_targets, 2, figsize=(10.5, 4.2 * n_targets), squeeze=False
    )
    metric_labels = {"roc_auc": "ROC-AUC", "f1": "F1 Score", "accuracy": "Accuracy"}

    for row_idx, target in enumerate(result.targets):
        oof = result.oof_predictions[target]
        yt, yp = oof.y_true, oof.y_prob

        # Pannello sinistro: curva ROC OOF
        ax_roc = axes[row_idx, 0]
        if len(np.unique(yt)) == 2:
            fpr, tpr, _ = roc_curve(yt, yp)
            auc_val = roc_auc_score(yt, yp)
            ci = result.oof_bootstrap_cis[target]["roc_auc"]
            ax_roc.plot(
                fpr,
                tpr,
                linewidth=2.0,
                label=f"OOF ROC-AUC = {auc_val:.3f} (95% CI: {ci.ci_low:.3f}–{ci.ci_high:.3f})",
            )
        ax_roc.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1.0)
        ax_roc.set_xlabel("False Positive Rate")
        ax_roc.set_ylabel("True Positive Rate")
        ax_roc.set_title(f"{target} — Pooled OOF ROC (N={len(yt)} unique patients)")
        ax_roc.legend(loc="lower right", fontsize=8)

        # Pannello destro: grafico a barre delle 3 metriche con barre di errore bootstrap al 95%
        ax_bar = axes[row_idx, 1]
        x_m = np.arange(len(SCALAR_METRIC_NAMES))
        points: list[float] = []
        err_low: list[float] = []
        err_high: list[float] = []

        for m_name in SCALAR_METRIC_NAMES:
            ci_m = result.oof_bootstrap_cis[target][m_name]
            pt = float(ci_m.point_estimate) if np.isfinite(ci_m.point_estimate) else 0.0
            # Limita gli errori a >= 0 nel caso il bootstrap sui percentili sia leggermente spostato
            lo = (
                max(0.0, pt - float(ci_m.ci_low))
                if np.isfinite(ci_m.ci_low) and np.isfinite(ci_m.point_estimate)
                else 0.0
            )
            hi = (
                max(0.0, float(ci_m.ci_high) - pt)
                if np.isfinite(ci_m.ci_high) and np.isfinite(ci_m.point_estimate)
                else 0.0
            )
            points.append(pt)
            err_low.append(lo)
            err_high.append(hi)

        bars = ax_bar.bar(
            x_m,
            points,
            yerr=[err_low, err_high],
            capsize=5,
            width=0.5,
            alpha=0.85,
        )
        for bar, pt in zip(bars, points):
            ax_bar.text(
                bar.get_x() + bar.get_width() / 2.0,
                min(1.02, pt + 0.03),
                f"{pt:.3f}",
                ha="center",
                va="bottom",
                fontsize=9,
            )

        ax_bar.axhline(0.5, linestyle="--", color="gray", linewidth=1.0, alpha=0.7)
        ax_bar.set_xticks(x_m)
        ax_bar.set_xticklabels([metric_labels[m] for m in SCALAR_METRIC_NAMES])
        ax_bar.set_ylim(0.0, 1.12)
        ax_bar.set_ylabel("Score (95% Bootstrap CI)")
        ax_bar.set_title(f"{target} — OOF Metrics Summary (N={len(yt)})")

    fig.tight_layout()
    curves_path = fig_dir / "oof_roc_metrics.png"
    fig.savefig(curves_path, dpi=150)
    plt.close(fig)
    saved["oof_roc_metrics"] = curves_path

    # 3. Curve della loss di training durante il refit sui fold esterni
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for outer_res in result.outer_fold_results:
        losses = outer_res.refit_history.get("loss", [])
        if losses:
            epochs = np.arange(1, len(losses) + 1)
            ax.plot(
                epochs,
                losses,
                label=(
                    f"Fold {outer_res.outer_fold_idx} "
                    f"({outer_res.selected_candidate.aggregation_strategy}, "
                    f"E={outer_res.selected_median_epoch})"
                ),
            )
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Total Training Loss")
    ax.set_title("Outer-Fold Refit Training Loss Curves")
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    hist_path = fig_dir / "outer_refit_histories.png"
    fig.savefig(hist_path, dpi=150)
    plt.close(fig)
    saved["outer_refit_histories"] = hist_path

    return saved
