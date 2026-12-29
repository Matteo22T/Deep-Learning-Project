"""
Rigenera le figure 4-10 del report a partire dai risultati salvati in `results/`.

Non addestra nessun modello: legge solo csv e json. Le figure sono disegnate alla
dimensione con cui compaiono nel PDF, così le scritte restano leggibili.
Formato: JPEG a 300 dpi, testi in inglese.

Uso:
    uv run python scripts/make_report_figures.py --output-dir report/figures
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
AE_NESTED = RESULTS / "kaggle_autoencoder_nested_cv"
AE_FIXED = RESULTS / "autoencoder_fixed_cv" / "from_dm128_rall" / "attention_off"
AE_UNFROZEN = RESULTS / "ablations" / "dm128_unfrozen_lr1e4_off"
MLP_TABLES = (
    RESULTS / "kaggle_mlp_baseline_nested_cv/results/nested_cv_real_only/tables"
)
LOGREG = RESULTS / "logreg_nested_cv"

TARGETS = ("OS_1y", "PFS_1y")
BLUE, ORANGE, GREEN, GRAY, RED = "#2a6f97", "#e07a5f", "#3a8f6b", "#555555", "#c0392b"
TARGET_COLORS = {"OS_1y": BLUE, "PFS_1y": ORANGE}
FULL_WIDTH = 6.8  # larghezza del testo nel report, in pollici

plt.rcParams.update(
    {
        "font.size": 8,
        "axes.titlesize": 8.5,
        "axes.labelsize": 8,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "lines.linewidth": 1.5,
        "lines.markersize": 4,
    }
)


def _save(fig: plt.Figure, out_dir: Path, name: str) -> None:
    fig.savefig(out_dir / name, dpi=300, pil_kwargs={"quality": 95})
    plt.close(fig)
    print(f"Salvata {out_dir / name}")


def _chance_line(ax: plt.Axes) -> None:
    ax.axhline(0.5, color="black", linestyle=":", linewidth=0.9)


def _read_auc(run_dir: Path) -> pd.DataFrame:
    """ROC-AUC OOF con CI bootstrap di un run, una riga per target."""
    df = pd.read_csv(run_dir / "tables" / "summary_metrics.csv")
    return df[df["metric"] == "roc_auc"].set_index("target")


def _read_phase1_mse(run_dir: Path) -> float:
    """MSE di validazione della Fase 1, media sui fold esterni."""
    df = pd.read_csv(run_dir / "tables" / "outer_fold_metrics.csv")
    return df.groupby("outer_fold_idx")["phase1_best_val_mse"].first().mean()


def fig4_ae_planted_signal(out_dir: Path) -> None:
    """Segnale piantato sull'autoencoder: encoder bloccato contro fine-tuning."""
    ae = pd.read_csv(
        RESULTS / "sanity_check_autoencoder" / "planted_signal_results.csv"
    )
    mlp = pd.read_csv(RESULTS / "sanity_check" / "test0_planted_signal.csv")
    fig, axes = plt.subplots(
        1, 4, figsize=(FULL_WIDTH, 2.35), sharey=True, layout="constrained"
    )
    panels = [(attn, t) for attn in (False, True) for t in TARGETS]
    for ax, (attn, target) in zip(axes, panels):
        col = f"{target}_roc_auc"
        for mode, color, marker, label in (
            ("frozen", BLUE, "o", "AE, frozen encoder"),
            ("fine_tuned", ORANGE, "s", "AE, fine-tuned encoder"),
        ):
            sub = ae[(ae["attention_on"] == attn) & (ae["mode"] == mode)]
            sub = sub.sort_values("delta_std")
            ax.plot(sub["delta_std"], sub[col], color=color, marker=marker, label=label)
        ax.plot(
            mlp["delta_std"],
            mlp[col],
            color=GRAY,
            marker="^",
            linestyle="--",
            linewidth=1.1,
            label="MLP baseline",
        )
        _chance_line(ax)
        ax.set_title(f"Attention {'ON' if attn else 'OFF'}, {target}")
        ax.set_xticks([0, 0.25, 0.5, 1.0], ["0", ".25", ".5", "1"])
        ax.set_ylim(0.25, 1.03)
    axes[0].set_ylabel("OOF ROC-AUC")
    fig.supxlabel("Planted signal strength (standard deviations)", fontsize=8)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncols=3)
    _save(fig, out_dir, "fig4_ae_planted_signal.jpg")


def fig5_logreg_seeds_permutations(out_dir: Path) -> None:
    """Logistica: etichette permutate contro etichette vere su 30 divisioni in fold."""
    perm = pd.read_csv(LOGREG / "tables" / "e3_permutation_aucs.csv")
    seeds = pd.read_csv(LOGREG / "tables" / "e2_seeds.csv")
    summary = json.loads((LOGREG / "summary.json").read_text(encoding="utf-8"))
    fig, axes = plt.subplots(
        1, 2, figsize=(FULL_WIDTH, 2.5), sharey=True, layout="constrained"
    )
    bins = np.linspace(0.1, 0.9, 33)
    for ax, target in zip(axes, TARGETS):
        col, res = f"{target}_roc_auc", summary["e3_permutation"][target]
        ax.hist(
            perm[col],
            bins=bins,
            density=True,
            color="#b4bfcc",
            edgecolor="white",
            label=f"Shuffled labels ({len(perm)} permutations)",
        )
        ax.hist(
            seeds[col],
            bins=bins,
            density=True,
            histtype="step",
            linewidth=1.5,
            color=BLUE,
            label=f"True labels ({len(seeds)} fold seeds)",
        )
        ax.axvline(res["observed_auc"], color=RED, label="True labels (seed 42)")
        ax.axvline(0.5, color="black", linestyle=":", linewidth=0.9, label="Chance")
        ax.set_title(
            f"{target}: AUC = {res['observed_auc']:.2f}, p = {res['p_value']:.2f}"
        )
        ax.set_xlabel("OOF ROC-AUC")
    axes[0].set_ylabel("Density")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncols=4)
    _save(fig, out_dir, "fig5_logreg_seeds_permutations.jpg")


def fig6_logreg_controls(out_dir: Path) -> None:
    """Logistica: segnale piantato, singole sequenze MRI e quota di sintetici."""
    tables = LOGREG / "tables"
    planted = pd.read_csv(tables / "e4_planted_signal.csv")
    fig, axes = plt.subplots(
        1, 3, figsize=(FULL_WIDTH, 2.5), sharey=True, layout="constrained"
    )
    for target in TARGETS:
        axes[0].plot(
            planted["delta_std"],
            planted[f"{target}_roc_auc"],
            marker="o",
            color=TARGET_COLORS[target],
            label=target,
        )
    axes[0].set_title("A. Planted signal")
    axes[0].set_xlabel("Signal strength (std)")
    axes[0].set_ylabel("OOF ROC-AUC")
    for ax, name, col, title, xlabel in (
        (axes[1], "e5_per_sequence", "sequences", "B. MRI sequence", "Input sequence"),
        (axes[2], "e6_synthetic_ratio", "ratio", "C. Synthetic data", "Synthetic ratio"),
    ):
        df = pd.read_csv(tables / f"{name}.csv")
        df[col] = df[col].astype(str)
        groups = list(dict.fromkeys(df[col]))
        x = np.arange(len(groups))
        for k, target in enumerate(TARGETS):
            stats = df.groupby(col)[f"{target}_roc_auc"].agg(["mean", "std"]).loc[groups]
            ax.errorbar(
                x + (k - 0.5) * 0.24,
                stats["mean"],
                yerr=stats["std"],
                fmt="o",
                capsize=2.5,
                color=TARGET_COLORS[target],
            )
        ax.set_xticks(x, [g.split(" ")[0] for g in groups])
        ax.set_title(title)
        ax.set_xlabel(xlabel)
    for ax in axes:
        _chance_line(ax)
        ax.set_ylim(0.2, 1.03)
    axes[0].legend(loc="lower right")
    _save(fig, out_dir, "fig6_logreg_controls.jpg")


def fig7_mlp_permutations(out_dir: Path) -> None:
    """MLP: 200 permutazioni delle etichette contro il risultato con etichette vere."""
    folder = RESULTS / "sanity_check"
    perm = pd.read_csv(folder / "test2_permutation_aucs.csv")
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    test2 = _find_test2(summary)
    fig, axes = plt.subplots(
        1, 2, figsize=(FULL_WIDTH, 2.5), sharey=True, layout="constrained"
    )
    bins = np.linspace(0.1, 0.9, 21)
    for ax, target in zip(axes, TARGETS):
        observed, p_value = test2[target]
        ax.hist(
            perm[f"{target}_roc_auc"],
            bins=bins,
            color="#b4bfcc",
            edgecolor="white",
            label=f"Shuffled labels ({len(perm)} permutations)",
        )
        ax.axvline(observed, color=RED, label="True labels")
        ax.axvline(0.5, color="black", linestyle=":", linewidth=0.9, label="Chance")
        ax.set_title(f"{target}: AUC = {observed:.3f}, p = {p_value:.2f}")
        ax.set_xlabel("OOF ROC-AUC")
    axes[0].set_ylabel("Number of permutations")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncols=3)
    _save(fig, out_dir, "fig7_mlp_permutations.jpg")


def _find_test2(summary: dict) -> dict[str, tuple[float, float]]:
    """Estrae (AUC osservata, p-value) del Test 2 per ciascun target."""
    block = next(v for k, v in summary.items() if k.startswith("test2"))
    out = {}
    for target in TARGETS:
        res = block[target]
        key = next(k for k in res if k.startswith(("observed", "true")))
        out[target] = (float(res[key]), float(res["p_value"]))
    return out


def fig8_ae_ratio_sweep(out_dir: Path) -> None:
    """Quota di sintetici: errore di ricostruzione (Fase 1) e ROC-AUC (Fase 2)."""
    ratios = ["0.5", "1.0", "1.5", "2.0", "all"]
    nested = {"0.5": "r50", "1.0": "r100", "1.5": "r150", "all": "rall"}
    fixed = {"0.5": "r050", "1.0": "r100", "1.5": "r150", "2.0": "r200", "all": "rall"}
    series = [
        (
            "Nested CV, attention OFF",
            {r: AE_NESTED / "dm_128" / d / "attention_off" for r, d in nested.items()},
            BLUE,
            "o",
        ),
        (
            "Nested CV, attention ON",
            {r: AE_NESTED / "dm_128" / d / "attention_on" for r, d in nested.items()},
            ORANGE,
            "s",
        ),
        (
            "Fixed config, attention OFF",
            {r: AE_FIXED / d for r, d in fixed.items()},
            GREEN,
            "^",
        ),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(FULL_WIDTH, 2.6), layout="constrained")
    for k, (label, runs, color, marker) in enumerate(series):
        x = np.array([ratios.index(r) for r in runs])
        axes[0].plot(
            x,
            [_read_phase1_mse(d) for d in runs.values()],
            color=color,
            marker=marker,
            label=label,
        )
        for ax, target in zip(axes[1:], TARGETS):
            rows = [_read_auc(d).loc[target] for d in runs.values()]
            auc = np.array([r["oof_point_estimate"] for r in rows])
            low = np.array([r["oof_bootstrap_ci_low"] for r in rows])
            high = np.array([r["oof_bootstrap_ci_high"] for r in rows])
            ax.errorbar(
                x + (k - 1) * 0.2,
                auc,
                yerr=[auc - low, high - auc],
                fmt=marker,
                capsize=2,
                linewidth=1.1,
                color=color,
            )
    axes[0].axhline(1.0, color="black", linestyle=":", linewidth=0.9)
    axes[0].text(4.1, 0.985, "predicting zeros", ha="right", va="top", fontsize=7)
    axes[0].set_ylim(0, 1.08)
    axes[0].set_ylabel("Validation MSE")
    axes[0].set_title("A. Phase 1 reconstruction error")
    for ax, target, letter in zip(axes[1:], TARGETS, "BC"):
        _chance_line(ax)
        ax.set_ylim(0.1, 0.8)
        ax.set_ylabel("OOF ROC-AUC (95% CI)")
        ax.set_title(f"{letter}. Phase 2, {target}")
    for ax in axes:
        ax.set_xticks(range(len(ratios)), ratios)
        ax.set_xlabel("Synthetic / real patients")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncols=3)
    _save(fig, out_dir, "fig8_ae_phase1_phase2_sweep.jpg")


def fig9_fold_variance_and_consistency(out_dir: Path) -> None:
    """Variabilità tra fold esterni e predizioni clinicamente incoerenti."""
    fold_runs = [
        ("MLP", MLP_TABLES, GRAY, "^"),
        ("AE, OFF", AE_NESTED / "dm_128/rall/attention_off/tables", BLUE, "o"),
        ("AE, ON", AE_NESTED / "dm_128/rall/attention_on/tables", ORANGE, "s"),
    ]
    all_runs = [("MLP", MLP_TABLES)]
    for dim, folder, ratio in (
        (64, "r100", "1.0"),
        (128, "r50", "0.5"),
        (128, "r100", "1.0"),
        (128, "r150", "1.5"),
        (128, "rall", "all"),
    ):
        for attn in ("off", "on"):
            path = AE_NESTED / f"dm_{dim}" / folder / f"attention_{attn}" / "tables"
            all_runs.append((f"AE d{dim}, {ratio}, {attn.upper()}", path))
    for folder, ratio in (("r200", "2.0"), ("rall", "all")):
        all_runs.append(
            (f"AE d128, {ratio}, OFF, fine-tuned", AE_UNFROZEN / folder / "tables")
        )

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(FULL_WIDTH, 3.0),
        width_ratios=[1, 1, 1.25],
        layout="constrained",
    )
    for ax, target, letter in zip(axes[:2], TARGETS, "AB"):
        for label, tables, color, marker in fold_runs:
            df = pd.read_csv(tables / "outer_fold_metrics.csv")
            df = df[df["target"] == target].sort_values("outer_fold_idx")
            ax.plot(
                df["outer_fold_idx"] + 1,
                df["roc_auc"],
                color=color,
                marker=marker,
                label=label,
            )
        _chance_line(ax)
        ax.set_ylim(0, 1)
        ax.set_xticks(range(1, 6))
        ax.set_xlabel("Outer fold")
        ax.set_title(f"{letter}. Per-fold AUC, {target}")
    axes[0].set_ylabel("ROC-AUC")
    axes[1].legend(loc="upper right")

    prob, binary = [], []
    for _, tables in all_runs:
        df = pd.read_csv(tables / "oof_predictions.csv")
        os_prob, pfs_prob = df["y_prob_OS_1y"], df["y_prob_PFS_1y"]
        prob.append(int((pfs_prob > os_prob).sum()))
        binary.append(int(((pfs_prob >= 0.5) & (os_prob < 0.5)).sum()))
    ax, y = axes[2], np.arange(len(all_runs))
    ax.barh(y - 0.2, prob, height=0.4, color="#8fb3c7", label="P(PFS) > P(OS)")
    ax.barh(y + 0.2, binary, height=0.4, color=RED, label="Predicted PFS=1, OS=0")
    ax.set_yticks(y, [label for label, _ in all_runs], fontsize=6.5)
    ax.invert_yaxis()
    ax.set_xlim(0, 50)
    ax.set_xlabel("Patients (out of 50)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.2, 1.0), ncols=2, fontsize=6.5)
    ax.set_title("C. Inconsistent predictions", pad=20)
    _save(fig, out_dir, "fig9_fold_variance_and_consistency.jpg")


def fig10_mlp_oof_roc(out_dir: Path) -> None:
    """MLP: curve ROC OOF e metriche con CI bootstrap al 95%."""
    oof = pd.read_csv(MLP_TABLES / "oof_predictions.csv")
    summary = pd.read_csv(MLP_TABLES / "summary_metrics.csv")
    metrics = {"roc_auc": "ROC-AUC", "f1": "F1", "accuracy": "Accuracy"}
    fig, axes = plt.subplots(1, 2, figsize=(FULL_WIDTH, 2.7), layout="constrained")
    for k, target in enumerate(TARGETS):
        y_true, y_prob = oof[f"y_true_{target}"], oof[f"y_prob_{target}"]
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        color = TARGET_COLORS[target]
        axes[0].plot(
            fpr,
            tpr,
            color=color,
            label=f"{target}: AUC = {roc_auc_score(y_true, y_prob):.2f}",
        )
        rows = summary[summary["target"] == target].set_index("metric").loc[list(metrics)]
        value = rows["oof_point_estimate"].to_numpy()
        x = np.arange(len(metrics)) + (k - 0.5) * 0.36
        axes[1].bar(
            x,
            value,
            width=0.34,
            color=color,
            label=target,
            yerr=[
                value - rows["oof_bootstrap_ci_low"].to_numpy(),
                rows["oof_bootstrap_ci_high"].to_numpy() - value,
            ],
            capsize=3,
            error_kw={"linewidth": 1},
        )
        for xi, v in zip(x, value):
            axes[1].text(xi, 0.03, f"{v:.2f}", ha="center", color="white", fontsize=7.5)
    axes[0].plot([0, 1], [0, 1], color="black", linestyle=":", linewidth=0.9)
    axes[0].set_aspect("equal")
    axes[0].set_xlabel("False positive rate")
    axes[0].set_ylabel("True positive rate")
    axes[0].set_title("A. OOF ROC curves")
    axes[0].legend(loc="lower right")
    _chance_line(axes[1])
    axes[1].set_ylim(0, 1)
    axes[1].set_xticks(range(len(metrics)), list(metrics.values()))
    axes[1].set_ylabel("Score (95% CI)")
    axes[1].set_title("B. OOF metrics")
    axes[1].legend(loc="upper right")
    _save(fig, out_dir, "fig10_mlp_oof_roc.jpg")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "report" / "figures")
    out_dir = parser.parse_args().output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    fig4_ae_planted_signal(out_dir)
    fig5_logreg_seeds_permutations(out_dir)
    fig6_logreg_controls(out_dir)
    fig7_mlp_permutations(out_dir)
    fig8_ae_ratio_sweep(out_dir)
    fig9_fold_variance_and_consistency(out_dir)
    fig10_mlp_oof_roc(out_dir)


if __name__ == "__main__":
    main()
