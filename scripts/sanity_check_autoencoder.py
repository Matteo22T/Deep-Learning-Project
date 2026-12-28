"""
Sanity check con segnale artificiale (planted signal) per l'Autoencoder a due fasi.

Confronta `encoder frozen` (`freeze_encoder=True`, lr=1e-3) vs `encoder fine-tuned`
(`freeze_encoder=False`, lr=1e-4) sugli stessi 5 fold esterni a livello paziente,
usando gli stessi moduli anti-leakage della pipeline principale (`PerSequenceStandardScaler`,
`aggregate_sequences`, `build_autoencoder_phase1`, `build_classifier_phase2`,
`train_phase1_with_early_stopping`, `train_fixed_epochs`).

Protocollo:
- Ai campioni con etichetta 1 si aggiunge uno spostamento di `delta` deviazioni standard
  (calcolate sui reali) su 20 feature casuali distinte per `OS_1y` e `PFS_1y`, su tutte le
  sequenze e tutti i timepoint (stesso schema del Test 0 dell'MLP in `scripts/sanity_check.py`).
- Per default (`--signal-scope both`) lo stesso segnale viene inserito sia nei reali sia nei
  sintetici (che hanno etichette coerenti con i donatori), mantenendo la Fase 1 rigorosamente
  non supervisionata (solo ricostruzione MSE sui sintetici, senza usare le etichette).
- In alternativa (`--signal-scope real_only`) il segnale viene inserito solo nei pazienti reali,
  per misurare quanto il collo di bottiglia congelato vs fine-tuned riesca a propagare un segnale
  assente nei dati sintetici di pre-training.
- Per ogni `(attention_on, delta_std, outer_fold)`, la Fase 1 viene addestrata una sola volta e
  i pesi iniziali dell'encoder vengono condivisi identicamente tra le due modalità di Fase 2.
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DEFAULT_CONFIG = Path(
    "results/kaggle_autoencoder_nested_cv/dm_128/rall/attention_off/tables/canonical_ae_config.yaml"
)
N_SIGNAL_FEATURES = 20
DEFAULT_DELTAS = (0.0, 0.25, 0.5, 1.0)


def _parse_ratio(raw: str) -> float | None:
    if raw.strip().lower() in {"all", "none"}:
        return None
    val = float(raw)
    if val <= 0.0:
        raise argparse.ArgumentTypeError(
            f"--synthetic-ratio deve essere > 0 oppure 'all', ricevuto {raw!r}."
        )
    return val


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Planted-signal sanity check sull'Autoencoder a due fasi (frozen vs fine-tuned)."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG,
        help=f"Configurazione YAML canonica dell'Autoencoder (default: {DEFAULT_CONFIG}).",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data"),
        help="Cartella con real_with_labels.csv e synthetic_with_labels.csv (default: data).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/sanity_check_autoencoder"),
        help="Cartella di output per CSV, JSON e figura.",
    )
    parser.add_argument(
        "--attention-modes",
        choices=["both", "off", "on"],
        default="both",
        help="Modalità di attention da testare (default: both).",
    )
    parser.add_argument(
        "--synthetic-ratio",
        type=_parse_ratio,
        default=None,
        help="Quota sintetica Fase 1 rispetto ai reali di training (default: all).",
    )
    parser.add_argument(
        "--deltas",
        type=float,
        nargs="+",
        default=list(DEFAULT_DELTAS),
        help="Ampiezza del segnale artificiale in deviazioni standard (default: 0.0 0.25 0.5 1.0).",
    )
    parser.add_argument(
        "--signal-scope",
        choices=["both", "real_only"],
        default="both",
        help="Dove iniettare il segnale: 'both' (reali + sintetici) o 'real_only' (solo reali).",
    )
    parser.add_argument(
        "--phase2-epochs",
        type=int,
        default=30,
        help="Epoche di Fase 2 per entrambe le modalità (default: 30, come Test 0 MLP).",
    )
    parser.add_argument(
        "--frozen-lr",
        type=float,
        default=1e-3,
        help="Learning rate di Fase 2 con encoder congelato (default: 1e-3).",
    )
    parser.add_argument(
        "--finetune-lr",
        type=float,
        default=1e-4,
        help="Learning rate di Fase 2 con encoder fine-tuned (default: 1e-4).",
    )
    parser.add_argument(
        "--mlp-ref-csv",
        type=Path,
        default=Path("results/sanity_check/test0_planted_signal.csv"),
        help="CSV opzionale del Test 0 MLP da tracciare come riferimento nella figura.",
    )
    parser.add_argument("--verbose", type=int, default=0)
    return parser.parse_args()


def _plant_signal_in_df(
    df: Any,
    feat_cols: list[str],
    feat_std: Any,
    signal_features: dict[str, Any],
    targets: tuple[str, ...],
    delta: float,
) -> Any:
    import numpy as np
    import pandas as pd

    if delta == 0.0:
        return df.copy()

    values = df[feat_cols].to_numpy(dtype=np.float64, copy=True)
    for target in targets:
        pos = np.flatnonzero(df[target].to_numpy() == 1)
        idx = signal_features[target]
        values[np.ix_(pos, idx)] += float(delta) * feat_std[idx]

    out = df.copy()
    out[feat_cols] = pd.DataFrame(values, columns=feat_cols, index=df.index)
    return out


def _plot_results(
    results_df: Any,
    targets: tuple[str, ...],
    out_path: Path,
    mlp_ref_csv: Path,
    signal_scope: str,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    mlp_df = pd.read_csv(mlp_ref_csv) if mlp_ref_csv.exists() else None
    attn_modes = list(dict.fromkeys(results_df["attention_on"].tolist()))

    fig, axes = plt.subplots(
        len(attn_modes),
        len(targets),
        figsize=(5.5 * len(targets), 4.2 * len(attn_modes)),
        squeeze=False,
        sharey=True,
    )

    styles = {
        "frozen": {"color": "#2a6f97", "marker": "o", "label": "AE frozen (lr=1e-3)"},
        "fine_tuned": {
            "color": "#e07a5f",
            "marker": "s",
            "label": "AE fine-tuned (lr=1e-4)",
        },
    }

    for row_idx, attn_on in enumerate(attn_modes):
        sub_attn = results_df[results_df["attention_on"] == attn_on]
        attn_label = "Attention ON" if attn_on else "Attention OFF"
        for col_idx, target in enumerate(targets):
            ax = axes[row_idx][col_idx]
            for mode in ("frozen", "fine_tuned"):
                sub = sub_attn[sub_attn["mode"] == mode].sort_values("delta_std")
                st = styles[mode]
                ax.plot(
                    sub["delta_std"],
                    sub[f"{target}_roc_auc"],
                    marker=st["marker"],
                    linewidth=2,
                    color=st["color"],
                    label=st["label"],
                )
            if mlp_df is not None and f"{target}_roc_auc" in mlp_df.columns:
                ax.plot(
                    mlp_df["delta_std"],
                    mlp_df[f"{target}_roc_auc"],
                    linestyle="--",
                    marker="^",
                    linewidth=1.5,
                    color="#555555",
                    alpha=0.8,
                    label="MLP baseline (Test 0)",
                )
            ax.axhline(0.5, color="black", linestyle=":", linewidth=1)
            ax.set_title(f"{target} — {attn_label} ({signal_scope})")
            ax.set_xlabel("Segnale artificiale (delta std)")
            if col_idx == 0:
                ax.set_ylabel("ROC-AUC OOF (livello paziente)")
            ax.set_ylim(0.2, 1.03)
            ax.grid(alpha=0.25)
            ax.legend(fontsize=8, loc="lower right")

    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def main() -> int:
    args = _parse_args()

    # Deve essere impostato PRIMA di importare TensorFlow (CPU deterministica)
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    os.environ.setdefault("TF_DETERMINISTIC_OPS", "1")

    import numpy as np
    import pandas as pd
    from sklearn.metrics import roc_auc_score
    from tensorflow import keras  # ty: ignore[missing-module-member]

    from src.data.loader import validate_dataframe_integrity
    from src.data.splitter import generate_patient_folds
    from src.models.autoencoder import (
        build_autoencoder_phase1,
        build_classifier_phase2,
    )
    from src.training.autoencoder_nested_cv import (
        _assert_no_synthetic_parent_leakage,
        _filter_synth_by_ids,
        _scale_and_aggregate_ae_split,
        _select_synth_ids_for_fold,
    )
    from src.training.autoencoder_trainer import (
        make_phase2_trainer_config,
        train_phase1_with_early_stopping,
    )
    from src.training.nested_cv import (
        _config_with_strategy,
        _evaluate_predictions_by_target,
        _extract_target_dict,
        _filter_by_base_patients,
        _namespace_to_plain,
        load_real_internal_dataset,
        predict_probabilities,
    )
    from src.training.trainer import train_fixed_epochs
    from src.utils.config import ConfigLoader
    from src.utils.reproducibility import set_global_seed

    logging.basicConfig(level=logging.WARNING)

    config = ConfigLoader(args.config).get_config()
    targets = tuple(str(t) for t in config.experiment.targets)
    base_seed = int(config.experiment.random_seed)
    set_global_seed(base_seed)

    df_real = load_real_internal_dataset(args.data_dir, validate=True)
    synth_path = args.data_dir / "synthetic_with_labels.csv"
    df_synth = pd.read_csv(synth_path)
    validate_dataframe_integrity(
        df_synth,
        dataset_name=synth_path.name,
        expected_rows=len(df_synth),
        has_labels=True,
    )

    # Stessi 5 fold esterni a livello paziente della Nested CV
    outer_folds = generate_patient_folds(df_real, config=config, df_synth=df_synth)

    prefix = str(config.preprocessing.features.prefix)
    feat_cols = [c for c in df_real.columns if c.startswith(prefix)]
    feat_std = df_real[feat_cols].to_numpy(dtype=np.float64).std(axis=0)

    # Stesse 20 feature per target del Test 0 MLP (stesso base_seed=42)
    rng_sig = np.random.default_rng(base_seed)
    chosen = rng_sig.choice(
        len(feat_cols), size=N_SIGNAL_FEATURES * len(targets), replace=False
    )
    signal_features = {
        t: chosen[i * N_SIGNAL_FEATURES : (i + 1) * N_SIGNAL_FEATURES]
        for i, t in enumerate(targets)
    }

    ae_cfg = config.autoencoder
    arch = ae_cfg.architecture
    p1 = ae_cfg.phase1
    p2 = ae_cfg.phase2
    cfg_tokens = _config_with_strategy(config, str(ae_cfg.aggregation_strategy))
    p2_trainer_cfg = make_phase2_trainer_config(config)
    p2_batch_size = int(p2.batch_size)
    p2_loss_weights = (
        _namespace_to_plain(p2.loss_weights)
        if getattr(p2, "loss_weights", None) is not None
        else None
    )
    threshold = float(config.evaluation.decision_threshold)
    fold_seed_stride = int(getattr(config.splitting, "fold_seed_stride", 1))
    quota_tol = float(getattr(config.splitting, "quota_integer_tol", 1e-9))

    if args.attention_modes == "both":
        attn_modes = [False, True]
    elif args.attention_modes == "off":
        attn_modes = [False]
    else:
        attn_modes = [True]

    mode_specs = [
        ("frozen", True, float(args.frozen_lr)),
        ("fine_tuned", False, float(args.finetune_lr)),
    ]

    rows: list[dict[str, Any]] = []
    t_start = time.time()

    for attn_on in attn_modes:
        attn_name = "Attention ON" if attn_on else "Attention OFF"
        print(
            f"\n=== Autoencoder Planted Signal | {attn_name} | scope={args.signal_scope} "
            f"| d_model={int(arch.d_model)}, k={int(arch.latent_dim)}, "
            f"hidden={list(p2.hidden_units)}, p2_epochs={args.phase2_epochs} ==="
        )

        for delta in args.deltas:
            t_delta = time.time()
            df_real_sig = _plant_signal_in_df(
                df_real, feat_cols, feat_std, signal_features, targets, delta
            )
            if args.signal_scope == "both":
                df_synth_sig = _plant_signal_in_df(
                    df_synth, feat_cols, feat_std, signal_features, targets, delta
                )
            else:
                df_synth_sig = df_synth.copy()

            pooled: dict[str, dict[str, tuple[list[Any], list[Any]]]] = {
                mode_name: {t: ([], []) for t in targets}
                for mode_name, _, _ in mode_specs
            }
            fold_aucs: dict[str, dict[str, list[float]]] = {
                mode_name: {t: [] for t in targets} for mode_name, _, _ in mode_specs
            }
            p1_val_mses: list[float] = []
            p1_best_epochs: list[int] = []

            for outer_fold in outer_folds:
                outer_idx = outer_fold.fold_idx
                outer_val_set = set(outer_fold.val_real_patient_ids)

                df_outer_train = _filter_by_base_patients(
                    df_real_sig, outer_fold.train_real_patient_ids
                )
                df_outer_val = _filter_by_base_patients(
                    df_real_sig, outer_fold.val_real_patient_ids
                )

                outer_quota_seed = base_seed + outer_idx * fold_seed_stride
                outer_synth_ids = _select_synth_ids_for_fold(
                    eligible_synth_ids=outer_fold.eligible_synthetic_ids,
                    n_real_train_patients=len(outer_fold.train_real_patient_ids),
                    synthetic_ratio=args.synthetic_ratio,
                    random_state=outer_quota_seed,
                    quota_integer_tol=quota_tol,
                )
                _assert_no_synthetic_parent_leakage(
                    outer_synth_ids,
                    forbidden_real_ids=outer_val_set,
                    context=f"ae_sanity_outer={outer_idx}",
                )
                # Rimozione esplicita delle etichette dai sintetici prima della Fase 1
                df_outer_synth = _filter_synth_by_ids(
                    df_synth_sig, outer_synth_ids
                ).drop(columns=list(targets), errors="ignore")

                agg_train, agg_val, agg_synth = _scale_and_aggregate_ae_split(
                    df_real_train=df_outer_train,
                    df_real_val=df_outer_val,
                    df_synth_phase1=df_outer_synth,
                    cfg_tokens=cfg_tokens,
                )
                y_train = _extract_target_dict(agg_train, targets)
                token_shape = (
                    int(agg_train.features.shape[1]),
                    int(agg_train.features.shape[2]),
                )

                # Fase 1 addestrata una volta per fold e condivisa tra frozen e fine-tuned
                refit_seed_p1 = base_seed + 500_000 + outer_idx * 1000
                refit_seed_p2 = base_seed + 600_000 + outer_idx * 1000
                keras.backend.clear_session()

                bundle = build_autoencoder_phase1(
                    input_shape=token_shape,
                    d_model=int(arch.d_model),
                    latent_dim=int(arch.latent_dim),
                    attention_on=bool(attn_on),
                    num_heads=int(arch.num_heads),
                    ff_multiplier=int(arch.ff_multiplier),
                    encoder_dropout=float(arch.encoder_dropout),
                    decoder_dropout=float(arch.decoder_dropout),
                    l2=float(arch.l2),
                    latent_activation=arch.latent_activation,
                    optimizer=str(p1.optimizer),
                    learning_rate=float(p1.learning_rate),
                    clipnorm=float(p1.clipnorm) if p1.clipnorm is not None else None,
                    seed=refit_seed_p1,
                )
                p1_res = train_phase1_with_early_stopping(
                    bundle=bundle,
                    agg_synth=agg_synth,
                    config=config,
                    seed=refit_seed_p1,
                    verbose=args.verbose,
                )
                p1_val_mses.append(float(p1_res.best_val_mse))
                p1_best_epochs.append(int(p1_res.best_epoch))

                saved_enc_weights = copy.deepcopy(bundle.encoder.get_weights())

                for mode_name, freeze_encoder, phase2_lr in mode_specs:
                    bundle.encoder.set_weights(copy.deepcopy(saved_enc_weights))
                    clf = build_classifier_phase2(
                        encoder=bundle.encoder,
                        targets=targets,
                        hidden_units=list(p2.hidden_units),
                        activation=str(p2.activation),
                        dropout=float(p2.dropout),
                        l2=float(p2.l2),
                        freeze_encoder=freeze_encoder,
                        optimizer=str(p2.optimizer),
                        learning_rate=phase2_lr,
                        loss_weights=p2_loss_weights,
                        clipnorm=float(p2.clipnorm)
                        if p2.clipnorm is not None
                        else None,
                        seed=refit_seed_p2,
                    )
                    p2_res = train_fixed_epochs(
                        model=clf,
                        x_train=agg_train.features,
                        y_train=y_train,
                        n_epochs=int(args.phase2_epochs),
                        config=p2_trainer_cfg,
                        seed=refit_seed_p2,
                        verbose=args.verbose,
                    )

                    # Controllo runtime: frozen non deve alterare i pesi dell'encoder;
                    # fine_tuned deve aggiornarli.
                    post_enc_weights = bundle.encoder.get_weights()
                    max_delta_w = max(
                        float(np.max(np.abs(a - b)))
                        for a, b in zip(saved_enc_weights, post_enc_weights)
                    )
                    if freeze_encoder and max_delta_w > 0.0:
                        raise RuntimeError(
                            f"Encoder frozen modificato (max_delta={max_delta_w})!"
                        )
                    if not freeze_encoder and max_delta_w == 0.0:
                        raise RuntimeError(
                            "Encoder fine-tuned non è stato aggiornato durante la Fase 2!"
                        )

                    probs_val = predict_probabilities(
                        model=p2_res.model,
                        features=agg_val.features,
                        targets=targets,
                        batch_size=p2_batch_size,
                    )
                    val_patient_preds, val_metrics = _evaluate_predictions_by_target(
                        agg_val=agg_val,
                        probs_by_target=probs_val,
                        targets=targets,
                        threshold=threshold,
                    )
                    for target in targets:
                        pp = val_patient_preds[target]
                        pooled[mode_name][target][0].append(pp.y_true)
                        pooled[mode_name][target][1].append(pp.y_prob)
                        fold_aucs[mode_name][target].append(
                            float(val_metrics[target]["roc_auc"])
                        )

            keras.backend.clear_session()

            p1_mse_mean = float(np.mean(p1_val_mses))
            p1_ep_mean = float(np.mean(p1_best_epochs))
            for mode_name, freeze_encoder, phase2_lr in mode_specs:
                row: dict[str, Any] = {
                    "attention_on": bool(attn_on),
                    "mode": mode_name,
                    "freeze_encoder": bool(freeze_encoder),
                    "phase2_lr": phase2_lr,
                    "signal_scope": args.signal_scope,
                    "delta_std": float(delta),
                    "phase1_val_mse_mean": p1_mse_mean,
                    "phase1_best_epoch_mean": p1_ep_mean,
                }
                for target in targets:
                    y_all = np.concatenate(pooled[mode_name][target][0])
                    p_all = np.concatenate(pooled[mode_name][target][1])
                    row[f"{target}_roc_auc"] = float(roc_auc_score(y_all, p_all))
                    row[f"{target}_fold_auc_mean"] = float(
                        np.mean(fold_aucs[mode_name][target])
                    )
                rows.append(row)

            elapsed_d = time.time() - t_delta
            print(
                f"  delta={delta:.2f} std (p1_mse={p1_mse_mean:.3f}, {elapsed_d:.1f}s):"
            )
            for r in rows[-len(mode_specs) :]:
                print(
                    f"    {r['mode']:10s} (lr={r['phase2_lr']:.0e}): "
                    + ", ".join(f"{t} AUC = {r[f'{t}_roc_auc']:.3f}" for t in targets)
                )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results_df = pd.DataFrame(rows)
    csv_path = out_dir / "planted_signal_results.csv"
    results_df.to_csv(csv_path, index=False)

    summary = {
        "config_path": str(args.config),
        "signal_scope": args.signal_scope,
        "synthetic_ratio": args.synthetic_ratio,
        "n_signal_features": N_SIGNAL_FEATURES,
        "deltas": [float(d) for d in args.deltas],
        "architecture": {
            "d_model": int(arch.d_model),
            "latent_dim": int(arch.latent_dim),
            "num_heads": int(arch.num_heads),
            "ff_multiplier": int(arch.ff_multiplier),
            "clf_hidden_units": list(p2.hidden_units),
            "clf_dropout": float(p2.dropout),
            "clf_l2": float(p2.l2),
        },
        "phase2_epochs": int(args.phase2_epochs),
        "frozen_lr": float(args.frozen_lr),
        "finetune_lr": float(args.finetune_lr),
        "elapsed_seconds": round(time.time() - t_start, 2),
        "results": rows,
    }
    json_path = out_dir / "summary.json"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    fig_path = out_dir / "planted_signal_comparison.png"
    _plot_results(
        results_df=results_df,
        targets=targets,
        out_path=fig_path,
        mlp_ref_csv=args.mlp_ref_csv,
        signal_scope=args.signal_scope,
    )

    print(f"\nCompletato in {time.time() - t_start:.1f}s.")
    print(f"CSV:    {csv_path}")
    print(f"JSON:   {json_path}")
    print(f"Figura: {fig_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
