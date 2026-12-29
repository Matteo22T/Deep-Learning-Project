"""
Valutazione 5-fold outer CV dell'Autoencoder con configurazione canonica congelata
(senza inner CV / grid search).

Permette di valutare quote sintetiche alte come `2.0` (80 sintetici per outer fold)
o eseguire in un colpo solo lo sweep completo (`0.5 1.0 1.5 2.0 all`) riutilizzando
gli stessi 5 outer fold, lo stesso scaler leak-free e lo stesso formato di artefatti
della Nested CV principale.

Esempi d'uso:
    uv run python scripts/run_autoencoder_fixed_cv.py \
        --config results/02_autoencoder_nested_cv/dm128_rall_frozen/rall_attention_off/tables/canonical_ae_config.yaml \
        --synthetic-ratio 2.0 \
        --output-dir results/03_autoencoder_sweep/from_dm128_rall/attention_off

    uv run python scripts/run_autoencoder_fixed_cv.py \
        --config results/02_autoencoder_nested_cv/dm128_rall_frozen/rall_attention_off/tables/canonical_ae_config.yaml \
        --synthetic-ratios 0.5 1.0 1.5 2.0 all \
        --output-dir results/03_autoencoder_sweep/from_dm128_rall/attention_off
"""

from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import yaml
from tensorflow import keras  # ty: ignore[missing-module-member]

from src.data.loader import validate_dataframe_integrity
from src.data.splitter import FoldSplit, generate_patient_folds
from src.evaluation.bootstrap_ci import (
    ConfidenceInterval,
    compute_patient_bootstrap_ci,
)
from src.evaluation.metrics import (
    SCALAR_METRIC_NAMES,
    ClinicalConsistencyReport,
    PatientPredictions,
    apply_exploratory_consistency_correction,
    check_clinical_consistency,
    compute_binary_metrics,
    summarize_fold_metrics,
)
from src.models.autoencoder import (
    build_autoencoder_phase1,
    build_classifier_phase2,
)
from src.training.autoencoder_nested_cv import (
    AECandidateSpec,
    AENestedCVResult,
    AEOuterFoldResult,
    _assert_no_synthetic_parent_leakage,
    _filter_synth_by_ids,
    _scale_and_aggregate_ae_split,
    _select_synth_ids_for_fold,
    save_autoencoder_nested_cv_artifacts,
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
    _make_fast_metric_fn,
    _namespace_to_plain,
    load_real_internal_dataset,
    predict_probabilities,
)
from src.training.trainer import train_fixed_epochs
from src.utils.config import ConfigLoader
from src.utils.reproducibility import set_global_seed

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def _parse_ratio(raw: str) -> float | None:
    if raw.strip().lower() in {"all", "none"}:
        return None
    val = float(raw)
    if val <= 0.0:
        raise argparse.ArgumentTypeError(
            f"--synthetic-ratio deve essere > 0 oppure 'all', ricevuto {raw!r}."
        )
    return val


def _ratio_folder_tag(ratio: float | None) -> str:
    if ratio is None:
        return "rall"
    return f"r{round(ratio * 100):03d}"


def _load_synthetic_dataset(synth_path: Path) -> pd.DataFrame:
    if not synth_path.exists() or not synth_path.is_file():
        raise FileNotFoundError(f"Synthetic dataset not found: {synth_path}")
    df_synth = pd.read_csv(synth_path)
    if not df_synth["patient_id"].astype(str).str.contains("__", regex=False).all():
        raise ValueError(
            f"Non-synthetic patient IDs detected in {synth_path}; expected 'Host__Donor' format."
        )
    has_labels = {"OS_1y", "PFS_1y"}.issubset(df_synth.columns)
    validate_dataframe_integrity(
        df_synth,
        dataset_name=synth_path.name,
        expected_rows=len(df_synth),
        has_labels=has_labels,
    )
    return df_synth


def _resolve_fixed_spec(
    config: SimpleNamespace,
    raw_yaml: dict[str, Any],
    phase2_epochs_override: int | None,
) -> tuple[AECandidateSpec, int, bool]:
    """Estrae candidato congelato, epoche Fase 2 e attention_on dal YAML canonico."""
    frozen = raw_yaml.get("frozen_ae_from_inner_cv") or {}
    arch = config.autoencoder.architecture
    p2 = config.autoencoder.phase2

    latent_dim = int(frozen.get("latent_dim", arch.latent_dim))
    clf_hidden = tuple(int(u) for u in frozen.get("clf_hidden_units", p2.hidden_units))
    clf_dropout = float(frozen.get("clf_dropout", p2.dropout))
    clf_l2 = float(frozen.get("clf_l2", p2.l2))
    candidate_id = str(frozen.get("candidate_id", f"fixed_k{latent_dim}"))
    attention_on = bool(frozen.get("attention_on", arch.attention_on))

    if phase2_epochs_override is not None:
        refit_epochs = int(phase2_epochs_override)
    elif "reference_phase2_median_epoch" in frozen:
        refit_epochs = int(frozen["reference_phase2_median_epoch"])
    else:
        raise ValueError(
            "Il file --config non contiene 'frozen_ae_from_inner_cv.reference_phase2_median_epoch'. "
            "Passa un canonical_ae_config.yaml oppure specifica --phase2-epochs."
        )

    if refit_epochs <= 0:
        raise ValueError(f"phase2_epochs deve essere > 0, ricevuto {refit_epochs}.")

    candidate = AECandidateSpec(
        candidate_id=candidate_id,
        candidate_idx=0,
        latent_dim=latent_dim,
        clf_hidden_units=clf_hidden,
        clf_dropout=clf_dropout,
        clf_l2=clf_l2,
    )
    return candidate, refit_epochs, attention_on


def run_autoencoder_fixed_cv(
    df_real: pd.DataFrame,
    df_synth: pd.DataFrame,
    config: SimpleNamespace,
    candidate: AECandidateSpec,
    refit_epochs: int,
    attention_on: bool,
    synthetic_ratio: float | None,
    source_config_path: Path,
    verbose: int = 0,
) -> AENestedCVResult:
    """Esegue solo i 5 outer fold con configurazione canonica congelata (zero inner CV)."""
    if df_real["patient_id"].astype(str).str.contains("__", regex=False).any():
        raise ValueError("Rilevati ID sintetici dentro df_real.")
    if not df_synth["patient_id"].astype(str).str.contains("__", regex=False).all():
        raise ValueError("Rilevati ID non sintetici dentro df_synth.")

    base_seed = int(config.experiment.random_seed)
    set_global_seed(base_seed)

    targets = tuple(str(t) for t in config.experiment.targets)
    threshold = float(config.evaluation.decision_threshold)
    confidence_level = float(config.evaluation.confidence_level)
    n_resamples = int(config.evaluation.bootstrap_resamples)
    bootstrap_stratified = bool(config.evaluation.bootstrap_stratified)
    fold_seed_stride = int(getattr(config.splitting, "fold_seed_stride", 1))
    quota_tol = float(getattr(config.splitting, "quota_integer_tol", 1e-9))

    ae_cfg = config.autoencoder
    arch = ae_cfg.architecture
    p1 = ae_cfg.phase1
    p2 = ae_cfg.phase2
    p2_trainer_cfg = make_phase2_trainer_config(config)
    p2_batch_size = int(p2.batch_size)
    freeze_encoder = bool(p2.freeze_encoder)
    p2_loss_weights = (
        _namespace_to_plain(p2.loss_weights)
        if getattr(p2, "loss_weights", None) is not None
        else None
    )

    cfg_tokens = _config_with_strategy(config, str(ae_cfg.aggregation_strategy))
    outer_folds: list[FoldSplit] = generate_patient_folds(
        df_real, config=config, df_synth=df_synth
    )

    logger.info(
        "Avvio Fixed 5-Fold CV | cand=%s (d_model=%d, k=%d, hidden=%s, drop=%.2f, l2=%g) "
        "| attention_on=%s | freeze_encoder=%s | p2_lr=%g | p2_epochs=%d | ratio=%s",
        candidate.candidate_id,
        int(arch.d_model),
        candidate.latent_dim,
        list(candidate.clf_hidden_units),
        candidate.clf_dropout,
        candidate.clf_l2,
        attention_on,
        freeze_encoder,
        float(p2.learning_rate),
        refit_epochs,
        synthetic_ratio,
    )

    outer_results: list[AEOuterFoldResult] = []
    oof_patient_outer_folds: dict[str, int] = {}

    for outer_fold in outer_folds:
        outer_idx = outer_fold.fold_idx
        outer_train_set = set(outer_fold.train_real_patient_ids)
        outer_val_set = set(outer_fold.val_real_patient_ids)
        assert outer_train_set.isdisjoint(outer_val_set)

        df_outer_train = _filter_by_base_patients(
            df_real, outer_fold.train_real_patient_ids
        )
        df_outer_val = _filter_by_base_patients(
            df_real, outer_fold.val_real_patient_ids
        )

        outer_quota_seed = base_seed + outer_idx * fold_seed_stride
        outer_synth_ids = _select_synth_ids_for_fold(
            eligible_synth_ids=outer_fold.eligible_synthetic_ids,
            n_real_train_patients=len(outer_fold.train_real_patient_ids),
            synthetic_ratio=synthetic_ratio,
            random_state=outer_quota_seed,
            quota_integer_tol=quota_tol,
        )
        _assert_no_synthetic_parent_leakage(
            outer_synth_ids,
            forbidden_real_ids=outer_val_set,
            context=f"fixed_outer={outer_idx}",
        )
        df_outer_synth = _filter_synth_by_ids(df_synth, outer_synth_ids)

        agg_out_train, agg_out_val, agg_out_synth = _scale_and_aggregate_ae_split(
            df_real_train=df_outer_train,
            df_real_val=df_outer_val,
            df_synth_phase1=df_outer_synth,
            cfg_tokens=cfg_tokens,
        )
        y_out_train = _extract_target_dict(agg_out_train, targets)
        out_token_shape = (
            int(agg_out_train.features.shape[1]),
            int(agg_out_train.features.shape[2]),
        )

        refit_seed_p1 = base_seed + 500_000 + outer_idx * 1000
        refit_seed_p2 = base_seed + 600_000 + outer_idx * 1000
        keras.backend.clear_session()

        out_bundle = build_autoencoder_phase1(
            input_shape=out_token_shape,
            d_model=int(arch.d_model),
            latent_dim=int(candidate.latent_dim),
            attention_on=bool(attention_on),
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
        out_p1_res = train_phase1_with_early_stopping(
            bundle=out_bundle,
            agg_synth=agg_out_synth,
            config=config,
            seed=refit_seed_p1,
            verbose=verbose,
        )

        out_clf = build_classifier_phase2(
            encoder=out_bundle.encoder,
            targets=targets,
            hidden_units=candidate.clf_hidden_units,
            activation=str(p2.activation),
            dropout=candidate.clf_dropout,
            l2=candidate.clf_l2,
            freeze_encoder=freeze_encoder,
            optimizer=str(p2.optimizer),
            learning_rate=float(p2.learning_rate),
            loss_weights=p2_loss_weights,
            clipnorm=float(p2.clipnorm) if p2.clipnorm is not None else None,
            seed=refit_seed_p2,
        )
        out_p2_res = train_fixed_epochs(
            model=out_clf,
            x_train=agg_out_train.features,
            y_train=y_out_train,
            n_epochs=refit_epochs,
            config=p2_trainer_cfg,
            seed=refit_seed_p2,
            verbose=verbose,
        )

        probs_out_val = predict_probabilities(
            model=out_p2_res.model,
            features=agg_out_val.features,
            targets=targets,
            batch_size=p2_batch_size,
        )
        val_patient_preds, val_metrics_by_target = _evaluate_predictions_by_target(
            agg_val=agg_out_val,
            probs_by_target=probs_out_val,
            targets=targets,
            threshold=threshold,
        )

        for pid in outer_fold.val_real_patient_ids:
            oof_patient_outer_folds[pid] = outer_idx

        logger.info(
            "Outer fold %d/%d | synth=%d/%d | p1_ep=%d | p1_mse=%.4f | %s",
            outer_idx + 1,
            len(outer_folds),
            len(outer_synth_ids),
            len(outer_fold.eligible_synthetic_ids),
            out_p1_res.best_epoch,
            out_p1_res.best_val_mse,
            " | ".join(
                f"{t} AUC={val_metrics_by_target[t]['roc_auc']:.4f}" for t in targets
            ),
        )

        outer_results.append(
            AEOuterFoldResult(
                outer_fold_idx=outer_idx,
                selected_candidate=candidate,
                selected_median_epoch=refit_epochs,
                selected_inner_best_epochs=[],
                n_synth_used_outer=len(outer_synth_ids),
                phase1_best_epoch=out_p1_res.best_epoch,
                phase1_best_val_mse=out_p1_res.best_val_mse,
                phase1_history=out_p1_res.history,
                phase2_refit_history=out_p2_res.history,
                val_patient_predictions=val_patient_preds,
                val_metrics_by_target=val_metrics_by_target,
                val_strata_counts=dict(outer_fold.val_strata_counts),
                inner_summaries=[],
            )
        )

    keras.backend.clear_session()

    fold_metric_summaries: dict[str, dict[str, ConfidenceInterval]] = {}
    oof_predictions: dict[str, PatientPredictions] = {}
    oof_metrics_by_target: dict[str, dict[str, Any]] = {}
    oof_bootstrap_cis: dict[str, dict[str, ConfidenceInterval]] = {}

    for t_idx, target in enumerate(targets):
        fold_metrics_list = [r.val_metrics_by_target[target] for r in outer_results]
        fold_metric_summaries[target] = summarize_fold_metrics(
            fold_metrics_list, confidence_level=confidence_level
        )

        pooled_records: list[tuple[str, int, float, int, tuple[str, ...]]] = []
        for r in outer_results:
            pp = r.val_patient_predictions[target]
            for pid, yt, yp, cnt, srcs in zip(
                pp.base_patient_ids,
                pp.y_true.tolist(),
                pp.y_prob.tolist(),
                pp.timepoint_counts,
                pp.source_patient_ids,
            ):
                pooled_records.append((pid, int(yt), float(yp), int(cnt), srcs))

        pooled_records.sort(key=lambda item: item[0])
        pooled_pids = tuple(item[0] for item in pooled_records)
        assert len(pooled_pids) == len(set(pooled_pids))

        oof_pp = PatientPredictions(
            base_patient_ids=pooled_pids,
            y_true=np.asarray([item[1] for item in pooled_records], dtype=np.int64),
            y_prob=np.asarray([item[2] for item in pooled_records], dtype=np.float64),
            timepoint_counts=tuple(item[3] for item in pooled_records),
            source_patient_ids=tuple(item[4] for item in pooled_records),
        )
        oof_predictions[target] = oof_pp
        oof_metrics_by_target[target] = compute_binary_metrics(
            y_true=oof_pp.y_true,
            y_prob=oof_pp.y_prob,
            threshold=threshold,
        )

        boot_cis: dict[str, ConfidenceInterval] = {}
        for m_idx, metric_name in enumerate(SCALAR_METRIC_NAMES):
            boot_seed = base_seed + 900_000 + t_idx * 100 + m_idx
            boot_cis[metric_name] = compute_patient_bootstrap_ci(
                y_true=oof_pp.y_true,
                y_prob=oof_pp.y_prob,
                metric_fn=_make_fast_metric_fn(metric_name, threshold),
                n_resamples=n_resamples,
                confidence_level=confidence_level,
                stratified=bootstrap_stratified,
                random_state=boot_seed,
            )
        oof_bootstrap_cis[target] = boot_cis

    clinical_raw: ClinicalConsistencyReport | None = None
    clinical_exploratory: dict[str, Any] | None = None
    if (
        bool(config.evaluation.check_clinical_consistency)
        and "OS_1y" in oof_predictions
        and "PFS_1y" in oof_predictions
    ):
        os_oof = oof_predictions["OS_1y"]
        pfs_oof = oof_predictions["PFS_1y"]
        clinical_raw = check_clinical_consistency(
            base_patient_ids=os_oof.base_patient_ids,
            prob_os=os_oof.y_prob,
            prob_pfs=pfs_oof.y_prob,
            threshold=threshold,
        )
        if bool(config.evaluation.run_exploratory_consistency_correction):
            corrected_os_prob = apply_exploratory_consistency_correction(
                prob_os=os_oof.y_prob, prob_pfs=pfs_oof.y_prob
            )
            corrected_report = check_clinical_consistency(
                base_patient_ids=os_oof.base_patient_ids,
                prob_os=corrected_os_prob,
                prob_pfs=pfs_oof.y_prob,
                threshold=threshold,
            )
            clinical_exploratory = {
                "note": "Exploratory post-processing only; original predictions were not overwritten.",
                "post_correction_report": asdict(corrected_report),
                "os_1y_metrics_post_correction": compute_binary_metrics(
                    y_true=os_oof.y_true,
                    y_prob=corrected_os_prob,
                    threshold=threshold,
                ),
            }

    cfg_dict = _namespace_to_plain(config)
    cfg_dict["autoencoder"]["architecture"]["attention_on"] = bool(attention_on)
    cfg_dict["autoencoder"]["architecture"]["latent_dim"] = int(candidate.latent_dim)
    cfg_dict["autoencoder"]["phase2"]["hidden_units"] = list(candidate.clf_hidden_units)
    cfg_dict["autoencoder"]["phase2"]["dropout"] = float(candidate.clf_dropout)
    cfg_dict["autoencoder"]["phase2"]["l2"] = float(candidate.clf_l2)
    cfg_dict["fixed_cv_evaluation"] = {
        "source_config": str(source_config_path),
        "synthetic_ratio": synthetic_ratio,
        "attention_on": bool(attention_on),
        "freeze_encoder": bool(freeze_encoder),
        "phase2_learning_rate": float(p2.learning_rate),
        "phase2_epochs": int(refit_epochs),
        "candidate_id": candidate.candidate_id,
    }

    selection_row = candidate.to_flat_dict()
    selection_row["fixed_eval_synthetic_ratio"] = synthetic_ratio
    selection_row["fixed_eval_phase2_epochs"] = refit_epochs
    selection_row["mean_phase1_outer_val_mse"] = float(
        np.mean([r.phase1_best_val_mse for r in outer_results])
    )

    return AENestedCVResult(
        attention_on=bool(attention_on),
        synthetic_ratio=synthetic_ratio,
        targets=targets,
        candidates=[candidate],
        outer_fold_results=outer_results,
        fold_metric_summaries=fold_metric_summaries,
        oof_predictions=oof_predictions,
        oof_patient_outer_folds=oof_patient_outer_folds,
        oof_metrics_by_target=oof_metrics_by_target,
        oof_bootstrap_cis=oof_bootstrap_cis,
        clinical_consistency_raw=clinical_raw,
        clinical_consistency_exploratory=clinical_exploratory,
        canonical_candidate=candidate,
        canonical_median_epoch=refit_epochs,
        canonical_config_dict=cfg_dict,
        canonical_selection_table=[selection_row],
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Esegue la 5-fold outer CV con configurazione Autoencoder canonica congelata."
    )
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Percorso al file canonical_ae_config.yaml congelato.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data"),
        help="Cartella contenente real_with_labels.csv e il CSV sintetico (default: data).",
    )
    parser.add_argument(
        "--real-file",
        type=str,
        default="real_with_labels.csv",
        help="Nome del file reale etichettato dentro --data-dir.",
    )
    parser.add_argument(
        "--synth-file",
        type=str,
        default="synthetic_with_labels.csv",
        help="Nome del file sintetico dentro --data-dir.",
    )
    parser.add_argument(
        "--synthetic-ratios",
        "--synthetic-ratio",
        dest="synthetic_ratios",
        nargs="+",
        type=_parse_ratio,
        default=[2.0],
        help="Una o più quote sintetiche da valutare (es. 2.0 oppure 0.5 1.0 1.5 2.0 all).",
    )
    parser.add_argument(
        "--phase2-epochs",
        type=int,
        default=None,
        help="Override opzionale delle epoche di Fase 2 (default: da frozen_ae_from_inner_cv).",
    )
    parser.add_argument(
        "--attention-on",
        choices=["from_config", "off", "on"],
        default="from_config",
        help="Override opzionale di attention_on (default: usa il valore del YAML canonico).",
    )
    parser.add_argument(
        "--freeze-encoder",
        choices=["from_config", "true", "false"],
        default="from_config",
        help="Override opzionale di phase2.freeze_encoder (utile per test fine-tuning).",
    )
    parser.add_argument(
        "--phase2-lr",
        type=float,
        default=None,
        help="Override opzionale di phase2.learning_rate (es. 0.0001 per fine-tuning).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/03_autoencoder_sweep"),
        help="Cartella radice di output (crea sottocartelle r050, r100, r150, r200, rall).",
    )
    parser.add_argument(
        "--verbose",
        type=int,
        default=0,
        help="Livello di verbosità di Keras fit() (default: 0).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    raw_yaml = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    config = ConfigLoader(args.config).get_config()

    candidate, refit_epochs, attn_on = _resolve_fixed_spec(
        config=config,
        raw_yaml=raw_yaml,
        phase2_epochs_override=args.phase2_epochs,
    )

    if args.attention_on == "off":
        attn_on = False
    elif args.attention_on == "on":
        attn_on = True

    if args.freeze_encoder == "true":
        config.autoencoder.phase2.freeze_encoder = True
    elif args.freeze_encoder == "false":
        config.autoencoder.phase2.freeze_encoder = False

    if args.phase2_lr is not None:
        config.autoencoder.phase2.learning_rate = float(args.phase2_lr)

    df_real = load_real_internal_dataset(
        data_dir=args.data_dir,
        filename=args.real_file,
        validate=True,
    )
    df_synth = _load_synthetic_dataset(args.data_dir / args.synth_file)

    summary_rows: list[dict[str, Any]] = []
    for ratio in args.synthetic_ratios:
        tag = _ratio_folder_tag(ratio)
        run_dir = args.output_dir / tag
        res = run_autoencoder_fixed_cv(
            df_real=df_real,
            df_synth=df_synth,
            config=config,
            candidate=candidate,
            refit_epochs=refit_epochs,
            attention_on=attn_on,
            synthetic_ratio=ratio,
            source_config_path=args.config,
            verbose=args.verbose,
        )
        save_autoencoder_nested_cv_artifacts(res, run_dir)

        p1_mse_mean = float(
            np.mean([r.phase1_best_val_mse for r in res.outer_fold_results])
        )
        n_synth_mean = float(
            np.mean([r.n_synth_used_outer for r in res.outer_fold_results])
        )
        bin_viol = (
            res.clinical_consistency_raw.n_binary_violations
            if res.clinical_consistency_raw is not None
            else None
        )
        for target in res.targets:
            for metric in SCALAR_METRIC_NAMES:
                oof_ci = res.oof_bootstrap_cis[target][metric]
                fold_ci = res.fold_metric_summaries[target][metric]
                summary_rows.append(
                    {
                        "ratio_tag": tag,
                        "synthetic_ratio": ratio,
                        "mean_n_synth_outer": n_synth_mean,
                        "attention_on": attn_on,
                        "freeze_encoder": bool(
                            config.autoencoder.phase2.freeze_encoder
                        ),
                        "target": target,
                        "metric": metric,
                        "oof_point_estimate": oof_ci.point_estimate,
                        "oof_ci_low": oof_ci.ci_low,
                        "oof_ci_high": oof_ci.ci_high,
                        "fold_mean": fold_ci.point_estimate,
                        "phase1_outer_val_mse_mean": p1_mse_mean,
                        "clinical_binary_violations": bin_viol,
                    }
                )

    summary_df = pd.DataFrame(summary_rows)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    sweep_csv = args.output_dir / "sweep_summary.csv"
    summary_df.to_csv(sweep_csv, index=False)

    print("\n=== Riepilogo Fixed 5-Fold CV ===")
    print(summary_df.to_string(index=False))
    print(f"\nTabella salvata in: {sweep_csv}")


if __name__ == "__main__":
    main()
