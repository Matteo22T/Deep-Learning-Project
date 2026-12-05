"""
Pipeline di Nested Cross-Validation (5-outer x 4-inner) per l'Autoencoder a due fasi.

Protocollo (Strategia A):
- **Fase 1 (Pre-training non supervisionato, MSE):** usa esclusivamente i pazienti
  sintetici privi di leakage (entrambi i genitori Host A e Donor B nel training reale
  del fold corrente), campionati al rapporto `synthetic_ratio` (default `1.0` = 100%).
- **Fase 2 (Classificazione supervisionata, BCE):** usa esclusivamente i pazienti
  reali del fold corrente per addestrare la testa MLP multi-output (`OS_1y`, `PFS_1y`).
- **Ablazione pulita:** `attention_on` (`False` vs `True`) è fissato a livello di run,
  così si confrontano direttamente le due varianti sugli stessi 5 outer fold della baseline.
- **Efficienza negli inner fold:** dentro ogni inner fold la Fase 1 viene addestrata una
  sola volta per ciascun `latent_dim` e l'encoder appreso viene riutilizzato per valutare
  tutte le combinazioni della testa MLP di Fase 2 (taglio 8x sul costo di Fase 1).
- **Zero leakage:** `PerSequenceStandardScaler` è fittato sempre e solo sui pazienti reali
  di training e applicato in `.transform()` sia ai sintetici di Fase 1 sia ai reali di val.
"""

from __future__ import annotations

import itertools
import json
import logging
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import yaml
from tensorflow import keras  # ty: ignore[missing-module-member]

from src.data.loader import get_synthetic_parents
from src.data.splitter import (
    FoldSplit,
    InnerFoldSplit,
    generate_inner_patient_splits,
    generate_patient_folds,
    select_nested_synthetic_quotas,
)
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
from src.preprocessing.aggregator import AggregatedDataset, aggregate_sequences
from src.preprocessing.scaler import PerSequenceStandardScaler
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
    _metric_sort_value,
    _namespace_to_plain,
    predict_probabilities,
)
from src.training.trainer import (
    median_best_epoch,
    train_fixed_epochs,
    train_with_early_stopping,
)
from src.utils.reproducibility import set_global_seed

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class AECandidateSpec:
    """Singola configurazione candidata nello spazio di ricerca dell'Autoencoder."""

    candidate_id: str
    candidate_idx: int
    latent_dim: int
    clf_hidden_units: tuple[int, ...]
    clf_dropout: float
    clf_l2: float

    def to_flat_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "candidate_idx": self.candidate_idx,
            "latent_dim": self.latent_dim,
            "clf_hidden_units": json.dumps(list(self.clf_hidden_units)),
            "clf_dropout": self.clf_dropout,
            "clf_l2": self.clf_l2,
        }


@dataclass
class AEInnerCandidateSummary:
    """Riepilogo in CV interna di un candidato Autoencoder dentro un fold esterno."""

    outer_fold_idx: int
    candidate: AECandidateSpec
    inner_best_epochs: list[int]
    median_epoch: int
    phase1_val_mses: list[float]
    mean_phase1_val_mse: float
    mean_metrics_by_target: dict[str, dict[str, float]]
    macro_metrics: dict[str, float]
    valid_inner_folds_by_target: dict[str, dict[str, int]]


@dataclass
class AEOuterFoldResult:
    """Risultati completi di un fold esterno per l'Autoencoder."""

    outer_fold_idx: int
    selected_candidate: AECandidateSpec
    selected_median_epoch: int
    selected_inner_best_epochs: list[int]
    n_synth_used_outer: int
    phase1_best_epoch: int
    phase1_best_val_mse: float
    phase1_history: dict[str, list[float]]
    phase2_refit_history: dict[str, list[float]]
    val_patient_predictions: dict[str, PatientPredictions]
    val_metrics_by_target: dict[str, dict[str, Any]]
    val_strata_counts: dict[str, int]
    inner_summaries: list[AEInnerCandidateSummary]


@dataclass
class AENestedCVResult:
    """Risultato completo della Nested CV Autoencoder per una modalità di attention e ratio."""

    attention_on: bool
    synthetic_ratio: float | None
    targets: tuple[str, ...]
    candidates: list[AECandidateSpec]
    outer_fold_results: list[AEOuterFoldResult]
    fold_metric_summaries: dict[str, dict[str, ConfidenceInterval]]
    oof_predictions: dict[str, PatientPredictions]
    oof_patient_outer_folds: dict[str, int]
    oof_metrics_by_target: dict[str, dict[str, Any]]
    oof_bootstrap_cis: dict[str, dict[str, ConfidenceInterval]]
    clinical_consistency_raw: ClinicalConsistencyReport | None
    clinical_consistency_exploratory: dict[str, Any] | None
    canonical_candidate: AECandidateSpec
    canonical_median_epoch: int
    canonical_config_dict: dict[str, Any]
    canonical_selection_table: list[dict[str, Any]]


def build_ae_candidate_grid(config: SimpleNamespace) -> list[AECandidateSpec]:
    """Espande `config.autoencoder.search_space` in una lista deterministica di candidati."""
    ae_plain = _namespace_to_plain(config.autoencoder)
    arch = ae_plain["architecture"]
    p2 = ae_plain["phase2"]
    ss = ae_plain.get("search_space") or {}

    latent_dims = list(ss.get("latent_dim", [arch["latent_dim"]]))
    hidden_grid = list(ss.get("clf_hidden_units", [p2["hidden_units"]]))
    dropouts = [float(d) for d in ss.get("clf_dropout", [p2["dropout"]])]
    l2s = [float(v) for v in ss.get("clf_l2", [p2["l2"]])]

    candidates: list[AECandidateSpec] = []
    for idx, (k, hu, drop, l2_val) in enumerate(
        itertools.product(latent_dims, hidden_grid, dropouts, l2s)
    ):
        candidates.append(
            AECandidateSpec(
                candidate_id=f"ae_c{idx:03d}_k{int(k)}",
                candidate_idx=idx,
                latent_dim=int(k),
                clf_hidden_units=tuple(int(u) for u in hu),
                clf_dropout=drop,
                clf_l2=l2_val,
            )
        )
    return candidates


def _ae_complexity_key(cand: AECandidateSpec) -> tuple[int, int, int]:
    """Spareggio deterministico: preferisce `latent_dim` minore e testa MLP più semplice."""
    return (-cand.latent_dim, -int(sum(cand.clf_hidden_units)), -cand.candidate_idx)


def _ae_rank_key(
    macro_metrics: Mapping[str, float],
    cand: AECandidateSpec,
    config: SimpleNamespace,
) -> tuple[Any, ...]:
    primary = str(config.tuning.selection_metric)
    tie_breakers = list(getattr(config.tuning, "tie_breaker_metrics", []))
    metric_order = [primary] + tie_breakers
    scores = tuple(
        _metric_sort_value(m, macro_metrics.get(m, float("nan"))) for m in metric_order
    )
    return scores + _ae_complexity_key(cand)


def _filter_synth_by_ids(
    df_synth: pd.DataFrame, synth_ids: Sequence[str]
) -> pd.DataFrame:
    id_set = set(synth_ids)
    return df_synth.loc[df_synth["patient_id"].astype(str).isin(id_set)].copy()


def _assert_no_synthetic_parent_leakage(
    synth_ids: Sequence[str],
    forbidden_real_ids: set[str],
    context: str,
) -> None:
    """Verifica che nessun paziente sintetico abbia Host A o Donor B nei pazienti esclusi."""
    for sid in synth_ids:
        host_id, donor_id = get_synthetic_parents(str(sid))
        if host_id in forbidden_real_ids or donor_id in forbidden_real_ids:
            raise AssertionError(
                f"Parent leakage rilevato ({context}): {sid} ha genitori "
                f"({host_id}, {donor_id}) sovrapposti al validation set."
            )


def _select_synth_ids_for_fold(
    eligible_synth_ids: Sequence[str],
    n_real_train_patients: int,
    synthetic_ratio: float | None,
    random_state: int,
    quota_integer_tol: float,
) -> tuple[str, ...]:
    """Restituisce tutti i sintetici eleggibili (`ratio=None`) oppure la quota annidata."""
    if synthetic_ratio is None:
        if not eligible_synth_ids:
            raise ValueError(
                "Nessun paziente sintetico eleggibile disponibile per la Fase 1."
            )
        return tuple(eligible_synth_ids)

    ratio_f = float(synthetic_ratio)
    if ratio_f <= 0.0:
        raise ValueError(
            f"synthetic_ratio per la Fase 1 dell'Autoencoder deve essere > 0 (o None), ricevuto {synthetic_ratio!r}."
        )
    quotas = select_nested_synthetic_quotas(
        eligible_synth_ids=eligible_synth_ids,
        n_real_train_patients=n_real_train_patients,
        ratios=[ratio_f],
        random_state=random_state,
        quota_integer_tol=quota_integer_tol,
    )
    return quotas[ratio_f]


def _scale_and_aggregate_ae_split(
    df_real_train: pd.DataFrame,
    df_real_val: pd.DataFrame,
    df_synth_phase1: pd.DataFrame,
    cfg_tokens: SimpleNamespace,
) -> tuple[AggregatedDataset, AggregatedDataset, AggregatedDataset]:
    """Fitta PerSequenceStandardScaler SOLO sui reali di training e trasforma tutti e tre i set."""
    scaler = PerSequenceStandardScaler(cfg_tokens)
    df_real_train_s = scaler.fit_transform(df_real_train)
    df_real_val_s = scaler.transform(df_real_val)
    df_synth_s = scaler.transform(df_synth_phase1)

    agg_real_train = aggregate_sequences(df_real_train_s, config=cfg_tokens)
    agg_real_val = aggregate_sequences(df_real_val_s, config=cfg_tokens)
    agg_synth = aggregate_sequences(df_synth_s, config=cfg_tokens)
    return agg_real_train, agg_real_val, agg_synth


def _build_canonical_ae_config_dict(
    config: SimpleNamespace,
    attention_on: bool,
    synthetic_ratio: float | None,
    canonical_candidate: AECandidateSpec,
    canonical_median_epoch: int,
) -> dict[str, Any]:
    """Crea un dizionario YAML congelato strettamente dai 20 fold interni."""
    cfg_dict = _namespace_to_plain(config)
    cfg_dict["autoencoder"]["architecture"]["attention_on"] = bool(attention_on)
    cfg_dict["autoencoder"]["architecture"]["latent_dim"] = int(
        canonical_candidate.latent_dim
    )
    cfg_dict["autoencoder"]["phase2"]["hidden_units"] = list(
        canonical_candidate.clf_hidden_units
    )
    cfg_dict["autoencoder"]["phase2"]["dropout"] = float(
        canonical_candidate.clf_dropout
    )
    cfg_dict["autoencoder"]["phase2"]["l2"] = float(canonical_candidate.clf_l2)
    cfg_dict["frozen_ae_from_inner_cv"] = {
        "attention_on": bool(attention_on),
        "tuning_synthetic_ratio": synthetic_ratio,
        "candidate_id": canonical_candidate.candidate_id,
        "latent_dim": int(canonical_candidate.latent_dim),
        "clf_hidden_units": list(canonical_candidate.clf_hidden_units),
        "clf_dropout": float(canonical_candidate.clf_dropout),
        "clf_l2": float(canonical_candidate.clf_l2),
        "reference_phase2_median_epoch": int(canonical_median_epoch),
        "note": (
            "Selected strictly from the 5x4 inner-CV evaluations without "
            "using outer validation fold metrics."
        ),
    }
    return cfg_dict


def run_autoencoder_nested_cv(
    df_real: pd.DataFrame,
    df_synth: pd.DataFrame,
    config: SimpleNamespace,
    attention_on: bool,
    synthetic_ratio: float | None = 1.0,
    verbose: int = 0,
) -> AENestedCVResult:
    """Esegue la Nested CV 5x4 dell'Autoencoder (Fase 1 solo sintetici, Fase 2 solo reali).

    Parameters:
        df_real: DataFrame dei pazienti reali etichettati (`real_with_labels.csv`).
        df_synth: DataFrame dei pazienti sintetici (`synthetic_only.csv`).
        config: Configurazione validata da `ConfigLoader` contenente la sezione `autoencoder`.
        attention_on: Modalità di ablazione (`False` = Attention OFF, `True` = Attention ON).
        synthetic_ratio: Quota sintetica per la Fase 1 rispetto ai pazienti reali di training
            (default `1.0` = 100%). Passando `None` usa tutti i sintetici eleggibili del fold.
        verbose: Verbosità di Keras (`0` = silenzioso).
    """
    if not hasattr(config, "autoencoder"):
        raise ValueError("La configurazione non contiene la sezione 'autoencoder'.")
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
    inner_seed_stride = int(getattr(config.tuning, "inner_seed_stride", 100))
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
    candidates = build_ae_candidate_grid(config)

    # Raggruppa i candidati per latent_dim per addestrare la Fase 1 una sola volta per k
    candidates_by_k: dict[int, list[AECandidateSpec]] = {}
    for cand in candidates:
        candidates_by_k.setdefault(cand.latent_dim, []).append(cand)

    outer_folds: list[FoldSplit] = generate_patient_folds(
        df_real, config=config, df_synth=df_synth
    )

    logger.info(
        "Avvio Autoencoder Nested CV (attention_on=%s, synthetic_ratio=%s): "
        "%d outer x %d inner, %d candidati (%d valori di latent_dim)",
        attention_on,
        synthetic_ratio,
        len(outer_folds),
        int(config.tuning.inner_n_splits),
        len(candidates),
        len(candidates_by_k),
    )

    global_inner_metrics: dict[str, dict[str, dict[str, list[float]]]] = {
        c.candidate_id: {t: {m: [] for m in SCALAR_METRIC_NAMES} for t in targets}
        for c in candidates
    }
    global_inner_epochs: dict[str, list[int]] = {c.candidate_id: [] for c in candidates}
    global_inner_p1_mses: dict[str, list[float]] = {
        c.candidate_id: [] for c in candidates
    }
    outer_win_counts: dict[str, int] = {c.candidate_id: 0 for c in candidates}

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

        # Genera gli inner fold passando df_synth: splitter filtra già entrambi i genitori in inner_train
        inner_folds: list[InnerFoldSplit] = generate_inner_patient_splits(
            df_outer_train,
            config=config,
            outer_fold_idx=outer_idx,
            df_synth=df_synth,
        )

        # Accumulatori per ciascun candidato sugli inner fold di questo outer fold
        cand_inner_epochs: dict[str, list[int]] = {
            c.candidate_id: [] for c in candidates
        }
        cand_inner_p1_mses: dict[str, list[float]] = {
            c.candidate_id: [] for c in candidates
        }
        cand_inner_metrics: dict[str, dict[str, list[dict[str, Any]]]] = {
            c.candidate_id: {t: [] for t in targets} for c in candidates
        }

        for inner_fold in inner_folds:
            inner_idx = inner_fold.fold_idx
            inner_train_set = set(inner_fold.train_real_patient_ids)
            inner_val_set = set(inner_fold.val_real_patient_ids)
            assert inner_train_set.isdisjoint(inner_val_set)
            assert inner_train_set.isdisjoint(outer_val_set)
            assert inner_val_set.isdisjoint(outer_val_set)

            inner_quota_seed = (
                base_seed
                + (outer_idx + 1) * inner_seed_stride
                + inner_idx * fold_seed_stride
            )
            inner_synth_ids = _select_synth_ids_for_fold(
                eligible_synth_ids=inner_fold.eligible_synthetic_ids,
                n_real_train_patients=len(inner_fold.train_real_patient_ids),
                synthetic_ratio=synthetic_ratio,
                random_state=inner_quota_seed,
                quota_integer_tol=quota_tol,
            )
            _assert_no_synthetic_parent_leakage(
                inner_synth_ids,
                forbidden_real_ids=inner_val_set | outer_val_set,
                context=f"outer={outer_idx}, inner={inner_idx}",
            )

            df_in_real_train = _filter_by_base_patients(
                df_outer_train, inner_fold.train_real_patient_ids
            )
            df_in_real_val = _filter_by_base_patients(
                df_outer_train, inner_fold.val_real_patient_ids
            )
            df_in_synth = _filter_synth_by_ids(df_synth, inner_synth_ids)

            agg_in_train, agg_in_val, agg_in_synth = _scale_and_aggregate_ae_split(
                df_real_train=df_in_real_train,
                df_real_val=df_in_real_val,
                df_synth_phase1=df_in_synth,
                cfg_tokens=cfg_tokens,
            )
            y_in_train = _extract_target_dict(agg_in_train, targets)
            y_in_val = _extract_target_dict(agg_in_val, targets)
            token_shape = (
                int(agg_in_train.features.shape[1]),
                int(agg_in_train.features.shape[2]),
            )

            # Fase 1 una volta per ciascun latent_dim, poi tutte le teste MLP di Fase 2
            for k_idx, (latent_dim, k_candidates) in enumerate(candidates_by_k.items()):
                p1_seed = (
                    base_seed + outer_idx * 100_000 + inner_idx * 10_000 + k_idx * 1_000
                )
                keras.backend.clear_session()
                bundle = build_autoencoder_phase1(
                    input_shape=token_shape,
                    d_model=int(arch.d_model),
                    latent_dim=int(latent_dim),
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
                    seed=p1_seed,
                )
                p1_res = train_phase1_with_early_stopping(
                    bundle=bundle,
                    agg_synth=agg_in_synth,
                    config=config,
                    seed=p1_seed,
                    verbose=verbose,
                )

                # Se fine-tuning è attivo, salva i pesi dell'encoder post-Fase 1 per ripristinarli tra candidati
                saved_enc_weights = (
                    None if freeze_encoder else bundle.encoder.get_weights()
                )

                for cand in k_candidates:
                    if saved_enc_weights is not None:
                        bundle.encoder.set_weights(saved_enc_weights)

                    p2_seed = (
                        base_seed
                        + outer_idx * 100_000
                        + inner_idx * 10_000
                        + cand.candidate_idx * 100
                        + 50
                    )
                    clf = build_classifier_phase2(
                        encoder=bundle.encoder,
                        targets=targets,
                        hidden_units=cand.clf_hidden_units,
                        activation=str(p2.activation),
                        dropout=cand.clf_dropout,
                        l2=cand.clf_l2,
                        freeze_encoder=freeze_encoder,
                        optimizer=str(p2.optimizer),
                        learning_rate=float(p2.learning_rate),
                        loss_weights=p2_loss_weights,
                        clipnorm=float(p2.clipnorm)
                        if p2.clipnorm is not None
                        else None,
                        seed=p2_seed,
                    )
                    p2_res = train_with_early_stopping(
                        model=clf,
                        x_train=agg_in_train.features,
                        y_train=y_in_train,
                        x_val=agg_in_val.features,
                        y_val=y_in_val,
                        config=p2_trainer_cfg,
                        seed=p2_seed,
                        verbose=verbose,
                    )
                    assert p2_res.best_epoch is not None
                    cand_inner_epochs[cand.candidate_id].append(int(p2_res.best_epoch))
                    cand_inner_p1_mses[cand.candidate_id].append(p1_res.best_val_mse)
                    global_inner_epochs[cand.candidate_id].append(
                        int(p2_res.best_epoch)
                    )
                    global_inner_p1_mses[cand.candidate_id].append(p1_res.best_val_mse)

                    probs_in_val = predict_probabilities(
                        model=p2_res.model,
                        features=agg_in_val.features,
                        targets=targets,
                        batch_size=p2_batch_size,
                    )
                    _, metrics_in_val = _evaluate_predictions_by_target(
                        agg_val=agg_in_val,
                        probs_by_target=probs_in_val,
                        targets=targets,
                        threshold=threshold,
                    )
                    for t in targets:
                        cand_inner_metrics[cand.candidate_id][t].append(
                            metrics_in_val[t]
                        )
                        for m in SCALAR_METRIC_NAMES:
                            global_inner_metrics[cand.candidate_id][t][m].append(
                                float(metrics_in_val[t][m])
                            )

        # Riepilogo CV interna per questo fold esterno
        inner_summaries: list[AEInnerCandidateSummary] = []
        for cand in candidates:
            mean_by_target: dict[str, dict[str, float]] = {}
            valid_counts_by_target: dict[str, dict[str, int]] = {}
            for t in targets:
                mean_by_target[t] = {}
                valid_counts_by_target[t] = {}
                for m in SCALAR_METRIC_NAMES:
                    vals = np.asarray(
                        [
                            float(fm[m])
                            for fm in cand_inner_metrics[cand.candidate_id][t]
                        ],
                        dtype=np.float64,
                    )
                    finite = vals[np.isfinite(vals)]
                    valid_counts_by_target[t][m] = int(finite.size)
                    mean_by_target[t][m] = (
                        float(np.mean(finite)) if finite.size > 0 else float("nan")
                    )

            macro_metrics: dict[str, float] = {}
            for m in SCALAR_METRIC_NAMES:
                t_vals = np.asarray(
                    [mean_by_target[t][m] for t in targets], dtype=np.float64
                )
                finite_t = t_vals[np.isfinite(t_vals)]
                macro_metrics[m] = (
                    float(np.mean(finite_t)) if finite_t.size > 0 else float("nan")
                )

            p1_mses = cand_inner_p1_mses[cand.candidate_id]
            epochs_list = cand_inner_epochs[cand.candidate_id]
            inner_summaries.append(
                AEInnerCandidateSummary(
                    outer_fold_idx=outer_idx,
                    candidate=cand,
                    inner_best_epochs=epochs_list,
                    median_epoch=median_best_epoch(epochs_list),
                    phase1_val_mses=p1_mses,
                    mean_phase1_val_mse=float(np.mean(p1_mses)),
                    mean_metrics_by_target=mean_by_target,
                    macro_metrics=macro_metrics,
                    valid_inner_folds_by_target=valid_counts_by_target,
                )
            )

        primary_metric = str(config.tuning.selection_metric)
        if all(
            not np.isfinite(s.macro_metrics.get(primary_metric, float("nan")))
            for s in inner_summaries
        ):
            raise RuntimeError(
                f"Outer fold {outer_idx}: primary metric {primary_metric!r} NaN per tutti i candidati."
            )

        best_inner = max(
            inner_summaries,
            key=lambda s: _ae_rank_key(s.macro_metrics, s.candidate, config),
        )
        winner = best_inner.candidate
        refit_epochs = best_inner.median_epoch
        outer_win_counts[winner.candidate_id] += 1

        logger.info(
            "Outer fold %d/%d (attention=%s): scelto %s (k=%d, hidden=%s, inner_%s=%.4f, "
            "inner_p1_mse=%.4f, epoca_mediana=%d)",
            outer_idx + 1,
            len(outer_folds),
            attention_on,
            winner.candidate_id,
            winner.latent_dim,
            list(winner.clf_hidden_units),
            primary_metric,
            best_inner.macro_metrics[primary_metric],
            best_inner.mean_phase1_val_mse,
            refit_epochs,
        )

        # REFIT SUL FOLD ESTERNO: Fase 1 sui sintetici del fold esterno, Fase 2 sui 40 reali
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
            context=f"outer_refit={outer_idx}",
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
            latent_dim=int(winner.latent_dim),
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
            hidden_units=winner.clf_hidden_units,
            activation=str(p2.activation),
            dropout=winner.clf_dropout,
            l2=winner.clf_l2,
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

        outer_results.append(
            AEOuterFoldResult(
                outer_fold_idx=outer_idx,
                selected_candidate=winner,
                selected_median_epoch=refit_epochs,
                selected_inner_best_epochs=list(best_inner.inner_best_epochs),
                n_synth_used_outer=len(outer_synth_ids),
                phase1_best_epoch=out_p1_res.best_epoch,
                phase1_best_val_mse=out_p1_res.best_val_mse,
                phase1_history=out_p1_res.history,
                phase2_refit_history=out_p2_res.history,
                val_patient_predictions=val_patient_preds,
                val_metrics_by_target=val_metrics_by_target,
                val_strata_counts=dict(outer_fold.val_strata_counts),
                inner_summaries=inner_summaries,
            )
        )

    keras.backend.clear_session()

    # Aggregazione OOF + CI Student-t + CI Bootstrap (identica alla baseline MLP)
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

    # Coerenza clinica OS_1y vs PFS_1y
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

    # Selezione canonica sui 20 fold interni (da usare poi per lo sweep 25/50/100/200%)
    selection_rows: list[dict[str, Any]] = []
    ranking_pool: list[tuple[tuple[Any, ...], AECandidateSpec, int]] = []
    for cand in candidates:
        per_target_means: dict[str, dict[str, float]] = {}
        for t in targets:
            per_target_means[t] = {}
            for m in SCALAR_METRIC_NAMES:
                arr = np.asarray(
                    global_inner_metrics[cand.candidate_id][t][m], dtype=np.float64
                )
                finite = arr[np.isfinite(arr)]
                per_target_means[t][m] = (
                    float(np.mean(finite)) if finite.size > 0 else float("nan")
                )

        macro_20: dict[str, float] = {}
        for m in SCALAR_METRIC_NAMES:
            t_vals = np.asarray(
                [per_target_means[t][m] for t in targets], dtype=np.float64
            )
            finite_t = t_vals[np.isfinite(t_vals)]
            macro_20[m] = (
                float(np.mean(finite_t)) if finite_t.size > 0 else float("nan")
            )

        cand_median_ep = median_best_epoch(global_inner_epochs[cand.candidate_id])
        rank_key = _ae_rank_key(macro_20, cand, config)
        ranking_pool.append((rank_key, cand, cand_median_ep))

        row = cand.to_flat_dict()
        row["outer_fold_wins"] = outer_win_counts[cand.candidate_id]
        row["n_inner_folds_total"] = len(global_inner_epochs[cand.candidate_id])
        row["median_best_epoch_20_inner"] = cand_median_ep
        row["mean_phase1_val_mse_20_inner"] = float(
            np.mean(global_inner_p1_mses[cand.candidate_id])
        )
        for m in SCALAR_METRIC_NAMES:
            row[f"macro_{m}"] = macro_20[m]
            for t in targets:
                row[f"{t}_{m}"] = per_target_means[t][m]
        selection_rows.append(row)

    _, canonical_cand, canonical_median_epoch = max(
        ranking_pool, key=lambda item: item[0]
    )
    canonical_cfg_dict = _build_canonical_ae_config_dict(
        config=config,
        attention_on=attention_on,
        synthetic_ratio=synthetic_ratio,
        canonical_candidate=canonical_cand,
        canonical_median_epoch=canonical_median_epoch,
    )

    return AENestedCVResult(
        attention_on=bool(attention_on),
        synthetic_ratio=synthetic_ratio,
        targets=targets,
        candidates=candidates,
        outer_fold_results=outer_results,
        fold_metric_summaries=fold_metric_summaries,
        oof_predictions=oof_predictions,
        oof_patient_outer_folds=oof_patient_outer_folds,
        oof_metrics_by_target=oof_metrics_by_target,
        oof_bootstrap_cis=oof_bootstrap_cis,
        clinical_consistency_raw=clinical_raw,
        clinical_consistency_exploratory=clinical_exploratory,
        canonical_candidate=canonical_cand,
        canonical_median_epoch=canonical_median_epoch,
        canonical_config_dict=canonical_cfg_dict,
        canonical_selection_table=selection_rows,
    )


def save_autoencoder_nested_cv_artifacts(
    result: AENestedCVResult, output_dir: str | Path
) -> dict[str, Path]:
    """Esporta tabelle CSV, predizioni OOF, report JSON, history e config canonica."""
    out_root = Path(output_dir)
    tables_dir = out_root / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}

    # 1. Candidati CV interna per outer fold
    inner_rows: list[dict[str, Any]] = []
    for outer_res in result.outer_fold_results:
        for summary in outer_res.inner_summaries:
            row = summary.candidate.to_flat_dict()
            row["outer_fold_idx"] = outer_res.outer_fold_idx
            row["selected_for_outer_fold"] = (
                summary.candidate.candidate_id
                == outer_res.selected_candidate.candidate_id
            )
            row["median_best_epoch"] = summary.median_epoch
            row["mean_phase1_val_mse"] = summary.mean_phase1_val_mse
            row["inner_best_epochs"] = json.dumps(summary.inner_best_epochs)
            for m in SCALAR_METRIC_NAMES:
                row[f"macro_{m}"] = summary.macro_metrics[m]
                for t in result.targets:
                    row[f"{t}_{m}"] = summary.mean_metrics_by_target[t][m]
            inner_rows.append(row)
    inner_csv = tables_dir / "inner_cv_candidates.csv"
    pd.DataFrame(inner_rows).to_csv(inner_csv, index=False)
    paths["inner_cv_candidates"] = inner_csv

    # 2. Tabella selezione canonica sui 20 fold interni
    sel_csv = tables_dir / "canonical_ae_selection.csv"
    pd.DataFrame(result.canonical_selection_table).to_csv(sel_csv, index=False)
    paths["canonical_ae_selection"] = sel_csv

    # 3. Metriche per outer fold + diagnostica Fase 1 (MSE)
    outer_rows: list[dict[str, Any]] = []
    for outer_res in result.outer_fold_results:
        for t in result.targets:
            m_dict = outer_res.val_metrics_by_target[t]
            cm = m_dict["confusion_matrix"]
            row = {
                "outer_fold_idx": outer_res.outer_fold_idx,
                "attention_on": result.attention_on,
                "synthetic_ratio": result.synthetic_ratio,
                "target": t,
                "selected_candidate_id": outer_res.selected_candidate.candidate_id,
                "selected_latent_dim": outer_res.selected_candidate.latent_dim,
                "selected_median_epoch": outer_res.selected_median_epoch,
                "n_synth_used_outer": outer_res.n_synth_used_outer,
                "phase1_best_epoch": outer_res.phase1_best_epoch,
                "phase1_best_val_mse": outer_res.phase1_best_val_mse,
                "n_patients": m_dict["n_patients"],
                "n_positive": m_dict["n_positive"],
                "n_negative": m_dict["n_negative"],
                "tp": cm["tp"],
                "tn": cm["tn"],
                "fp": cm["fp"],
                "fn": cm["fn"],
            }
            for m in SCALAR_METRIC_NAMES:
                row[m] = m_dict[m]
            outer_rows.append(row)
    outer_csv = tables_dir / "outer_fold_metrics.csv"
    pd.DataFrame(outer_rows).to_csv(outer_csv, index=False)
    paths["outer_fold_metrics"] = outer_csv

    # 4. Tabella riepilogativa (stesse colonne della baseline MLP)
    summary_rows: list[dict[str, Any]] = []
    for t in result.targets:
        for m in SCALAR_METRIC_NAMES:
            fold_ci = result.fold_metric_summaries[t][m]
            oof_ci = result.oof_bootstrap_cis[t][m]
            summary_rows.append(
                {
                    "target": t,
                    "metric": m,
                    "fold_mean": fold_ci.point_estimate,
                    "fold_student_t_ci_low": fold_ci.ci_low,
                    "fold_student_t_ci_high": fold_ci.ci_high,
                    "fold_n_valid": fold_ci.n_valid,
                    "fold_n_invalid": fold_ci.n_invalid,
                    "oof_point_estimate": oof_ci.point_estimate,
                    "oof_bootstrap_ci_low": oof_ci.ci_low,
                    "oof_bootstrap_ci_high": oof_ci.ci_high,
                    "oof_bootstrap_n_valid": oof_ci.n_valid,
                    "oof_bootstrap_n_invalid": oof_ci.n_invalid,
                }
            )
    summary_csv = tables_dir / "summary_metrics.csv"
    pd.DataFrame(summary_rows).to_csv(summary_csv, index=False)
    paths["summary_metrics_csv"] = summary_csv

    # 5. Predizioni OOF per paziente unico
    first_oof = result.oof_predictions[result.targets[0]]
    oof_rows: list[dict[str, Any]] = []
    for i, pid in enumerate(first_oof.base_patient_ids):
        row = {
            "base_patient_id": pid,
            "outer_fold_idx": result.oof_patient_outer_folds[pid],
            "timepoint_count": first_oof.timepoint_counts[i],
            "source_patient_ids": "|".join(first_oof.source_patient_ids[i]),
        }
        for t in result.targets:
            t_oof = result.oof_predictions[t]
            row[f"y_true_{t}"] = int(t_oof.y_true[i])
            row[f"y_prob_{t}"] = float(t_oof.y_prob[i])
        oof_rows.append(row)
    oof_csv = tables_dir / "oof_predictions.csv"
    pd.DataFrame(oof_rows).to_csv(oof_csv, index=False)
    paths["oof_predictions"] = oof_csv

    # 6. Report JSON strutturato
    json_payload = {
        "attention_on": result.attention_on,
        "synthetic_ratio": result.synthetic_ratio,
        "targets": list(result.targets),
        "phase1_outer_val_mse_mean": float(
            np.mean([r.phase1_best_val_mse for r in result.outer_fold_results])
        ),
        "oof_metrics_by_target": result.oof_metrics_by_target,
        "fold_metric_summaries": {
            t: {m: asdict(ci) for m, ci in m_map.items()}
            for t, m_map in result.fold_metric_summaries.items()
        },
        "oof_bootstrap_cis": {
            t: {m: asdict(ci) for m, ci in m_map.items()}
            for t, m_map in result.oof_bootstrap_cis.items()
        },
        "clinical_consistency_raw": (
            asdict(result.clinical_consistency_raw)
            if result.clinical_consistency_raw is not None
            else None
        ),
        "clinical_consistency_exploratory": result.clinical_consistency_exploratory,
        "canonical_selection": {
            "candidate_id": result.canonical_candidate.candidate_id,
            "latent_dim": result.canonical_candidate.latent_dim,
            "clf_hidden_units": list(result.canonical_candidate.clf_hidden_units),
            "clf_dropout": result.canonical_candidate.clf_dropout,
            "clf_l2": result.canonical_candidate.clf_l2,
            "reference_phase2_median_epoch": result.canonical_median_epoch,
        },
    }
    summary_json = tables_dir / "summary_report.json"
    summary_json.write_text(json.dumps(json_payload, indent=2), encoding="utf-8")
    paths["summary_report_json"] = summary_json

    # 7. Cronologie Fase 1 + Fase 2
    histories_payload = {
        f"outer_fold_{r.outer_fold_idx}": {
            "selected_candidate_id": r.selected_candidate.candidate_id,
            "selected_latent_dim": r.selected_candidate.latent_dim,
            "selected_median_epoch": r.selected_median_epoch,
            "n_synth_used_outer": r.n_synth_used_outer,
            "phase1_best_epoch": r.phase1_best_epoch,
            "phase1_best_val_mse": r.phase1_best_val_mse,
            "phase1_history": r.phase1_history,
            "phase2_refit_history": r.phase2_refit_history,
        }
        for r in result.outer_fold_results
    }
    histories_json = tables_dir / "training_histories.json"
    histories_json.write_text(json.dumps(histories_payload, indent=2), encoding="utf-8")
    paths["training_histories"] = histories_json

    # 8. Config YAML canonica congelata (pronta per lo sweep 25/50/100/200%)
    cfg_yaml = tables_dir / "canonical_ae_config.yaml"
    cfg_yaml.write_text(
        yaml.safe_dump(result.canonical_config_dict, sort_keys=False),
        encoding="utf-8",
    )
    paths["canonical_ae_config"] = cfg_yaml

    return paths
