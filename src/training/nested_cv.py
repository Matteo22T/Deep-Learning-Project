"""
Pipeline di Nested Cross-Validation (Nested CV) a livello paziente sui soli dati reali.

La Nested CV serve a ottenere una stima affidabile della capacità di generalizzazione
del modello mentre si cercano gli iperparametri, evitando di usare gli stessi dati sia
per la selezione del modello sia per la sua valutazione finale.

La procedura usa due cicli annidati:
- Ciclo esterno (5 fold): stima le prestazioni su pazienti mai usati per scegliere gli
  iperparametri (es. 40 pazienti di training esterno e 10 di validazione esterna).
- Ciclo interno (4 fold): usa solo il training esterno per confrontare i candidati,
  scegliere gli iperparametri e ricavare il numero di epoche tramite early stopping
  (es. 30 pazienti di training interno e 10 di validazione interna).

Tutti gli split sono eseguiti a livello di paziente unico, così diversi timepoint dello
stesso paziente non finiscono mai sia in training sia in validazione (zero leakage).
In ogni fold interno e in ogni refit esterno lo scaler per sequenza viene fittato solo
sui pazienti di training prima dell'aggregazione.

Le metriche calcolate e salvate sono unicamente quelle definite in `SCALAR_METRIC_NAMES`:
`roc_auc`, `f1` e `accuracy`.
"""

from __future__ import annotations

import copy
import itertools
import json
import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import roc_auc_score
from tensorflow import keras  # ty: ignore[missing-module-member]

from src.data.loader import extract_real_patient_id, validate_dataframe_integrity
from src.data.splitter import (
    FoldSplit,
    InnerFoldSplit,
    generate_inner_patient_splits,
    generate_patient_folds,
)
from src.evaluation.bootstrap_ci import (
    ConfidenceInterval,
    compute_patient_bootstrap_ci,
)
from src.evaluation.metrics import (
    SCALAR_METRIC_NAMES,
    ClinicalConsistencyReport,
    PatientPredictions,
    aggregate_predictions_to_patient_level,
    apply_exploratory_consistency_correction,
    check_clinical_consistency,
    compute_binary_metrics,
    summarize_fold_metrics,
)
from src.models.model import (
    build_model,
    check_input_compatibility,
    get_model_params,
)
from src.preprocessing.aggregator import AggregatedDataset, aggregate_sequences
from src.preprocessing.scaler import PerSequenceStandardScaler
from src.training.trainer import (
    get_training_params,
    median_best_epoch,
    train_fixed_epochs,
    train_with_early_stopping,
)
from src.utils.reproducibility import set_global_seed

logger = logging.getLogger(__name__)

_ALLOWED_OVERRIDE_KEYS = frozenset(
    {
        "architecture",
        "hidden_units",
        "activation",
        "dropout",
        "l2",
        "optimizer",
        "learning_rate",
        "loss_weights",
    }
)
# Tutte le metriche attive (roc_auc, f1, accuracy) vanno massimizzate
_LOWER_IS_BETTER_METRICS: frozenset[str] = frozenset()


@dataclass(frozen=True)
class CandidateSpec:
    """Una singola configurazione candidata nello spazio di ricerca della CV interna.

    Esempio:
        CandidateSpec(
            candidate_id="c000_mean",
            candidate_idx=0,
            aggregation_strategy="mean",
            model_overrides={
                "hidden_units": [64, 32],
                "dropout": 0.2,
                "l2": 0.001,
                "learning_rate": 0.0005,
            },
        )
    """

    candidate_id: str
    candidate_idx: int
    aggregation_strategy: str
    model_overrides: dict[str, Any]

    def to_flat_dict(self) -> dict[str, Any]:
        """Converte il candidato in un dizionario piatto per esportazione CSV/YAML."""
        flat: dict[str, Any] = {
            "candidate_id": self.candidate_id,
            "candidate_idx": self.candidate_idx,
            "aggregation_strategy": self.aggregation_strategy,
        }
        for key, val in sorted(self.model_overrides.items()):
            flat[f"override_{key}"] = (
                json.dumps(val) if isinstance(val, (list, dict)) else val
            )
        return flat


@dataclass
class InnerCandidateSummary:
    """Prestazioni aggregate in CV interna di un candidato dentro un fold esterno.

    Attributes:
        outer_fold_idx: Indice del fold esterno (base 0).
        candidate: Configurazione candidata valutata.
        inner_best_epochs: Lista delle migliori epoche dai singoli fold interni.
        median_epoch: Mediana delle migliori epoche, usata per il refit sul fold esterno.
        mean_metrics_by_target: Dizionario target -> medie delle metriche sui fold interni.
        macro_metrics: Dizionario metrica -> media macro tra i target.
        valid_inner_folds_by_target: Conteggio dei fold interni validi (finiti) per target e metrica.
    """

    outer_fold_idx: int
    candidate: CandidateSpec
    inner_best_epochs: list[int]
    median_epoch: int
    mean_metrics_by_target: dict[str, dict[str, float]]
    macro_metrics: dict[str, float]
    valid_inner_folds_by_target: dict[str, dict[str, int]]


@dataclass
class OuterFoldResult:
    """Risultati completi della valutazione di un fold esterno.

    Attributes:
        outer_fold_idx: Indice del fold esterno (base 0).
        selected_candidate: Candidato vincente scelto tramite la CV interna.
        selected_median_epoch: Epoca mediana usata per il refit del modello.
        selected_inner_best_epochs: Migliori epoche nei fold interni del candidato scelto.
        refit_history: Cronologia delle loss durante il refit sul training esterno.
        val_patient_predictions: Predizioni aggregate per paziente unico sulla validazione esterna.
        val_metrics_by_target: Metriche calcolate sulla validazione esterna per target.
        val_strata_counts: Conteggio degli strati clinici nella validazione esterna.
        inner_summaries: Riepiloghi della CV interna per tutti i candidati valutati.
    """

    outer_fold_idx: int
    selected_candidate: CandidateSpec
    selected_median_epoch: int
    selected_inner_best_epochs: list[int]
    refit_history: dict[str, list[float]]
    val_patient_predictions: dict[str, PatientPredictions]
    val_metrics_by_target: dict[str, dict[str, Any]]
    val_strata_counts: dict[str, int]
    inner_summaries: list[InnerCandidateSummary]


@dataclass
class NestedCVResult:
    """Risultato completo dell'esperimento Nested CV sui soli dati reali."""

    targets: tuple[str, ...]
    candidates: list[CandidateSpec]
    outer_fold_results: list[OuterFoldResult]
    fold_metric_summaries: dict[str, dict[str, ConfidenceInterval]]
    oof_predictions: dict[str, PatientPredictions]
    oof_patient_outer_folds: dict[str, int]
    oof_metrics_by_target: dict[str, dict[str, Any]]
    oof_bootstrap_cis: dict[str, dict[str, ConfidenceInterval]]
    clinical_consistency_raw: ClinicalConsistencyReport | None
    clinical_consistency_exploratory: dict[str, Any] | None
    canonical_m6_candidate: CandidateSpec
    canonical_m6_median_epoch: int
    canonical_m6_config_dict: dict[str, Any]
    canonical_m6_selection_table: list[dict[str, Any]]


def _namespace_to_plain(value: Any) -> Any:
    """Converte ricorsivamente oggetti SimpleNamespace in tipi primitivi serializzabili in YAML."""
    if isinstance(value, SimpleNamespace):
        return {k: _namespace_to_plain(v) for k, v in vars(value).items()}
    if isinstance(value, dict):
        return {str(k): _namespace_to_plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_namespace_to_plain(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def _config_with_strategy(config: SimpleNamespace, strategy: str) -> SimpleNamespace:
    """Restituisce una copia profonda di `config` con la strategia di aggregazione aggiornata."""
    cfg_copy = copy.deepcopy(config)
    cfg_copy.preprocessing.aggregation.strategy = strategy
    return cfg_copy


def _filter_by_base_patients(
    df: pd.DataFrame, base_patient_ids: Sequence[str]
) -> pd.DataFrame:
    """Filtra il DataFrame mantenendo solo le righe appartenenti ai pazienti base indicati."""
    base_ids = df["patient_id"].astype(str).apply(extract_real_patient_id)
    return df.loc[base_ids.isin(set(base_patient_ids))].copy()


def _extract_target_dict(
    agg: AggregatedDataset, targets: Sequence[str]
) -> dict[str, np.ndarray]:
    """Estrae le etichette OS_1y e PFS_1y da AggregatedDataset in un dizionario di array float32."""
    mapping = {"OS_1y": agg.os_1y, "PFS_1y": agg.pfs_1y}
    labels: dict[str, np.ndarray] = {}
    for target in targets:
        arr = mapping.get(target)
        if arr is None:
            raise ValueError(
                f"Target {target!r} labels are missing from AggregatedDataset."
            )
        labels[target] = arr.astype(np.float32, copy=False)
    return labels


def load_real_internal_dataset(
    data_dir: str | Path,
    filename: str = "real_with_labels.csv",
    validate: bool = True,
) -> pd.DataFrame:
    """Carica SOLO la coorte reale interna etichettata, escludendo file sintetici o esterni."""
    csv_path = Path(data_dir) / filename
    if not csv_path.exists() or not csv_path.is_file():
        raise FileNotFoundError(f"Real internal dataset not found: {csv_path}")

    df_real = pd.read_csv(csv_path)

    # Controllo anti-leakage: rifiuta eventuali ID sintetici finiti per errore nel file reale
    if df_real["patient_id"].astype(str).str.contains("__", regex=False).any():
        raise ValueError(
            f"Synthetic patient IDs detected in {csv_path}; real-only pipeline aborted."
        )

    if validate:
        validate_dataframe_integrity(
            df_real,
            dataset_name=filename,
            expected_rows=len(df_real),
            has_labels=True,
        )

    return df_real


def build_candidate_grid(config: SimpleNamespace) -> list[CandidateSpec]:
    """Espande `config.tuning.search_space` in una lista ordinata e deterministica di candidati.

    Scorre sempre `aggregation_strategies` (es. `["mean", "concat"]`) e calcola il prodotto
    cartesiano deterministico di eventuali chiavi aggiuntive (`hidden_units`, `dropout`, `l2`, ecc.).
    """
    search_space_plain = _namespace_to_plain(config.tuning.search_space)
    agg_strategies: list[str] = list(search_space_plain["aggregation_strategies"])

    extra_keys = sorted(k for k in search_space_plain if k != "aggregation_strategies")
    unknown_keys = set(extra_keys) - _ALLOWED_OVERRIDE_KEYS
    if unknown_keys:
        raise ValueError(
            f"Unsupported keys in config.tuning.search_space: {sorted(unknown_keys)}. "
            f"Allowed override keys: {sorted(_ALLOWED_OVERRIDE_KEYS)}."
        )

    grid_axes: list[tuple[str, list[Any]]] = []
    for key in extra_keys:
        values = search_space_plain[key]
        if not isinstance(values, list) or len(values) == 0:
            raise ValueError(
                f"config.tuning.search_space.{key} must be a non-empty list, got {values!r}."
            )
        grid_axes.append((key, values))

    candidates: list[CandidateSpec] = []
    idx = 0
    for strategy in agg_strategies:
        if not grid_axes:
            candidates.append(
                CandidateSpec(
                    candidate_id=f"c{idx:03d}_{strategy}",
                    candidate_idx=idx,
                    aggregation_strategy=strategy,
                    model_overrides={},
                )
            )
            idx += 1
        else:
            axis_names = [name for name, _ in grid_axes]
            axis_lists = [vals for _, vals in grid_axes]
            for combo in itertools.product(*axis_lists):
                overrides = {
                    name: copy.deepcopy(val) for name, val in zip(axis_names, combo)
                }
                candidates.append(
                    CandidateSpec(
                        candidate_id=f"c{idx:03d}_{strategy}",
                        candidate_idx=idx,
                        aggregation_strategy=strategy,
                        model_overrides=overrides,
                    )
                )
                idx += 1

    return candidates


def predict_probabilities(
    model: keras.Model,
    features: np.ndarray,
    targets: Sequence[str],
    batch_size: int = 16,
) -> dict[str, np.ndarray]:
    """Esegue l'inferenza del modello e restituisce probabilità pulite in [0, 1] per ogni target."""
    x = np.asarray(features, dtype=np.float32)
    check_input_compatibility(model, x)

    raw_preds = model.predict(x, batch_size=batch_size, verbose=0)
    target_list = list(targets)

    if isinstance(raw_preds, Mapping):
        by_target = {t: np.asarray(raw_preds[t], dtype=np.float64) for t in target_list}
    elif isinstance(raw_preds, (list, tuple)):
        if len(raw_preds) != len(model.output_names):
            raise ValueError(
                f"Expected {len(model.output_names)} model outputs, got {len(raw_preds)}."
            )
        output_map = dict(zip(model.output_names, raw_preds))
        by_target = {
            t: np.asarray(output_map[t], dtype=np.float64) for t in target_list
        }
    else:
        if len(target_list) != 1:
            raise ValueError(
                f"Received a single prediction array for multiple targets {target_list}."
            )
        by_target = {target_list[0]: np.asarray(raw_preds, dtype=np.float64)}

    cleaned: dict[str, np.ndarray] = {}
    for target, arr in by_target.items():
        flat = arr.reshape(-1)
        if flat.shape[0] != x.shape[0]:
            raise ValueError(
                f"Prediction length mismatch for {target!r}: "
                f"expected {x.shape[0]}, got {flat.shape[0]}."
            )
        if not np.isfinite(flat).all():
            raise ValueError(
                f"Non-finite predicted probabilities for target {target!r}."
            )
        if np.any((flat < -1e-6) | (flat > 1.0 + 1e-6)):
            raise ValueError(
                f"Predicted probabilities for {target!r} fall outside [0, 1]."
            )
        cleaned[target] = np.clip(flat, 0.0, 1.0)

    return cleaned


def _metric_sort_value(metric_name: str, value: float) -> float:
    """Converte il valore della metrica in punteggio crescente (NaN finisce sempre in fondo)."""
    if not np.isfinite(value):
        return float("-inf")
    return -float(value) if metric_name in _LOWER_IS_BETTER_METRICS else float(value)


def _candidate_complexity_key(
    candidate: CandidateSpec, config: SimpleNamespace
) -> tuple[int, int, int]:
    """Spareggio deterministico che preferisce rappresentazioni e modelli più semplici.

    Preferisce `mean` rispetto a `concat` e un numero minore di neuroni nascosti totali.
    """
    params = get_model_params(config, candidate.model_overrides)
    strategy_rank = 0 if candidate.aggregation_strategy == "mean" else 1
    hidden_units = params.get("hidden_units") or []
    total_units = int(sum(hidden_units))
    # Segno negativo perché si ordina in senso decrescente -> vince la complessità minore
    return (-strategy_rank, -total_units, -candidate.candidate_idx)


def _rank_key_for_metrics(
    macro_metrics: Mapping[str, float],
    candidate: CandidateSpec,
    config: SimpleNamespace,
) -> tuple[Any, ...]:
    """Costruisce la chiave di ordinamento usando metrica primaria, tie-breaker e complessità."""
    primary = str(config.tuning.selection_metric)
    tie_breakers = list(getattr(config.tuning, "tie_breaker_metrics", []))
    metric_order = [primary] + tie_breakers

    metric_scores = tuple(
        _metric_sort_value(m, macro_metrics.get(m, float("nan"))) for m in metric_order
    )
    return metric_scores + _candidate_complexity_key(candidate, config)


def _make_fast_metric_fn(
    metric_name: str, threshold: float
) -> Callable[[np.ndarray, np.ndarray], float]:
    """Restituisce una funzione veloce per una singola metrica (roc_auc, f1 o accuracy).

    È coerente con `src.evaluation.metrics.compute_binary_metrics` ed è usata
    nei 2.000 ricampionamenti del bootstrap per evitare calcoli superflui.
    """

    def _fn(yt: np.ndarray, yp: np.ndarray) -> float:
        if metric_name == "roc_auc":
            n_pos = int(np.sum(yt == 1))
            n_neg = int(np.sum(yt == 0))
            return (
                float("nan")
                if (n_pos == 0 or n_neg == 0)
                else float(roc_auc_score(yt, yp))
            )

        y_pred = (yp >= threshold).astype(np.int64)
        tp = int(np.sum((yt == 1) & (y_pred == 1)))
        tn = int(np.sum((yt == 0) & (y_pred == 0)))
        fp = int(np.sum((yt == 0) & (y_pred == 1)))
        fn = int(np.sum((yt == 1) & (y_pred == 0)))

        if metric_name == "accuracy":
            return float((tp + tn) / yt.size)
        if metric_name == "f1":
            denom = 2 * tp + fp + fn
            return float("nan") if denom == 0 else float((2 * tp) / denom)
        raise ValueError(f"Unsupported metric_name: {metric_name!r}")

    return _fn


def _scale_and_aggregate_pair(
    df_train: pd.DataFrame,
    df_val: pd.DataFrame,
    cfg_strategy: SimpleNamespace,
) -> tuple[AggregatedDataset, AggregatedDataset]:
    """Fitta PerSequenceStandardScaler solo sul training, trasforma entrambi e poi aggrega."""
    scaler = PerSequenceStandardScaler(cfg_strategy)
    df_train_scaled = scaler.fit_transform(df_train)
    df_val_scaled = scaler.transform(df_val)
    agg_train = aggregate_sequences(df_train_scaled, config=cfg_strategy)
    agg_val = aggregate_sequences(df_val_scaled, config=cfg_strategy)
    return agg_train, agg_val


def _evaluate_predictions_by_target(
    agg_val: AggregatedDataset,
    probs_by_target: Mapping[str, np.ndarray],
    targets: Sequence[str],
    threshold: float,
) -> tuple[dict[str, PatientPredictions], dict[str, dict[str, Any]]]:
    """Aggrega le probabilità a livello paziente unico e calcola AUC, F1 e Accuracy."""
    labels_by_target = _extract_target_dict(agg_val, targets)
    patient_preds: dict[str, PatientPredictions] = {}
    metrics_by_target: dict[str, dict[str, Any]] = {}

    for target in targets:
        pp = aggregate_predictions_to_patient_level(
            patient_ids=agg_val.patient_ids,
            base_patient_ids=agg_val.base_patient_ids,
            y_true=labels_by_target[target].astype(np.int64),
            y_prob=probs_by_target[target],
        )
        patient_preds[target] = pp
        metrics_by_target[target] = compute_binary_metrics(
            y_true=pp.y_true,
            y_prob=pp.y_prob,
            threshold=threshold,
        )

    return patient_preds, metrics_by_target


def _build_canonical_config_dict(
    config: SimpleNamespace,
    canonical_candidate: CandidateSpec,
    canonical_median_epoch: int,
) -> dict[str, Any]:
    """Crea un dizionario YAML congelato strettamente dai risultati della CV interna."""
    cfg_dict = _namespace_to_plain(config)
    cfg_dict["preprocessing"]["aggregation"]["strategy"] = (
        canonical_candidate.aggregation_strategy
    )

    model_keys = {"architecture", "hidden_units", "activation", "dropout", "l2"}
    compile_keys = {"optimizer", "learning_rate", "loss_weights"}
    for key, val in canonical_candidate.model_overrides.items():
        if key in model_keys:
            cfg_dict["model"][key] = copy.deepcopy(val)
        elif key in compile_keys:
            cfg_dict["training"][key] = copy.deepcopy(val)

    cfg_dict["frozen_from_inner_cv"] = {
        "candidate_id": canonical_candidate.candidate_id,
        "aggregation_strategy": canonical_candidate.aggregation_strategy,
        "model_overrides": copy.deepcopy(canonical_candidate.model_overrides),
        "reference_real_only_median_epoch": int(canonical_median_epoch),
        "note": (
            "Selected strictly from the 5x4 inner-CV evaluations without "
            "using outer validation fold metrics."
        ),
    }
    return cfg_dict


def run_nested_cv(
    df_real: pd.DataFrame,
    config: SimpleNamespace,
    verbose: int = 0,
) -> NestedCVResult:
    """Esegue la Nested CV 5-outer x 4-inner a livello paziente sui soli dati reali.

    Garanzie metodologiche:
    - I fold di validazione esterna non sono mai toccati durante selezione candidati,
      early stopping o fit dello scaler.
    - Ogni fold interno e ogni refit esterno fitta un nuovo `PerSequenceStandardScaler`
      solo sui propri pazienti di training prima di `aggregate_sequences`.
    - Le predizioni sono aggregate a paziente unico prima di calcolare metriche e bootstrap.
    - Le predizioni originali di OS_1y e PFS_1y non vengono mai sovrascritte.
    - La configurazione canonica viene congelata solo sui 20 fold interni.
    """
    base_seed = int(config.experiment.random_seed)
    set_global_seed(base_seed)

    targets = tuple(str(t) for t in config.experiment.targets)
    threshold = float(config.evaluation.decision_threshold)
    confidence_level = float(config.evaluation.confidence_level)
    n_resamples = int(config.evaluation.bootstrap_resamples)
    bootstrap_stratified = bool(config.evaluation.bootstrap_stratified)
    batch_size = int(get_training_params(config)["batch_size"])

    # Controllo anti-leakage sul DataFrame in ingresso
    if df_real["patient_id"].astype(str).str.contains("__", regex=False).any():
        raise ValueError(
            "Synthetic samples must not enter the real-only Nested CV pipeline."
        )

    candidates = build_candidate_grid(config)
    outer_folds: list[FoldSplit] = generate_patient_folds(
        df_real, config=config, df_synth=None
    )

    logger.info(
        "Avvio Nested CV soli dati reali: %d fold esterni x %d fold interni, %d candidati, target=%s",
        len(outer_folds),
        int(config.tuning.inner_n_splits),
        len(candidates),
        list(targets),
    )

    # Tiene traccia di tutti i 5x4 = 20 fold interni per ogni candidato
    global_inner_metrics: dict[str, dict[str, dict[str, list[float]]]] = {
        c.candidate_id: {t: {m: [] for m in SCALAR_METRIC_NAMES} for t in targets}
        for c in candidates
    }
    global_inner_epochs: dict[str, list[int]] = {c.candidate_id: [] for c in candidates}
    outer_win_counts: dict[str, int] = {c.candidate_id: 0 for c in candidates}

    outer_results: list[OuterFoldResult] = []
    oof_patient_outer_folds: dict[str, int] = {}

    for outer_fold in outer_folds:
        outer_idx = outer_fold.fold_idx
        outer_train_set = set(outer_fold.train_real_patient_ids)
        outer_val_set = set(outer_fold.val_real_patient_ids)
        assert outer_train_set.isdisjoint(outer_val_set), (
            f"Leakage detected: outer fold {outer_idx} train and val overlap."
        )

        df_outer_train = _filter_by_base_patients(
            df_real, outer_fold.train_real_patient_ids
        )
        df_outer_val = _filter_by_base_patients(
            df_real, outer_fold.val_real_patient_ids
        )

        inner_folds: list[InnerFoldSplit] = generate_inner_patient_splits(
            df_outer_train, config=config, outer_fold_idx=outer_idx
        )

        # Precalcola scaling + aggregazione dei fold interni una volta per strategia,
        # fittando sempre lo scaler solo sui pazienti di training interno
        inner_data_cache: dict[
            tuple[str, int], tuple[AggregatedDataset, AggregatedDataset]
        ] = {}
        unique_strategies = sorted({c.aggregation_strategy for c in candidates})
        for strategy in unique_strategies:
            cfg_strat = _config_with_strategy(config, strategy)
            for inner_fold in inner_folds:
                inner_train_set = set(inner_fold.train_real_patient_ids)
                inner_val_set = set(inner_fold.val_real_patient_ids)
                assert inner_train_set.isdisjoint(inner_val_set)
                assert inner_train_set.isdisjoint(outer_val_set)
                assert inner_val_set.isdisjoint(outer_val_set)

                df_in_train = _filter_by_base_patients(
                    df_outer_train, inner_fold.train_real_patient_ids
                )
                df_in_val = _filter_by_base_patients(
                    df_outer_train, inner_fold.val_real_patient_ids
                )
                inner_data_cache[(strategy, inner_fold.fold_idx)] = (
                    _scale_and_aggregate_pair(df_in_train, df_in_val, cfg_strat)
                )

        # FASE 1: Valutazione dei candidati nella CV interna a 4 fold
        inner_summaries: list[InnerCandidateSummary] = []
        for cand in candidates:
            fold_epochs: list[int] = []
            fold_metrics_by_target: dict[str, list[dict[str, Any]]] = {
                t: [] for t in targets
            }

            for inner_fold in inner_folds:
                agg_in_train, agg_in_val = inner_data_cache[
                    (cand.aggregation_strategy, inner_fold.fold_idx)
                ]
                y_in_train = _extract_target_dict(agg_in_train, targets)
                y_in_val = _extract_target_dict(agg_in_val, targets)

                run_seed = (
                    base_seed
                    + outer_idx * 10_000
                    + cand.candidate_idx * 100
                    + inner_fold.fold_idx
                )
                keras.backend.clear_session()
                model = build_model(
                    config=config,
                    input_shape=agg_in_train.features.shape[1:],
                    seed=run_seed,
                    overrides=cand.model_overrides or None,
                )
                train_res = train_with_early_stopping(
                    model=model,
                    x_train=agg_in_train.features,
                    y_train=y_in_train,
                    x_val=agg_in_val.features,
                    y_val=y_in_val,
                    config=config,
                    seed=run_seed,
                    verbose=verbose,
                )
                assert train_res.best_epoch is not None
                fold_epochs.append(int(train_res.best_epoch))

                probs_in_val = predict_probabilities(
                    model=train_res.model,
                    features=agg_in_val.features,
                    targets=targets,
                    batch_size=batch_size,
                )
                _, metrics_in_val = _evaluate_predictions_by_target(
                    agg_val=agg_in_val,
                    probs_by_target=probs_in_val,
                    targets=targets,
                    threshold=threshold,
                )
                for t in targets:
                    fold_metrics_by_target[t].append(metrics_in_val[t])
                    for m in SCALAR_METRIC_NAMES:
                        global_inner_metrics[cand.candidate_id][t][m].append(
                            float(metrics_in_val[t][m])
                        )

                global_inner_epochs[cand.candidate_id].append(int(train_res.best_epoch))

            # Aggrega le metriche del candidato sui 4 fold interni
            mean_by_target: dict[str, dict[str, float]] = {}
            valid_counts_by_target: dict[str, dict[str, int]] = {}
            for t in targets:
                mean_by_target[t] = {}
                valid_counts_by_target[t] = {}
                for m in SCALAR_METRIC_NAMES:
                    vals = np.asarray(
                        [float(fm[m]) for fm in fold_metrics_by_target[t]],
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

            inner_summaries.append(
                InnerCandidateSummary(
                    outer_fold_idx=outer_idx,
                    candidate=cand,
                    inner_best_epochs=fold_epochs,
                    median_epoch=median_best_epoch(fold_epochs),
                    mean_metrics_by_target=mean_by_target,
                    macro_metrics=macro_metrics,
                    valid_inner_folds_by_target=valid_counts_by_target,
                )
            )

        # Selezione del candidato vincente esclusivamente sui riepiloghi della CV interna
        primary_metric = str(config.tuning.selection_metric)
        if all(
            not np.isfinite(s.macro_metrics.get(primary_metric, float("nan")))
            for s in inner_summaries
        ):
            raise RuntimeError(
                f"Outer fold {outer_idx}: primary selection metric {primary_metric!r} "
                "was undefined (NaN) for all candidates across inner folds."
            )

        best_inner = max(
            inner_summaries,
            key=lambda s: _rank_key_for_metrics(s.macro_metrics, s.candidate, config),
        )
        winner = best_inner.candidate
        refit_epochs = best_inner.median_epoch
        outer_win_counts[winner.candidate_id] += 1

        logger.info(
            "Fold esterno %d/%d: scelto %s (strategia=%s, inner_%s=%.4f, epoca_mediana=%d)",
            outer_idx + 1,
            len(outer_folds),
            winner.candidate_id,
            winner.aggregation_strategy,
            primary_metric,
            best_inner.macro_metrics[primary_metric],
            refit_epochs,
        )

        # FASE 2: Refit sul fold esterno su TUTTI i 40 pazienti di training per `median_best_epoch`
        cfg_winner = _config_with_strategy(config, winner.aggregation_strategy)
        agg_out_train, agg_out_val = _scale_and_aggregate_pair(
            df_outer_train, df_outer_val, cfg_winner
        )
        y_out_train = _extract_target_dict(agg_out_train, targets)

        refit_seed = base_seed + 500_000 + outer_idx * 1000
        keras.backend.clear_session()
        refit_model = build_model(
            config=config,
            input_shape=agg_out_train.features.shape[1:],
            seed=refit_seed,
            overrides=winner.model_overrides or None,
        )
        refit_res = train_fixed_epochs(
            model=refit_model,
            x_train=agg_out_train.features,
            y_train=y_out_train,
            n_epochs=refit_epochs,
            config=config,
            seed=refit_seed,
            verbose=verbose,
        )

        # FASE 3: Valutazione singola sui 10 pazienti unici di validazione esterna
        probs_out_val = predict_probabilities(
            model=refit_res.model,
            features=agg_out_val.features,
            targets=targets,
            batch_size=batch_size,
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
            OuterFoldResult(
                outer_fold_idx=outer_idx,
                selected_candidate=winner,
                selected_median_epoch=refit_epochs,
                selected_inner_best_epochs=list(best_inner.inner_best_epochs),
                refit_history=refit_res.history,
                val_patient_predictions=val_patient_preds,
                val_metrics_by_target=val_metrics_by_target,
                val_strata_counts=dict(outer_fold.val_strata_counts),
                inner_summaries=inner_summaries,
            )
        )

    keras.backend.clear_session()

    # Aggregazione post-CV su tutti i 5 fold esterni e sui 50 pazienti unici
    fold_metric_summaries: dict[str, dict[str, ConfidenceInterval]] = {}
    oof_predictions: dict[str, PatientPredictions] = {}
    oof_metrics_by_target: dict[str, dict[str, Any]] = {}
    oof_bootstrap_cis: dict[str, dict[str, ConfidenceInterval]] = {}

    for t_idx, target in enumerate(targets):
        fold_metrics_list = [r.val_metrics_by_target[target] for r in outer_results]
        fold_metric_summaries[target] = summarize_fold_metrics(
            fold_metrics_list, confidence_level=confidence_level
        )

        # Unisce le predizioni OOF per paziente unico (ordinate deterministicamente per base_patient_id)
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
        assert len(pooled_pids) == len(set(pooled_pids)), (
            f"Duplicate unique patients in pooled OOF predictions for {target}."
        )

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

    # Diagnostica di coerenza clinica sulle predizioni OOF indipendenti di OS_1y e PFS_1y
    clinical_raw: ClinicalConsistencyReport | None = None
    clinical_exploratory: dict[str, Any] | None = None
    if (
        bool(config.evaluation.check_clinical_consistency)
        and "OS_1y" in oof_predictions
        and "PFS_1y" in oof_predictions
    ):
        os_oof = oof_predictions["OS_1y"]
        pfs_oof = oof_predictions["PFS_1y"]
        assert os_oof.base_patient_ids == pfs_oof.base_patient_ids

        clinical_raw = check_clinical_consistency(
            base_patient_ids=os_oof.base_patient_ids,
            prob_os=os_oof.y_prob,
            prob_pfs=pfs_oof.y_prob,
            threshold=threshold,
        )

        if bool(config.evaluation.run_exploratory_consistency_correction):
            corrected_os_prob = apply_exploratory_consistency_correction(
                prob_os=os_oof.y_prob,
                prob_pfs=pfs_oof.y_prob,
            )
            corrected_report = check_clinical_consistency(
                base_patient_ids=os_oof.base_patient_ids,
                prob_os=corrected_os_prob,
                prob_pfs=pfs_oof.y_prob,
                threshold=threshold,
            )
            clinical_exploratory = {
                "note": "Exploratory post-processing only; original OS_1y/PFS_1y predictions were not overwritten.",
                "post_correction_report": asdict(corrected_report),
                "os_1y_metrics_post_correction": compute_binary_metrics(
                    y_true=os_oof.y_true,
                    y_prob=corrected_os_prob,
                    threshold=threshold,
                ),
            }

    # Congela la configurazione canonica esclusivamente dai 5x4 = 20 fold interni
    m6_selection_rows: list[dict[str, Any]] = []
    m6_ranking_pool: list[tuple[tuple[Any, ...], CandidateSpec, int]] = []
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
        rank_key = _rank_key_for_metrics(macro_20, cand, config)
        m6_ranking_pool.append((rank_key, cand, cand_median_ep))

        row = cand.to_flat_dict()
        row["outer_fold_wins"] = outer_win_counts[cand.candidate_id]
        row["n_inner_folds_total"] = len(global_inner_epochs[cand.candidate_id])
        row["median_best_epoch_20_inner"] = cand_median_ep
        for m in SCALAR_METRIC_NAMES:
            row[f"macro_{m}"] = macro_20[m]
            for t in targets:
                row[f"{t}_{m}"] = per_target_means[t][m]
        m6_selection_rows.append(row)

    _, canonical_cand, canonical_median_epoch = max(
        m6_ranking_pool, key=lambda item: item[0]
    )
    canonical_m6_config_dict = _build_canonical_config_dict(
        config=config,
        canonical_candidate=canonical_cand,
        canonical_median_epoch=canonical_median_epoch,
    )

    return NestedCVResult(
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
        canonical_m6_candidate=canonical_cand,
        canonical_m6_median_epoch=canonical_median_epoch,
        canonical_m6_config_dict=canonical_m6_config_dict,
        canonical_m6_selection_table=m6_selection_rows,
    )


def save_nested_cv_artifacts(
    result: NestedCVResult, output_dir: str | Path
) -> dict[str, Path]:
    """Esporta tabelle CSV, predizioni OOF, cronologie di training e config canonica."""
    out_root = Path(output_dir)
    tables_dir = out_root / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}

    # 1. Risultati della griglia dei candidati in CV interna per ciascun fold esterno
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
            row["inner_best_epochs"] = json.dumps(summary.inner_best_epochs)
            for m in SCALAR_METRIC_NAMES:
                row[f"macro_{m}"] = summary.macro_metrics[m]
                for t in result.targets:
                    row[f"{t}_{m}"] = summary.mean_metrics_by_target[t][m]
            inner_rows.append(row)
    inner_csv = tables_dir / "inner_cv_candidates.csv"
    pd.DataFrame(inner_rows).to_csv(inner_csv, index=False)
    paths["inner_cv_candidates"] = inner_csv

    # 2. Tabella aggregata di selezione canonica sui 20 fold interni
    m6_sel_csv = tables_dir / "canonical_m6_selection.csv"
    pd.DataFrame(result.canonical_m6_selection_table).to_csv(m6_sel_csv, index=False)
    paths["canonical_m6_selection"] = m6_sel_csv

    # 3. Candidato vincente e metriche di validazione per ogni fold esterno
    outer_rows: list[dict[str, Any]] = []
    for outer_res in result.outer_fold_results:
        for t in result.targets:
            m_dict = outer_res.val_metrics_by_target[t]
            cm = m_dict["confusion_matrix"]
            row = {
                "outer_fold_idx": outer_res.outer_fold_idx,
                "target": t,
                "selected_candidate_id": outer_res.selected_candidate.candidate_id,
                "selected_strategy": outer_res.selected_candidate.aggregation_strategy,
                "selected_median_epoch": outer_res.selected_median_epoch,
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

    # 4. Tabella riepilogativa: CI t di Student per fold + stime OOF e CI bootstrap 95%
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

    # 5. Predizioni OOF per paziente unico (1 riga per paziente reale)
    first_target = result.targets[0]
    first_oof = result.oof_predictions[first_target]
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

    # 6. Report JSON strutturato (metriche OOF, CI, matrici di confusione e coerenza clinica)
    json_payload = {
        "targets": list(result.targets),
        "methodological_notes": {
            "pooled_oof_calibration": (
                "Pooled OOF metrics combine probabilities predicted by 5 distinct "
                "outer-fold models, whose probability calibration may differ across "
                "folds. Interpret alongside per-fold Student-t summaries."
            ),
            "student_t_ci": (
                "Fold-level Student-t CIs are supplementary and descriptive because "
                "cross-validation folds share overlapping training sets."
            ),
        },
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
        "canonical_m6_selection": {
            "candidate_id": result.canonical_m6_candidate.candidate_id,
            "aggregation_strategy": result.canonical_m6_candidate.aggregation_strategy,
            "model_overrides": result.canonical_m6_candidate.model_overrides,
            "reference_real_only_median_epoch": result.canonical_m6_median_epoch,
        },
    }
    summary_json = tables_dir / "summary_report.json"
    summary_json.write_text(
        json.dumps(json_payload, indent=2, sort_keys=False), encoding="utf-8"
    )
    paths["summary_report_json"] = summary_json

    # 7. Cronologie di training dei refit sui fold esterni
    histories_payload = {
        f"outer_fold_{r.outer_fold_idx}": {
            "selected_candidate_id": r.selected_candidate.candidate_id,
            "selected_strategy": r.selected_candidate.aggregation_strategy,
            "selected_median_epoch": r.selected_median_epoch,
            "selected_inner_best_epochs": r.selected_inner_best_epochs,
            "refit_history": r.refit_history,
        }
        for r in result.outer_fold_results
    }
    histories_json = tables_dir / "training_histories.json"
    histories_json.write_text(json.dumps(histories_payload, indent=2), encoding="utf-8")
    paths["training_histories"] = histories_json

    # 8. File YAML della configurazione canonica congelata (solo da CV interna)
    m6_yaml = tables_dir / "canonical_m6_config.yaml"
    m6_yaml.write_text(
        yaml.safe_dump(result.canonical_m6_config_dict, sort_keys=False),
        encoding="utf-8",
    )
    paths["canonical_m6_config"] = m6_yaml

    return paths
