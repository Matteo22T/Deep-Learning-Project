"""
Suddivisione dei pazienti in fold di training e validazione a livello paziente unico.

Questo modulo divide i pazienti reali in fold (esterni e interni) prevenendo ogni forma
di data leakage tra training e validazione, anche in presenza di dati sintetici generati
a partire da pazienti reali:

- Split sui pazienti reali: i pazienti vengono divisi in fold mantenendo, per quanto
  possibile, la proporzione dei 3 stati clinici `(OS=0, PFS=0)`, `(OS=1, PFS=0)` e
  `(OS=1, PFS=1)`.
- Prevenzione del leakage: tutti i timepoint dello stesso paziente finiscono nello stesso
  fold; un paziente sintetico può essere usato in un fold solo se entrambi i suoi genitori
  (Host A e Donor B) appartengono al training del fold (mai in validazione interna o esterna).
- Selezione dei sintetici: supporta sia l'intero pool eleggibile (`eligible_synthetic_ids`)
  per la Fase 1 dell'autoencoder, sia quote annidate riproducibili.

Struttura generale:
1. `build_clinical_strata()`: assegna lo strato clinico a ogni paziente reale unico.
2. `generate_patient_folds()`: genera i fold esterni e i pool sintetici eleggibili.
3. `get_eligible_synthetic_ids()` e `get_synthetic_ids_within_train_patients()`:
   filtrano i sintetici prevenendo il leakage sui genitori Host A e Donor B.
4. `select_nested_synthetic_quotas()`: estrae sottoinsiemi annidati di sintetici per quota.
5. `generate_inner_patient_splits()`: genera i fold interni dentro un training fold esterno,
   calcolando opzionalmente i sintetici eleggibili anche per ciascun fold interno.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, StratifiedKFold

from src.data.loader import extract_real_patient_id, get_synthetic_parents

logger = logging.getLogger(__name__)

# Etichette leggibili per i 3 stati clinici validi (OS_1y, PFS_1y)
CLINICAL_STATE_LABELS: dict[tuple[int, int], str] = {
    (0, 0): "OS=0, PFS=0",
    (1, 0): "OS=1, PFS=0",
    (1, 1): "OS=1, PFS=1",
}

# Mappa dall'indice intero dello strato alla relativa etichetta clinica
STRATUM_TO_STATE_LABEL: dict[int, str] = {
    0: CLINICAL_STATE_LABELS[(0, 0)],
    1: CLINICAL_STATE_LABELS[(1, 0)],
    2: CLINICAL_STATE_LABELS[(1, 1)],
}


@dataclass(frozen=True)
class FoldSplit:
    """Split di cross-validation a livello paziente con quote sintetiche prive di leakage."""

    fold_idx: int
    train_real_patient_ids: tuple[str, ...]
    val_real_patient_ids: tuple[str, ...]
    train_real_timepoint_ids: tuple[str, ...]
    val_real_timepoint_ids: tuple[str, ...]
    # Tutti gli ID sintetici eleggibili (nessun genitore nel fold di validazione)
    eligible_synthetic_ids: tuple[str, ...]
    # ID sintetici effettivamente campionati per ciascun rapporto (ratio)
    sampled_synthetic_by_ratio: dict[float, tuple[str, ...]]
    # Conteggio dei pazienti per stato clinico nel fold di validazione
    val_strata_counts: dict[str, int]


@dataclass(frozen=True)
class InnerFoldSplit:
    """Split di cross-validation interna a livello paziente dentro un fold esterno di training."""

    outer_fold_idx: int
    fold_idx: int
    train_real_patient_ids: tuple[str, ...]
    val_real_patient_ids: tuple[str, ...]
    train_real_timepoint_ids: tuple[str, ...]
    val_real_timepoint_ids: tuple[str, ...]
    val_strata_counts: dict[str, int]
    used_stratified_split: bool
    # ID sintetici con entrambi i genitori (Host A e Donor B) nel training interno
    eligible_synthetic_ids: tuple[str, ...] = ()


def build_clinical_strata(df_real: pd.DataFrame) -> pd.Series:
    """Costruisce lo strato clinico a 3 stati per ciascun paziente reale unico (`base_patient_id`).

    Gli stati validi sono `(0, 0)`, `(1, 0)` e `(1, 1)`. Righe con `(0, 1)` oppure
    etichette discordanti tra timepoint/sequenze dello stesso paziente sollevano ValueError.
    """
    required_cols = {"patient_id", "OS_1y", "PFS_1y"}
    missing = required_cols - set(df_real.columns)
    if missing:
        raise ValueError(f"Missing required columns in real dataset: {sorted(missing)}")

    work = df_real.copy()
    work["base_patient_id"] = (
        work["patient_id"].astype(str).apply(extract_real_patient_id)
    )

    strata_map: dict[str, int] = {}
    for base_id, grp in work.groupby("base_patient_id", sort=True):
        os_vals = grp["OS_1y"].unique()
        pfs_vals = grp["PFS_1y"].unique()
        if len(os_vals) != 1 or len(pfs_vals) != 1:
            raise ValueError(
                f"Inconsistent OS_1y/PFS_1y labels within real patient {base_id}."
            )
        pair = (int(os_vals[0]), int(pfs_vals[0]))
        base_id_str = str(base_id)
        if pair == (0, 0):
            strata_map[base_id_str] = 0
        elif pair == (1, 0):
            strata_map[base_id_str] = 1
        elif pair == (1, 1):
            strata_map[base_id_str] = 2
        else:
            raise ValueError(
                f"Clinically invalid label pair {pair} for real patient {base_id}."
            )

    return pd.Series(strata_map, name="clinical_stratum")


def get_eligible_synthetic_ids(
    df_synth: pd.DataFrame,
    val_patient_ids: set[str] | frozenset[str] | Sequence[str],
) -> list[str]:
    """Filtra gli ID sintetici escludendo quelli con Host A o Donor B in `val_patient_ids`.

    Questa funzione esegue solo il filtro anti-leakage senza applicare sottocampionamento.
    """
    if "patient_id" not in df_synth.columns:
        raise ValueError("Synthetic DataFrame must contain a 'patient_id' column.")

    val_set = frozenset(str(pid) for pid in val_patient_ids)
    unique_synth_ids = sorted(df_synth["patient_id"].astype(str).unique())

    eligible: list[str] = []
    for synth_id in unique_synth_ids:
        host_id, donor_id = get_synthetic_parents(synth_id)
        if host_id not in val_set and donor_id not in val_set:
            eligible.append(synth_id)

    return eligible


def get_synthetic_ids_within_train_patients(
    df_synth: pd.DataFrame,
    train_patient_ids: set[str] | frozenset[str] | Sequence[str],
) -> list[str]:
    """Filtra gli ID sintetici tenendo solo quelli con ENTRAMBI i genitori in `train_patient_ids`.

    Più restrittiva rispetto all'esclusione della sola validazione: nei fold interni
    garantisce automaticamente l'assenza di genitori sia in `inner_val` sia in `outer_val`.
    """
    if "patient_id" not in df_synth.columns:
        raise ValueError("Synthetic DataFrame must contain a 'patient_id' column.")

    train_set = frozenset(str(pid) for pid in train_patient_ids)
    unique_synth_ids = sorted(df_synth["patient_id"].astype(str).unique())

    eligible: list[str] = []
    for synth_id in unique_synth_ids:
        host_id, donor_id = get_synthetic_parents(synth_id)
        if host_id in train_set and donor_id in train_set:
            eligible.append(synth_id)

    return eligible


def select_nested_synthetic_quotas(
    eligible_synth_ids: Sequence[str],
    n_real_train_patients: int,
    ratios: Sequence[float],
    random_state: int,
    quota_integer_tol: float,
) -> dict[float, tuple[str, ...]]:
    """Seleziona sottoinsiemi annidati di ID sintetici senza reinserimento per ciascuna quota.

    Le quote sono calcolate rispetto a `n_real_train_patients` (pazienti reali unici nel
    fold di training, es. 40). Poiché i sottoinsiemi sono annidati (`25% <= 50% <= ...`),
    una singola permutazione deterministica fornisce prefissi coerenti tra livelli.
    """
    if n_real_train_patients <= 0:
        raise ValueError("n_real_train_patients must be positive.")

    unique_eligible = list(dict.fromkeys(str(sid) for sid in eligible_synth_ids))
    normalized_ratios = [float(r) for r in ratios]
    for r in normalized_ratios:
        if r < 0.0:
            raise ValueError(f"Synthetic ratio cannot be negative: {r}")

    quotas_by_ratio: dict[float, int] = {}
    for r in normalized_ratios:
        raw_count = r * n_real_train_patients
        rounded_count = round(raw_count)
        if not np.isclose(raw_count, rounded_count, atol=quota_integer_tol):
            raise ValueError(
                f"Ratio {r} * {n_real_train_patients} = {raw_count} is not an integer count."
            )
        quotas_by_ratio[r] = rounded_count

    max_needed = max(quotas_by_ratio.values(), default=0)
    if len(unique_eligible) < max_needed:
        raise ValueError(
            f"Insufficient leakage-free synthetic samples: need {max_needed} for "
            f"max quota, but only {len(unique_eligible)} are eligible."
        )

    rng = np.random.default_rng(random_state)
    if max_needed > 0:
        perm_indices = rng.permutation(len(unique_eligible))[:max_needed]
        nested_pool = [unique_eligible[idx] for idx in perm_indices]
    else:
        nested_pool = []

    selected: dict[float, tuple[str, ...]] = {}
    for r in normalized_ratios:
        k = quotas_by_ratio[r]
        selected[r] = tuple(nested_pool[:k])

    return selected


def generate_patient_folds(
    df_real: pd.DataFrame,
    config: SimpleNamespace,
    df_synth: pd.DataFrame | None = None,
) -> list[FoldSplit]:
    """Genera fold di CV deterministici a livello paziente e privi di data leakage.

    Nota metodologica:
    - Stratifica sui pazienti reali unici usando lo stato clinico congiunto a 3 classi
      `(0,0)`, `(1,0)`, `(1,1)`, mantenendo tutti i timepoint (`baseline`, `pre-bx`)
      e le sequenze MRI dello stesso paziente nello stesso fold.
    - I fold di validazione contengono esclusivamente pazienti reali.
    - Quando `df_synth` è fornito, isola prima i sintetici con Host A e Donor B entrambi
      fuori dalla validazione (`eligible_synthetic_ids`) e poi campiona le quote annidate.
    """
    n_splits = int(config.splitting.n_splits)
    ratios = tuple(float(r) for r in config.splitting.synthetic_ratios)
    random_state = int(config.experiment.random_seed)
    fold_seed_stride = int(getattr(config.splitting, "fold_seed_stride", 1))
    quota_integer_tol = float(getattr(config.splitting, "quota_integer_tol", 1e-9))

    strata_series = build_clinical_strata(df_real).sort_index()
    unique_patients = np.array(list(strata_series.index), dtype=str)
    y_strata = strata_series.to_numpy(dtype=int)

    rare_count = int((y_strata == 1).sum())
    if rare_count < n_splits:
        logger.warning(
            "Rare stratum (OS=1, PFS=0) has only %d patients across %d folds; "
            "it cannot appear in every validation fold. Stratification is kept "
            "as-is without duplicating patients.",
            rare_count,
            n_splits,
        )

    work_real = df_real.copy()
    work_real["base_patient_id"] = (
        work_real["patient_id"].astype(str).apply(extract_real_patient_id)
    )

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    folds: list[FoldSplit] = []

    for fold_idx, (train_idx, val_idx) in enumerate(
        skf.split(unique_patients, y_strata)
    ):
        train_pids = tuple(sorted(unique_patients[train_idx].tolist()))
        val_pids = tuple(sorted(unique_patients[val_idx].tolist()))
        val_set = set(val_pids)

        train_tp_ids = tuple(
            sorted(
                work_real.loc[
                    work_real["base_patient_id"].isin(train_pids), "patient_id"
                ]
                .astype(str)
                .unique()
                .tolist()
            )
        )
        val_tp_ids = tuple(
            sorted(
                work_real.loc[work_real["base_patient_id"].isin(val_pids), "patient_id"]
                .astype(str)
                .unique()
                .tolist()
            )
        )

        val_strata = y_strata[val_idx]
        strata_counts = {
            STRATUM_TO_STATE_LABEL[0]: int((val_strata == 0).sum()),
            STRATUM_TO_STATE_LABEL[1]: int((val_strata == 1).sum()),
            STRATUM_TO_STATE_LABEL[2]: int((val_strata == 2).sum()),
        }

        eligible_ids: list[str]
        sampled_by_ratio: dict[float, tuple[str, ...]]
        if df_synth is not None:
            eligible_ids = get_eligible_synthetic_ids(df_synth, val_set)
            sampled_by_ratio = select_nested_synthetic_quotas(
                eligible_synth_ids=eligible_ids,
                n_real_train_patients=len(train_pids),
                ratios=ratios,
                random_state=random_state + fold_idx * fold_seed_stride,
                quota_integer_tol=quota_integer_tol,
            )
        else:
            eligible_ids = []
            empty_ids: tuple[str, ...] = ()
            sampled_by_ratio = {float(r): empty_ids for r in ratios}

        folds.append(
            FoldSplit(
                fold_idx=fold_idx,
                train_real_patient_ids=train_pids,
                val_real_patient_ids=val_pids,
                train_real_timepoint_ids=train_tp_ids,
                val_real_timepoint_ids=val_tp_ids,
                eligible_synthetic_ids=tuple(eligible_ids),
                sampled_synthetic_by_ratio=sampled_by_ratio,
                val_strata_counts=strata_counts,
            )
        )

    return folds


def generate_inner_patient_splits(
    df_outer_train: pd.DataFrame,
    config: SimpleNamespace,
    outer_fold_idx: int,
    df_synth: pd.DataFrame | None = None,
) -> list[InnerFoldSplit]:
    """Genera split interni deterministici a livello paziente dentro un fold esterno di training.

    Opera solo sui pazienti reali unici presenti in `df_outer_train`, tenendo tutti i
    timepoint dello stesso paziente nello stesso fold interno senza duplicare né scartare pazienti.
    Se `df_synth` è fornito, seleziona per ciascun fold interno i soli sintetici con entrambi
    i genitori (Host A e Donor B) presenti nel training interno (`train_real_patient_ids`),
    escludendo automaticamente ogni paziente di validazione interna o esterna.
    """
    if (
        isinstance(outer_fold_idx, bool)
        or not isinstance(outer_fold_idx, int)
        or outer_fold_idx < 0
    ):
        raise ValueError(
            f"outer_fold_idx must be a non-negative integer, got {outer_fold_idx!r}."
        )

    inner_n_splits = int(config.tuning.inner_n_splits)
    if inner_n_splits < 2:
        raise ValueError(
            f"config.tuning.inner_n_splits must be >= 2, got {inner_n_splits}."
        )
    random_state = int(config.experiment.random_seed)
    inner_seed_stride = int(getattr(config.tuning, "inner_seed_stride", 100))
    inner_seed = random_state + (outer_fold_idx + 1) * inner_seed_stride

    strata_series = build_clinical_strata(df_outer_train).sort_index()
    unique_patients = np.array(list(strata_series.index), dtype=str)
    y_strata = strata_series.to_numpy(dtype=int)

    if len(unique_patients) < inner_n_splits:
        raise ValueError(
            f"Cannot create {inner_n_splits} inner folds with only "
            f"{len(unique_patients)} unique patients."
        )

    rare_count = int((y_strata == 1).sum())
    if rare_count < inner_n_splits:
        logger.warning(
            "Outer fold %d: rare stratum (OS=1, PFS=0) has %d patient(s) across "
            "%d inner folds; it cannot appear in every inner validation fold. "
            "No patients are duplicated or dropped.",
            outer_fold_idx,
            rare_count,
            inner_n_splits,
        )

    skf = StratifiedKFold(
        n_splits=inner_n_splits, shuffle=True, random_state=inner_seed
    )
    used_stratified_split = True
    try:
        split_indices = list(skf.split(unique_patients, y_strata))
    except ValueError as exc:
        logger.warning(
            "Outer fold %d: StratifiedKFold could not split the dataset (%s). "
            "Falling back to deterministic KFold over unique patients; "
            "stratification is no longer guaranteed. No patients are duplicated or dropped.",
            outer_fold_idx,
            exc,
        )
        kf = KFold(n_splits=inner_n_splits, shuffle=True, random_state=inner_seed)
        split_indices = list(kf.split(unique_patients))
        used_stratified_split = False

    work_real = df_outer_train.copy()
    work_real["base_patient_id"] = (
        work_real["patient_id"].astype(str).apply(extract_real_patient_id)
    )

    inner_folds: list[InnerFoldSplit] = []
    for fold_idx, (train_idx, val_idx) in enumerate(split_indices):
        train_pids = tuple(sorted(unique_patients[train_idx].tolist()))
        val_pids = tuple(sorted(unique_patients[val_idx].tolist()))

        train_tp_ids = tuple(
            sorted(
                work_real.loc[
                    work_real["base_patient_id"].isin(train_pids), "patient_id"
                ]
                .astype(str)
                .unique()
                .tolist()
            )
        )
        val_tp_ids = tuple(
            sorted(
                work_real.loc[work_real["base_patient_id"].isin(val_pids), "patient_id"]
                .astype(str)
                .unique()
                .tolist()
            )
        )

        val_strata = y_strata[val_idx]
        strata_counts = {
            STRATUM_TO_STATE_LABEL[0]: int((val_strata == 0).sum()),
            STRATUM_TO_STATE_LABEL[1]: int((val_strata == 1).sum()),
            STRATUM_TO_STATE_LABEL[2]: int((val_strata == 2).sum()),
        }

        # Filtra i sintetici richiedendo entrambi i genitori nel training interno (zero leakage)
        eligible_inner_synth: tuple[str, ...]
        if df_synth is not None:
            eligible_inner_synth = tuple(
                get_synthetic_ids_within_train_patients(df_synth, train_pids)
            )
        else:
            eligible_inner_synth = ()

        inner_folds.append(
            InnerFoldSplit(
                outer_fold_idx=outer_fold_idx,
                fold_idx=fold_idx,
                train_real_patient_ids=train_pids,
                val_real_patient_ids=val_pids,
                train_real_timepoint_ids=train_tp_ids,
                val_real_timepoint_ids=val_tp_ids,
                val_strata_counts=strata_counts,
                used_stratified_split=used_stratified_split,
                eligible_synthetic_ids=eligible_inner_synth,
            )
        )

    return inner_folds
