from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.metrics import roc_auc_score

from src.data.loader import extract_real_patient_id
from src.evaluation.bootstrap_ci import ConfidenceInterval, compute_student_t_ci

logger = logging.getLogger(__name__)

SCALAR_METRIC_NAMES: tuple[str, ...] = (
    "roc_auc",
    "f1",
    "accuracy",
)

"""
    In questo file implementiamo le funzioni per aggregare le predizioni,
    calcolare le metriche e verificare la coerenza clinica.

    In particolare:
    - Patient-level aggregation: aggregare le predizioni a livello di timepoint 
    per ottenere un'unica predizione per ogni paziente reale, assicurandosi che ogni paziente 
    abbia un'unica etichetta e una probabilità media. Non si calcola solo la media, 
    ma si verifica anche che gli ID e le etichette siano coerenti tra i timepoint.

    - Evaluation metrics: calcolare le metriche di classificazione binaria:
        - ROC AUC: capacità di distinguere tra le classi
        - F1 score: equilibrio tra precisione e richiamo
        - Accuracy: percentuale di predizioni corrette
      Le metriche non definite restituiscono NaN e registrano un avviso invece di restituire 
      numeri di fallback fuorvianti.

    - Clinical consistency check: verificare che PFS_1y = 1 implichi OS_1y = 1, sia in termini di
      probabilità che di predizioni binarie.
    
    - Confidence intervals: questo modulo delega il calcolo degli intervalli di confidenza 
    a livello di fold a `bootstrap_ci.py` (Student-t across folds e bootstrap a livello di paziente).
"""


# dataclass per rappresentare le predizioni aggregate a livello di paziente
@dataclass(frozen=True)
class PatientPredictions:
    """
    Predizioni aggregate a livello di paziente unico, raggruppate per timepoint.

    Attributi:
        base_patient_ids: ID dei pazienti reali unici ordinati (es. `PCNSL041`).
        y_true: Esito clinico binario per ogni paziente unico, allineato con `base_patient_ids`.
        y_prob: Probabilità predetta media attraverso i timepoint di ciascun paziente.
        timepoint_counts: Numero di osservazioni a livello di timepoint aggregate per paziente.
        source_patient_ids: ID dei pazienti a livello di timepoint ordinati
        (es. `("PCNSL041_baseline", "PCNSL041_pre-bx")`) raggruppati per paziente.
    """

    base_patient_ids: tuple[str, ...]
    y_true: np.ndarray
    # probabilità predetta media attraverso i timepoint di ciascun paziente
    y_prob: np.ndarray
    # quanti timepoint sono stati aggregati per ciascun paziente, allineati con `base_patient_ids`
    timepoint_counts: tuple[int, ...]
    # id dei timepoints che abbiamo aggregato per ciascun paziente, allineati con `base_patient_ids`
    # per non perdere tracciabilità
    source_patient_ids: tuple[tuple[str, ...], ...]


# dataclass per rappresentare il report di coerenza clinica
@dataclass(frozen=True)
class ClinicalConsistencyReport:
    """Diagnostica in sola lettura del vincolo clinico `PFS_1y = 1 => OS_1y = 1`."""

    n_patients: int
    # numero di pazienti dove prob(PFS) > prob(OS)
    n_probability_violations: int
    # numero di pazienti dove PFS >= threshold e OS < threshold
    n_binary_violations: int
    # id dei pazienti dove prob(PFS) > prob(OS)
    probability_violating_patient_ids: tuple[str, ...]
    # id dei pazienti dove PFS >= threshold e OS < threshold
    binary_violating_patient_ids: tuple[str, ...]
    # massimo margine di violazione della probabilità tra PFS e OS (prob(PFS) - prob(OS))
    max_probability_violation_margin: float
    # treshold di decisione usato per la verifica della coerenza binaria
    decision_threshold: float


# funzioni di validazione prima dell'aggregazione e del calcolo delle metriche


# controlla che y_true sia un array 1D di etichette binarie {0, 1}
def _validate_binary_labels(y_true: Sequence[int] | np.ndarray) -> np.ndarray:
    arr = np.asarray(y_true)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError("y_true must be a non-empty 1-dimensional sequence.")
    if np.issubdtype(arr.dtype, np.floating) and not np.isfinite(arr).all():
        raise ValueError("y_true contains non-finite values.")
    if not np.isin(arr, [0, 1]).all():
        raise ValueError("y_true must contain only binary values {0, 1}.")
    return arr.astype(np.int64)


# controlla che y_prob sia un array 1D di probabilità in [0.0, 1.0]
def _validate_probabilities(
    y_prob: Sequence[float] | np.ndarray, name: str = "y_prob"
) -> np.ndarray:
    arr = np.asarray(y_prob, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"{name} must be a non-empty 1-dimensional sequence.")
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} contains non-finite values.")
    if np.any((arr < 0.0) | (arr > 1.0)):
        raise ValueError(f"{name} values must lie within [0.0, 1.0].")
    return arr


# controlla che la soglia sia un numero float compreso tra 0 e 1
def _validate_threshold(threshold: float) -> float:
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
        raise TypeError(
            f"threshold must be a float in (0, 1), got {type(threshold).__name__}."
        )
    val = float(threshold)
    if not np.isfinite(val) or not (0.0 < val < 1.0):
        raise ValueError(f"threshold must lie strictly in (0, 1), got {val}.")
    return val


def aggregate_predictions_to_patient_level(
    patient_ids: Sequence[str],
    base_patient_ids: Sequence[str],
    y_true: Sequence[int] | np.ndarray,
    y_prob: Sequence[float] | np.ndarray,
) -> PatientPredictions:
    """Aggrega le predizioni a livello di timepoint portandole al livello del singolo paziente reale.

    Args:
        patient_ids: ID delle osservazioni a livello di timepoint (ad es. `PCNSL041_baseline`,
            `PCNSL041_pre-bx`). Devono essere univoci all'interno di questo gruppo di valutazione,
            in modo da evitare che uno stesso timepoint venga conteggiato accidentalmente più volte.
        base_patient_ids: ID normalizzati e univoci dei pazienti reali (ad es. `PCNSL041`),
            corrispondenti elemento per elemento a `patient_ids`. La correttezza viene verificata
            tramite `extract_real_patient_id(patient_id)`.
        y_true: Etichette binarie reali associate a `patient_ids`.
        y_prob: Probabilità predette della classe positiva, comprese tra `[0.0, 1.0]`.

    Returns:
        `PatientPredictions` contenente esattamente una riga per ogni `base_patient_id` univoco,
        ordinato in modo deterministico per `base_patient_id`, con `y_prob` pari alla media
        aritmetica delle predizioni sui timepoint di ciascun paziente.
    """
    # converte gli ID in stringhe e convalida gli input
    tp_ids = [str(pid) for pid in patient_ids]
    base_ids = [str(bid) for bid in base_patient_ids]
    y_true_arr = _validate_binary_labels(y_true)
    y_prob_arr = _validate_probabilities(y_prob, name="y_prob")

    n = len(tp_ids)
    if not (n == len(base_ids) == y_true_arr.size == y_prob_arr.size):
        raise ValueError(
            "All inputs (patient_ids, base_patient_ids, y_true, y_prob) must "
            "have identical lengths."
        )
    if len(set(tp_ids)) != n:
        raise ValueError(
            "Duplicate timepoint-level patient_ids detected; each timepoint "
            "must appear at most once before patient-level aggregation."
        )

    # aggregazione
    # dizionario con chiave=base_patient_id e valore=lista di tuple (tp_id, y_true, y_prob)
    grouped: dict[str, list[tuple[str, int, float]]] = {}
    for tp_id, base_id, label, prob in zip(
        tp_ids, base_ids, y_true_arr.tolist(), y_prob_arr.tolist()
    ):
        expected_base_id = extract_real_patient_id(tp_id)
        if expected_base_id != base_id:
            raise ValueError(
                f"Mismatched patient ID mapping: timepoint '{tp_id}' resolves to "
                f"base patient '{expected_base_id}', but received '{base_id}'."
            )
        grouped.setdefault(base_id, []).append((tp_id, int(label), float(prob)))

    sorted_base_ids = tuple(sorted(grouped.keys()))
    out_y_true: list[int] = []
    out_y_prob: list[float] = []
    out_counts: list[int] = []
    out_source_ids: list[tuple[str, ...]] = []

    # per ogni paziente recupera le osservazioni e le ordina in base al timepoint
    for base_id in sorted_base_ids:
        records = sorted(grouped[base_id], key=lambda item: item[0])
        # verifica che tutti i timepoint dello stesso paziente abbiano la medesima etichetta
        labels = {rec[1] for rec in records}
        if len(labels) != 1:
            raise ValueError(
                f"Inconsistent y_true labels across timepoints for patient '{base_id}': "
                f"{sorted(labels)}."
            )
        out_y_true.append(records[0][1])
        out_y_prob.append(float(np.mean([rec[2] for rec in records])))
        out_counts.append(len(records))
        out_source_ids.append(tuple(rec[0] for rec in records))

    return PatientPredictions(
        base_patient_ids=sorted_base_ids,
        y_true=np.asarray(out_y_true, dtype=np.int64),
        y_prob=np.asarray(out_y_prob, dtype=np.float64),
        timepoint_counts=tuple(out_counts),
        source_patient_ids=tuple(out_source_ids),
    )


def compute_binary_metrics(
    y_true: Sequence[int] | np.ndarray,
    y_prob: Sequence[float] | np.ndarray,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Calcola le metriche di classificazione binaria sulle predizioni a livello di paziente unico.

    Le metriche non definibili (ad esempio, `roc_auc` quando in `y_true` è presente una sola
    classe, oppure `f1` quando il denominatore è zero) vengono restituite esplicitamente come
    `NaN` e viene registrato un avviso, invece di restituire valori sostitutivi fuorvianti.

    Parameters:
        y_true: Etichette reali binarie (0 o 1) per ciascun paziente unico.
        y_prob: Probabilità predette della classe positiva, comprese tra [0.0, 1.0],
            per ciascun paziente unico.
        threshold: Soglia decisionale utilizzata per convertire le probabilità in predizioni binarie.

    Returns:
        Dizionario contenente le seguenti chiavi:
            - "roc_auc": Punteggio ROC AUC (float)
            - "f1": Punteggio F1 (float)
            - "accuracy": Accuratezza (float)
            - "confusion_matrix": Dizionario con le chiavi "tp", "tn", "fp", "fn"
            - "n_patients": Numero totale di pazienti unici (int)
            - "n_positive": Numero di pazienti positivi (int)
            - "n_negative": Numero di pazienti negativi (int)
    """
    y_true_arr = _validate_binary_labels(y_true)
    y_prob_arr = _validate_probabilities(y_prob, name="y_prob")
    thresh = _validate_threshold(threshold)

    if y_true_arr.size != y_prob_arr.size:
        raise ValueError(
            f"Length mismatch: y_true ({y_true_arr.size}) vs y_prob ({y_prob_arr.size})."
        )

    n_patients = int(y_true_arr.size)
    n_pos = int(np.sum(y_true_arr == 1))
    n_neg = int(np.sum(y_true_arr == 0))

    y_pred = (y_prob_arr >= thresh).astype(np.int64)
    tp = int(np.sum((y_true_arr == 1) & (y_pred == 1)))
    tn = int(np.sum((y_true_arr == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true_arr == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true_arr == 1) & (y_pred == 0)))

    if n_pos == 0 or n_neg == 0:
        logger.warning(
            "Single-class evaluation batch (n_pos=%d, n_neg=%d); "
            "roc_auc is undefined and set to NaN.",
            n_pos,
            n_neg,
        )
        roc_auc = float("nan")
    else:
        roc_auc = float(roc_auc_score(y_true_arr, y_prob_arr))

    f1_denom = 2 * tp + fp + fn
    if f1_denom == 0:
        logger.warning("F1 denominator is zero (TP=FP=FN=0); f1 is undefined (NaN).")
        f1 = float("nan")
    else:
        f1 = float((2 * tp) / f1_denom)

    accuracy = float((tp + tn) / n_patients)

    return {
        "roc_auc": roc_auc,
        "f1": f1,
        "accuracy": accuracy,
        "confusion_matrix": {"tp": tp, "tn": tn, "fp": fp, "fn": fn},
        "n_patients": n_patients,
        "n_positive": n_pos,
        "n_negative": n_neg,
    }


# TODO: il livello di confidenza potrebbe essere inserito nel file di configurazione
def summarize_fold_metrics(
    fold_metrics_list: Sequence[Mapping[str, Any]],
    confidence_level: float = 0.95,
) -> dict[str, ConfidenceInterval]:
    """Riassume le metriche scalari tra i fold utilizzando intervalli di confidenza descrittivi
    basati sulla distribuzione t di Student.

    I valori non finiti (ad es. le metriche di un fold contenente una sola classe)
    vengono esclusi dal calcolo della media e dell'intervallo di confidenza e
    conteggiati in `ConfidenceInterval.n_invalid`.
    """
    if not fold_metrics_list:
        raise ValueError("fold_metrics_list must not be empty.")

    summary: dict[str, ConfidenceInterval] = {}
    for metric_name in SCALAR_METRIC_NAMES:
        values = [float(fold[metric_name]) for fold in fold_metrics_list]
        summary[metric_name] = compute_student_t_ci(
            values, confidence_level=confidence_level
        )
    return summary


def check_clinical_consistency(
    base_patient_ids: Sequence[str],
    prob_os: Sequence[float] | np.ndarray,
    prob_pfs: Sequence[float] | np.ndarray,
    threshold: float = 0.5,
) -> ClinicalConsistencyReport:
    """Esegue una verifica diagnostica in sola lettura del vincolo `PFS_1y = 1 => OS_1y = 1`
    sulle predizioni originali.

    Questa funzione NON modifica né corregge mai `prob_os` o `prob_pfs`.
    """
    pids = [str(pid) for pid in base_patient_ids]
    os_arr = _validate_probabilities(prob_os, name="prob_os")
    pfs_arr = _validate_probabilities(prob_pfs, name="prob_pfs")
    thresh = _validate_threshold(threshold)

    n = len(pids)
    if not (n == os_arr.size == pfs_arr.size):
        raise ValueError(
            "base_patient_ids, prob_os, and prob_pfs must have identical lengths."
        )
    if len(set(pids)) != n:
        raise ValueError("base_patient_ids must contain unique patient identifiers.")

    prob_diff = pfs_arr - os_arr
    prob_viol_mask = prob_diff > 0.0
    bin_viol_mask = (pfs_arr >= thresh) & (os_arr < thresh)

    prob_viol_ids = tuple(pid for pid, flag in zip(pids, prob_viol_mask) if flag)
    bin_viol_ids = tuple(pid for pid, flag in zip(pids, bin_viol_mask) if flag)
    max_margin = float(np.max(np.maximum(0.0, prob_diff)))

    return ClinicalConsistencyReport(
        n_patients=n,
        n_probability_violations=len(prob_viol_ids),
        n_binary_violations=len(bin_viol_ids),
        probability_violating_patient_ids=prob_viol_ids,
        binary_violating_patient_ids=bin_viol_ids,
        max_probability_violation_margin=max_margin,
        decision_threshold=thresh,
    )


def apply_exploratory_consistency_correction(
    prob_os: Sequence[float] | np.ndarray,
    prob_pfs: Sequence[float] | np.ndarray,
) -> np.ndarray:
    """Post-processing esplorativo facoltativo che impone `p_corr(OS) = max(p(OS), p(PFS))`.

    Nota metodologica:
    Questa funzione è destinata esclusivamente ad analisi esplorative separate.
    Alloca e restituisce sempre un nuovo array NumPy e NON deve MAI essere utilizzata
    per sovrascrivere le predizioni originali e indipendenti di OS_1y e PFS_1y
    nella pipeline principale.
    """
    os_arr = _validate_probabilities(prob_os, name="prob_os")
    pfs_arr = _validate_probabilities(prob_pfs, name="prob_pfs")
    if os_arr.size != pfs_arr.size:
        raise ValueError("prob_os and prob_pfs must have identical lengths.")

    return np.maximum(os_arr, pfs_arr).astype(np.float64, copy=True)
