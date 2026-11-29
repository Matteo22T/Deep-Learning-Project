"""
Calcolo degli intervalli di confidenza (incertezza delle metriche).

COSA FA QUESTO FILE:
Su pochi pazienti (es. 50 reali) un singolo numero come AUC = 0.60 può cambiare molto
se cambiano 2 o 3 pazienti. Questo modulo affianca a ogni metrica (AUC, F1, Accuracy)
un intervallo di confidenza al 95% usando due metodi complementari:

1) Student-t (`compute_student_t_ci`):
   - Prende i punteggi dei singoli fold (es. i 5 fold esterni della CV) e misura quanto
     il modello oscilla da un fold all'altro.
   - È un intervallo descrittivo (non un test statistico esatto), perché i training set
     dei fold si sovrappongono.

2) Bootstrap stratificato sui pazienti (`compute_patient_bootstrap_ci`):
   - Prende le predizioni aggregate a livello di paziente unico (1 riga per paziente).
   - Ricampiona i pazienti con reinserimento molte volte (es. 2.000), mantenendo fissa
     la proporzione tra positivi e negativi (`stratified=True`), e ricalcola la metrica
     ogni volta per stimarne la variabilità.

COME LEGGERE I RISULTATI (`ConfidenceInterval`):
- `point_estimate`: il valore principale della metrica (media sui fold per Student-t,
  valore globale OOF per il bootstrap).
- `ci_low` e `ci_high`: gli estremi dell'intervallo al 95% (es. [0.33, 0.67]).
  * Intervallo stretto -> stima più stabile e affidabile.
  * Intervallo molto largo -> alta incertezza (tipico con pochi pazienti).
  * Per l'AUC, se l'intervallo include 0.50 significa che non c'è evidenza statistica
    che il modello faccia meglio del caso.
  * Nel bootstrap sui percentili, con campioni piccoli, `point_estimate` può
    occasionalmente cadere appena fuori da `[ci_low, ci_high]`: è normale e non viene
    forzato artificialmente.
- `n_valid` / `n_invalid`: quanti fold o ricampionamenti sono stati usati e quanti sono
  stati scartati perché la metrica non era definita (NaN, es. una sola classe presente).
  Se `n_invalid` è alto, l'intervallo va interpretato con cautela.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from scipy import stats

from src.utils.reproducibility import create_rng

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ConfidenceInterval:
    """Riepilogo di stima puntuale, intervallo di confidenza e conteggi di validità.

    Attributes:
        point_estimate (float): Valore principale della metrica.
        ci_low (float): Estremo inferiore dell'intervallo di confidenza.
        ci_high (float): Estremo superiore dell'intervallo di confidenza.
        confidence_level (float): Livello di confidenza (es. 0.95 per il 95%).
        n_valid (int): Numero di valori validi (finiti) usati nel calcolo.
        n_invalid (int): Numero di valori non validi (NaN/inf) esclusi dal calcolo.
        method (str): Metodo usato ("student_t_descriptive", "stratified_patient_bootstrap"
            o "patient_bootstrap").
    """

    point_estimate: float
    ci_low: float
    ci_high: float
    confidence_level: float
    n_valid: int
    n_invalid: int
    method: str


def _validate_confidence_level(confidence_level: float) -> float:
    if isinstance(confidence_level, bool) or not isinstance(
        confidence_level, (int, float)
    ):
        raise TypeError(
            f"confidence_level must be a float in (0, 1), got {type(confidence_level).__name__}."
        )
    level = float(confidence_level)
    if not np.isfinite(level) or not (0.0 < level < 1.0):
        raise ValueError(f"confidence_level must lie strictly in (0, 1), got {level}.")
    return level


# Intervallo t di Student sui punteggi dei fold:
# misura quanto varia la metrica tra un fold e l'altro (stabilità tra split).
def compute_student_t_ci(
    values: Sequence[float] | np.ndarray,
    confidence_level: float = 0.95,
) -> ConfidenceInterval:
    """
    Calcola un intervallo di confidenza di Student-t sui valori della metrica a livello di fold.

    Metodo:
    Quando applicato ai punteggi della cross-validation a k-fold, l'intervallo
    di Student-t è supplementare e descrittivo piuttosto che una garanzia inferenziale
    esatta, perché i fold della CV condividono set di addestramento sovrapposti e i
    valori della metrica a livello di fold non sono osservazioni strettamente indipendenti

    Valori non finiti (`NaN`, `inf`) vengono esclusi e conteggiati in `n_invalid`.
    Se esistono meno di 2 valori validi, `ci_low` e ` ci_high` vengono restituiti
    esplicitamente come `NaN`.
    """
    level = _validate_confidence_level(confidence_level)
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"values must be 1-dimensional, got shape {arr.shape}.")

    finite_mask = np.isfinite(arr)
    valid_vals = arr[finite_mask]
    n_valid = int(valid_vals.size)
    n_invalid = int(arr.size - n_valid)

    if n_valid == 0:
        logger.warning("No finite values available for Student-t CI; returning NaN.")
        return ConfidenceInterval(
            point_estimate=float("nan"),
            ci_low=float("nan"),
            ci_high=float("nan"),
            confidence_level=level,
            n_valid=0,
            n_invalid=n_invalid,
            method="student_t_descriptive",
        )

    mean_val = float(np.mean(valid_vals))
    if n_valid < 2:
        logger.warning(
            "Student-t CI requires at least 2 finite values (found %d); "
            "returning NaN bounds.",
            n_valid,
        )
        return ConfidenceInterval(
            point_estimate=mean_val,
            ci_low=float("nan"),
            ci_high=float("nan"),
            confidence_level=level,
            n_valid=n_valid,
            n_invalid=n_invalid,
            method="student_t_descriptive",
        )

    sample_std = float(np.std(valid_vals, ddof=1))
    se = sample_std / np.sqrt(n_valid)
    alpha = 1.0 - level
    t_crit = float(stats.t.ppf(1.0 - alpha / 2.0, df=n_valid - 1))
    margin = t_crit * se

    return ConfidenceInterval(
        point_estimate=mean_val,
        ci_low=float(mean_val - margin),
        ci_high=float(mean_val + margin),
        confidence_level=level,
        n_valid=n_valid,
        n_invalid=n_invalid,
        method="student_t_descriptive",
    )


# Bootstrap sui pazienti unici (OOF):
# ricampiona i pazienti N volte per stimare quanto è incerta la metrica sul campione.
def compute_patient_bootstrap_ci(
    y_true: Sequence[int] | np.ndarray,
    y_prob: Sequence[float] | np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    n_resamples: int = 2000,
    confidence_level: float = 0.95,
    stratified: bool = True,
    random_state: int = 42,
) -> ConfidenceInterval:
    """
    Calcola un intervallo di confidenza bootstrap percentuale non parametrico
    ricampionando i pazienti unici.

    Gli input `y_true` e `y_prob` DEVONO essere già aggregati a livello di paziente unico
    (1 voce per paziente reale, mai righe a livello di punto temporale o sequenza).

    Quando `stratified=True`, gli indici bootstrap vengono estratti con reinserimento all'interno
    di ciascuna classe binaria (`0` e `1`), preservando i conteggi esatti delle classi di `y_true`
    in ogni replicato.

    Note:
    Per metriche asimmetriche o discrete a campione piccolo, la stima puntuale del campione
    originale non è garantita di cadere all'interno dell'intervallo percentile
    `[ci_low, ci_high]`; i limiti percentili vengono riportati direttamente senza
    forzatura artificiale attorno a `point_estimate`.
    """
    level = _validate_confidence_level(confidence_level)
    if (
        isinstance(n_resamples, bool)
        or not isinstance(n_resamples, int)
        or n_resamples < 1
    ):
        raise ValueError(
            f"n_resamples must be a positive integer, got {n_resamples!r}."
        )

    y_true_arr = np.asarray(y_true)
    y_prob_arr = np.asarray(y_prob, dtype=np.float64)

    if y_true_arr.ndim != 1 or y_prob_arr.ndim != 1:
        raise ValueError("y_true and y_prob must be 1-dimensional arrays.")
    if y_true_arr.size != y_prob_arr.size:
        raise ValueError(
            f"Length mismatch: y_true has {y_true_arr.size} entries, "
            f"y_prob has {y_prob_arr.size}."
        )
    if y_true_arr.size < 2:
        raise ValueError("At least 2 unique patients are required for bootstrap CI.")
    if not np.isfinite(y_prob_arr).all():
        raise ValueError("y_prob contains non-finite values.")
    if np.any((y_prob_arr < 0.0) | (y_prob_arr > 1.0)):
        raise ValueError("y_prob values must lie within [0.0, 1.0].")

    if not np.isin(y_true_arr, [0, 1]).all():
        raise ValueError("y_true must contain only binary values {0, 1}.")
    y_true_bin = y_true_arr.astype(np.int64)

    point_est = float(metric_fn(y_true_bin, y_prob_arr))

    rng = create_rng(random_state)
    n_patients = y_true_bin.size
    pos_indices = np.flatnonzero(y_true_bin == 1)
    neg_indices = np.flatnonzero(y_true_bin == 0)

    valid_scores: list[float] = []
    n_invalid = 0

    for _ in range(n_resamples):
        if stratified and pos_indices.size > 0 and neg_indices.size > 0:
            sampled_pos = rng.choice(pos_indices, size=pos_indices.size, replace=True)
            sampled_neg = rng.choice(neg_indices, size=neg_indices.size, replace=True)
            sample_idx = np.concatenate([sampled_neg, sampled_pos])
        else:
            sample_idx = rng.integers(0, n_patients, size=n_patients)

        score = float(metric_fn(y_true_bin[sample_idx], y_prob_arr[sample_idx]))
        if np.isfinite(score):
            valid_scores.append(score)
        else:
            n_invalid += 1

    n_valid = len(valid_scores)
    method = "stratified_patient_bootstrap" if stratified else "patient_bootstrap"

    if n_valid == 0:
        logger.warning(
            "All %d bootstrap resamples produced non-finite metric values; "
            "returning NaN CI bounds.",
            n_resamples,
        )
        return ConfidenceInterval(
            point_estimate=point_est,
            ci_low=float("nan"),
            ci_high=float("nan"),
            confidence_level=level,
            n_valid=0,
            n_invalid=n_invalid,
            method=method,
        )

    if n_invalid > 0:
        logger.warning(
            "Bootstrap CI encountered %d/%d invalid (non-finite) resamples; "
            "percentiles computed over %d valid resamples.",
            n_invalid,
            n_resamples,
            n_valid,
        )

    alpha = 1.0 - level
    low_q = 100.0 * (alpha / 2.0)
    high_q = 100.0 * (1.0 - alpha / 2.0)
    ci_low, ci_high = np.percentile(
        np.asarray(valid_scores, dtype=np.float64), [low_q, high_q]
    )

    return ConfidenceInterval(
        point_estimate=point_est,
        ci_low=float(ci_low),
        ci_high=float(ci_high),
        confidence_level=level,
        n_valid=n_valid,
        n_invalid=n_invalid,
        method=method,
    )
