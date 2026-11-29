from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, TypeGuard

import numpy as np
from tensorflow import keras  # ty: ignore[missing-module-member]

from src.models.model import check_input_compatibility, check_target_compatibility

# Questo modulo addestra un modello costruito con src.models.model.build_model.
# Esegue esclusivamente l'addestramento: suddivisione, scaling, ciclo di nested
# cross-validation, metriche e selezione del modello sono gestiti altrove.
#
# All'interno della nested cross-validation viene utilizzato in due fasi:
#   1. fold interni: train_with_early_stopping() su (train interno, validation interna)
#      fornisce la migliore epoca di ciascun fold interno;
#   2. refit: train_fixed_epochs() sull'intero training set esterno per
#      median_best_epoch(migliori epoche dei fold interni) epoche.
#
# Ogni esecuzione di addestramento richiede un nuovo modello da build_model: un modello
# già addestrato viene rifiutato, così i pesi appresi su un fold non possono mai
# causare leakage in un altro.


@dataclass
class TrainingResult:
    """Esito di una singola esecuzione di addestramento.

    Attributes:
        model: il modello addestrato. Con l'early stopping contiene i pesi della
            migliore epoca, non quelli dell'ultima epoca.
        history: valori per epoca, es. {"loss": [...], "val_loss": [...],
            "OS_1y_loss": [...], ...}. Numeri float semplici, così è salvabile in JSON.
        epochs_trained: numero di epoche effettivamente eseguite.
        best_epoch: epoca (contata da 1) con la loss monitorata più bassa.
            None quando non c'è un set di validazione (refit).
    """

    model: keras.Model
    history: dict[str, list[float]]
    epochs_trained: int
    best_epoch: int | None = None


def _is_int(value: Any) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool)


def get_training_params(config: SimpleNamespace) -> dict[str, Any]:
    """Legge le impostazioni di training da config.training."""
    training = getattr(config, "training", SimpleNamespace())
    early_stopping = getattr(training, "early_stopping", SimpleNamespace())
    return {
        "batch_size": getattr(training, "batch_size", None),
        "max_epochs": getattr(training, "max_epochs", None),
        "monitor": getattr(early_stopping, "monitor", None),
        "patience": getattr(early_stopping, "patience", None),
        "restore_best_weights": getattr(early_stopping, "restore_best_weights", None),
    }


def validate_training_params(params: Mapping[str, Any]) -> None:
    """Solleva ValueError se un'impostazione di training è mancante o ha un valore non valido."""
    batch_size = params.get("batch_size")
    if not _is_int(batch_size) or batch_size <= 0:
        raise ValueError(
            f"training.batch_size must be a positive integer, got {batch_size!r}."
        )

    max_epochs = params.get("max_epochs")
    if not _is_int(max_epochs) or max_epochs <= 0:
        raise ValueError(
            f"training.max_epochs must be a positive integer, got {max_epochs!r}."
        )

    # Sono ammesse solo loss di validazione: più bassa è meglio è, quindi la migliore
    # epoca è quella con il valore minimo.
    monitor = params.get("monitor")
    if (
        not isinstance(monitor, str)
        or not monitor.startswith("val_")
        or not monitor.endswith("loss")
    ):
        raise ValueError(
            "training.early_stopping.monitor must be a validation loss such as 'val_loss', "
            f"got {monitor!r}."
        )

    patience = params.get("patience")
    if not _is_int(patience) or patience < 0:
        raise ValueError(
            f"training.early_stopping.patience must be a non-negative integer, got {patience!r}."
        )

    if not isinstance(params.get("restore_best_weights"), bool):
        raise ValueError(
            "training.early_stopping.restore_best_weights must be true or false, "
            f"got {params.get('restore_best_weights')!r}."
        )


def _check_untrained(model: keras.Model) -> None:
    """Accetta solo modelli compilati che non sono mai stati addestrati."""
    optimizer = getattr(model, "optimizer", None)
    if optimizer is None:
        raise ValueError("The model is not compiled: build it with build_model().")
    if int(np.asarray(optimizer.iterations)) > 0:
        raise ValueError(
            "The model has already been trained. Build a new one with build_model() "
            "for every training run, otherwise weights learned on another fold are reused."
        )


def _prepare(
    model: keras.Model, features: Any, labels: Mapping[str, Any]
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Verifica la compatibilità dei dati con il modello e li converte in array float32."""
    features = np.asarray(features, dtype="float32")
    check_input_compatibility(model, features)
    check_target_compatibility(model, labels, n_samples=len(features))
    # Etichette in formato colonna (n, 1), la stessa forma delle uscite del modello.
    prepared = {
        name: np.asarray(values, dtype="float32").reshape(-1, 1)
        for name, values in labels.items()
    }
    return features, prepared


def _to_plain_history(history: Mapping[str, Sequence[Any]]) -> dict[str, list[float]]:
    return {name: [float(v) for v in values] for name, values in history.items()}


def train_with_early_stopping(
    model: keras.Model,
    x_train: Any,
    y_train: Mapping[str, Any],
    x_val: Any,
    y_val: Mapping[str, Any],
    config: SimpleNamespace,
    seed: int | None = None,
    verbose: int = 0,
) -> TrainingResult:
    """Addestra `model` sul training set e si ferma quando la validation loss smette di migliorare.

    Utilizzato nei fold interni della nested cross-validation. L'addestramento dura al
    massimo training.max_epochs epoche e si arresta dopo training.early_stopping.patience
    epoche senza miglioramenti della validation loss monitorata. Con restore_best_weights
    il modello restituito mantiene i pesi della migliore epoca.

    Args:
        model: un nuovo modello creato con build_model() (mai addestrato prima).
        x_train, x_val: feature, forma (n_samples, n_features).
        y_train, y_val: etichette come dizionario con un array 0/1 per target,
            es. {"OS_1y": ..., "PFS_1y": ...}.
        config: configurazione caricata con ConfigLoader.
        seed: se fornito, i generatori casuali vengono inizializzati subito prima
            dell'addestramento, rendendo riproducibile l'ordine dei campioni in ogni epoca.
        verbose: livello di verbosità di Keras (0 = silenzioso).
    """
    params = get_training_params(config)
    validate_training_params(params)
    _check_untrained(model)
    x_train, y_train = _prepare(model, x_train, y_train)
    x_val, y_val = _prepare(model, x_val, y_val)

    early_stopping = keras.callbacks.EarlyStopping(
        monitor=params["monitor"],
        patience=params["patience"],
        restore_best_weights=params["restore_best_weights"],
    )

    if seed is not None:
        keras.utils.set_random_seed(seed)

    fit_history = model.fit(
        x_train,
        y_train,
        validation_data=(x_val, y_val),
        epochs=params["max_epochs"],
        batch_size=params["batch_size"],
        shuffle=True,
        callbacks=[early_stopping],
        verbose=verbose,
    )
    history = _to_plain_history(fit_history.history)

    monitor = params["monitor"]
    if monitor not in history:
        raise ValueError(
            f"Monitored value {monitor!r} not found in the training history. "
            f"Available: {sorted(history)}."
        )
    monitored = history[monitor]
    return TrainingResult(
        model=model,
        history=history,
        epochs_trained=len(monitored),
        best_epoch=int(np.argmin(monitored)) + 1,
    )


def train_fixed_epochs(
    model: keras.Model,
    x_train: Any,
    y_train: Mapping[str, Any],
    n_epochs: int,
    config: SimpleNamespace,
    seed: int | None = None,
    verbose: int = 0,
) -> TrainingResult:
    """Addestra `model` per esattamente `n_epochs` epoche, senza validazione né early stopping.

    Utilizzato per il refit sull'intero training set esterno, dove non rimane alcun
    validation set: il numero di epoche deriva dai fold interni
    (vedi median_best_epoch).
    """
    params = get_training_params(config)
    validate_training_params(params)
    if not _is_int(n_epochs) or n_epochs <= 0:
        raise ValueError(f"n_epochs must be a positive integer, got {n_epochs!r}.")
    _check_untrained(model)
    x_train, y_train = _prepare(model, x_train, y_train)

    if seed is not None:
        keras.utils.set_random_seed(seed)

    fit_history = model.fit(
        x_train,
        y_train,
        epochs=int(n_epochs),
        batch_size=params["batch_size"],
        shuffle=True,
        verbose=verbose,
    )
    history = _to_plain_history(fit_history.history)
    return TrainingResult(
        model=model,
        history=history,
        epochs_trained=len(history["loss"]),
        best_epoch=None,
    )


def median_best_epoch(best_epochs: Sequence[int]) -> int:
    """Numero di epoche per il refit: mediana delle migliori epoche dei fold interni.

    La mediana viene arrotondata all'intero più vicino (i mezzi punti per eccesso),
    es. [35, 42, 38, 50] -> 40 e [10, 11] -> 11. A differenza della media, non
    viene distorta verso l'alto o verso il basso da un singolo fold anomalo.
    """
    if len(best_epochs) == 0 or not all(_is_int(e) and e > 0 for e in best_epochs):
        raise ValueError(
            f"best_epochs must be a non-empty list of positive integers, got {best_epochs!r}."
        )
    return math.floor(float(np.median(best_epochs)) + 0.5)
