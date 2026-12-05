"""
Addestramento della Fase 1 (ricostruzione MSE su sintetici) e adattatore per
riutilizzare `src/training/trainer.py` nella Fase 2 (classificazione BCE su reali).

Garanzie metodologiche:
- La Fase 1 usa esclusivamente pazienti sintetici privi di leakage, già scalati
  con lo scaler fittato sui soli reali di training.
- Lo split interno di validazione di Fase 1 (`val_fraction`) è eseguito a livello
  di gruppo paziente sintetico unico, evitando che più timepoint dello stesso
  soggetto finiscano sia in train sia in validazione della MSE.
- La Fase 2 riusa direttamente `train_with_early_stopping`, `train_fixed_epochs`
  e `median_best_epoch` da `src/training/trainer.py`, senza duplicare logica.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, TypeGuard

import numpy as np
from tensorflow import keras  # ty: ignore[missing-module-member]

from src.models.autoencoder import Phase1Models, check_input_compatibility
from src.preprocessing.aggregator import AggregatedDataset


@dataclass
class Phase1TrainingResult:
    """Esito del pre-training non supervisionato (Fase 1, MSE)."""

    bundle: Phase1Models
    history: dict[str, list[float]]
    epochs_trained: int
    best_epoch: int
    best_val_mse: float
    n_synth_train: int
    n_synth_val: int


def _is_int(value: Any) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> TypeGuard[int | float]:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def get_phase1_training_params(config: SimpleNamespace) -> dict[str, Any]:
    """Estrae i parametri di addestramento della Fase 1 da `config.autoencoder.phase1`."""
    ae = getattr(config, "autoencoder", SimpleNamespace())
    p1 = getattr(ae, "phase1", SimpleNamespace())
    es = getattr(p1, "early_stopping", SimpleNamespace())
    return {
        "val_fraction": getattr(p1, "val_fraction", None),
        "batch_size": getattr(p1, "batch_size", None),
        "max_epochs": getattr(p1, "max_epochs", None),
        "monitor": getattr(es, "monitor", None),
        "patience": getattr(es, "patience", None),
        "restore_best_weights": getattr(es, "restore_best_weights", None),
    }


def validate_phase1_training_params(params: dict[str, Any]) -> None:
    """Valida i parametri di addestramento della Fase 1."""
    val_fraction = params.get("val_fraction")
    if not _is_number(val_fraction) or not (0.0 < float(val_fraction) < 1.0):
        raise ValueError(
            f"autoencoder.phase1.val_fraction deve essere in (0, 1), ricevuto {val_fraction!r}."
        )
    batch_size = params.get("batch_size")
    if not _is_int(batch_size) or batch_size <= 0:
        raise ValueError(
            f"autoencoder.phase1.batch_size deve essere un intero > 0, ricevuto {batch_size!r}."
        )
    max_epochs = params.get("max_epochs")
    if not _is_int(max_epochs) or max_epochs <= 0:
        raise ValueError(
            f"autoencoder.phase1.max_epochs deve essere un intero > 0, ricevuto {max_epochs!r}."
        )
    monitor = params.get("monitor")
    if not isinstance(monitor, str) or not monitor.startswith("val_"):
        raise ValueError(
            f"autoencoder.phase1.early_stopping.monitor deve essere una metrica val_*, ricevuto {monitor!r}."
        )
    patience = params.get("patience")
    if not _is_int(patience) or patience < 0:
        raise ValueError(
            f"autoencoder.phase1.early_stopping.patience deve essere un intero >= 0, ricevuto {patience!r}."
        )
    if not isinstance(params.get("restore_best_weights"), bool):
        raise ValueError(
            "autoencoder.phase1.early_stopping.restore_best_weights deve essere booleano."
        )


def make_phase2_trainer_config(config: SimpleNamespace) -> SimpleNamespace:
    """Adatta `config.autoencoder.phase2` all'interfaccia attesa da `src/training/trainer.py`.

    `train_with_early_stopping` e `train_fixed_epochs` leggono `config.training`; questo
    wrapper espone `config.autoencoder.phase2` sotto `.training` senza modificare la config.
    """
    return SimpleNamespace(training=config.autoencoder.phase2)


def _check_untrained(model: keras.Model) -> None:
    optimizer = getattr(model, "optimizer", None)
    if optimizer is None:
        raise ValueError("Il modello di Fase 1 non è compilato.")
    if int(np.asarray(optimizer.iterations)) > 0:
        raise ValueError(
            "L'autoencoder di Fase 1 è già stato addestrato; costruiscine uno nuovo per ogni fold."
        )


def split_synthetic_phase1_train_val(
    agg_synth: AggregatedDataset,
    val_fraction: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Divide il pool sintetico in (train, val) raggruppando per soggetto sintetico unico."""
    if not _is_number(val_fraction) or not (0.0 < float(val_fraction) < 1.0):
        raise ValueError(
            f"val_fraction deve essere in (0, 1), ricevuto {val_fraction!r}."
        )

    features = np.asarray(agg_synth.features, dtype=np.float32)
    n_samples = len(features)
    if n_samples < 2:
        raise ValueError(
            f"Servono almeno 2 campioni sintetici per lo split train/val di Fase 1, ricevuti {n_samples}."
        )

    # Raggruppa per base_patient_id se ci sono almeno 2 gruppi distinti, altrimenti per patient_id
    base_ids = list(agg_synth.base_patient_ids)
    group_ids = base_ids if len(set(base_ids)) >= 2 else list(agg_synth.patient_ids)
    unique_groups = sorted(set(group_ids))
    if len(unique_groups) < 2:
        raise ValueError(
            "Servono almeno 2 soggetti sintetici distinti per lo split train/val di Fase 1."
        )

    n_val_groups = round(len(unique_groups) * float(val_fraction))
    n_val_groups = max(1, min(len(unique_groups) - 1, n_val_groups))

    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(unique_groups))
    val_groups = {unique_groups[i] for i in perm[:n_val_groups]}

    val_mask = np.asarray([gid in val_groups for gid in group_ids], dtype=bool)
    x_train = features[~val_mask]
    x_val = features[val_mask]
    return x_train, x_val


def train_phase1_with_early_stopping(
    bundle: Phase1Models,
    agg_synth: AggregatedDataset,
    config: SimpleNamespace,
    seed: int | None = None,
    verbose: int = 0,
) -> Phase1TrainingResult:
    """Addestra l'Autoencoder di Fase 1 (MSE) sui soli sintetici con early stopping interno."""
    params = get_phase1_training_params(config)
    validate_phase1_training_params(params)
    _check_untrained(bundle.autoencoder)

    split_seed = int(seed) if seed is not None else int(config.experiment.random_seed)
    x_train, x_val = split_synthetic_phase1_train_val(
        agg_synth=agg_synth,
        val_fraction=float(params["val_fraction"]),
        seed=split_seed,
    )
    check_input_compatibility(bundle.autoencoder, x_train)
    check_input_compatibility(bundle.autoencoder, x_val)

    early_stopping = keras.callbacks.EarlyStopping(
        monitor=params["monitor"],
        patience=params["patience"],
        restore_best_weights=params["restore_best_weights"],
    )

    if seed is not None:
        keras.utils.set_random_seed(seed)

    fit_history = bundle.autoencoder.fit(
        x_train,
        x_train,
        validation_data=(x_val, x_val),
        epochs=int(params["max_epochs"]),
        batch_size=int(params["batch_size"]),
        shuffle=True,
        callbacks=[early_stopping],
        verbose=verbose,
    )
    history = {
        name: [float(v) for v in values] for name, values in fit_history.history.items()
    }

    monitor = str(params["monitor"])
    if monitor not in history:
        raise ValueError(
            f"Metrica monitorata {monitor!r} non trovata nella history di Fase 1: {sorted(history)}."
        )
    monitored = history[monitor]
    best_idx = int(np.argmin(monitored))

    return Phase1TrainingResult(
        bundle=bundle,
        history=history,
        epochs_trained=len(monitored),
        best_epoch=best_idx + 1,
        best_val_mse=float(monitored[best_idx]),
        n_synth_train=len(x_train),
        n_synth_val=len(x_val),
    )
