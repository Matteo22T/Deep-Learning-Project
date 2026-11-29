from __future__ import annotations

import os
import random

import numpy as np

# Questo modulo fornisce utilità per l'esecuzione riproducibile del codice Python,
# in particolare nel contesto della generazione di numeri casuali.
# Include funzioni per impostare i seed casuali globali e creare generatori isolati.


def _validate_seed(seed: int) -> int:
    """Verifica che `seed` sia un intero non negativo valido (escludendo i booleani)."""
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError(f"seed must be an int (not bool), got {type(seed).__name__}.")
    if seed < 0:
        raise ValueError(f"seed must be non-negative, got {seed}.")
    return seed


def set_global_seed(seed: int) -> None:
    """Imposta i seed casuali globali di Python e NumPy per un'esecuzione riproducibile.

    Importante limitazione del runtime Python riguardo a `PYTHONHASHSEED`:
    Impostare `os.environ["PYTHONHASHSEED"]` a runtime NON modifica il seed di
    randomizzazione degli hash del processo interprete Python già in esecuzione.
    Si propaga solo ai processi figli avviati dopo questa chiamata. Per un pieno
    determinismo degli hash a livello di processo (es. ordine di iterazione di set/dict
    tra esecuzioni), `PYTHONHASHSEED` deve essere esportato nella shell prima di
    avviare Python (ad esempio: `PYTHONHASHSEED=42 uv run ...`).

    Nota:
    Questo modulo non contiene intenzionalmente alcun import o API di TensorFlow/Keras.
    """
    validated_seed = _validate_seed(seed)
    os.environ["PYTHONHASHSEED"] = str(validated_seed)
    random.seed(validated_seed)
    np.random.seed(validated_seed)


def create_rng(seed: int) -> np.random.Generator:
    """Crea un oggetto Generator NumPy isolato e deterministico."""
    validated_seed = _validate_seed(seed)
    return np.random.default_rng(validated_seed)
