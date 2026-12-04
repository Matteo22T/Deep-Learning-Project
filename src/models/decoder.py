"""
Costruzione del Decoder per l'architettura Autoencoder PCNSL (Fase 1, non supervisionata).

Il Decoder fa il percorso inverso dell'Encoder: riceve il vettore latente
`z` di forma `(batch, latent_dim)` e ricostruisce i 4 token MRI originali
`(batch, 4, 768)` nell'ordine fisso `[T1, T1gd, T2, Flair]`.

Viene addestrato insieme all'Encoder minimizzando l'errore di ricostruzione
MSE(X, X_hat) e poi scartato nella Fase 2, dove a `z` si collega il classificatore.

Nota: i dati in ingresso all'autoencoder sono standardizzati con z-score per
sequenza (media 0, varianza 1 sul training). Un decoder che restituisse sempre 0
otterrebbe quindi MSE ~ 1.0: è il riferimento per capire se la ricostruzione
ha imparato qualcosa (MSE < 1) oppure no.
"""

from __future__ import annotations

import math

from tensorflow import keras  # ty: ignore[missing-module-member]

# Il layer e l'helper L2 vengono riusati dall'encoder, così le due metà
# dell'autoencoder seguono le stesse convenzioni (e potranno essere unite in
# autoencoder.py senza duplicazioni).
from src.models.encoder import SequencePositionalEmbedding, _make_l2_regularizer


def _is_positive_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


# helper per validare gli argomenti del Decoder prima di costruirlo
def _validate_decoder_args(
    latent_dim: int,
    output_shape: tuple[int, int],
    d_model: int,
    dropout: float,
    l2: float,
) -> tuple[int, int]:
    """Valida in modo esplicito gli iperparametri del Decoder prima di costruire il grafo.

    Returns:
        `(n_sequences, n_features)` letti da `output_shape`, es. `(4, 768)`.
    """
    if not _is_positive_int(latent_dim):
        raise ValueError(
            f"latent_dim deve essere un intero > 0, ricevuto {latent_dim!r}."
        )

    if not isinstance(output_shape, (tuple, list)) or len(output_shape) != 2:
        raise ValueError(
            f"output_shape deve essere (n_sequences, n_features), ricevuto {output_shape!r}."
        )
    n_sequences, n_features = output_shape
    if not _is_positive_int(n_sequences) or not _is_positive_int(n_features):
        raise ValueError(
            f"Dimensioni di output_shape non valide (servono interi > 0): {output_shape!r}."
        )

    if not _is_positive_int(d_model):
        raise ValueError(f"d_model deve essere un intero > 0, ricevuto {d_model!r}.")

    if (
        isinstance(dropout, bool)
        or not isinstance(dropout, (int, float))
        or not math.isfinite(float(dropout))
        or not 0.0 <= float(dropout) < 1.0
    ):
        raise ValueError(f"dropout deve essere in [0.0, 1.0), ricevuto {dropout!r}.")

    if (
        isinstance(l2, bool)
        or not isinstance(l2, (int, float))
        or not math.isfinite(float(l2))
        or float(l2) < 0.0
    ):
        raise ValueError(f"l2 deve essere >= 0.0, ricevuto {l2!r}.")

    return int(n_sequences), int(n_features)


def build_decoder(
    latent_dim: int = 32,
    output_shape: tuple[int, int] = (4, 768),
    d_model: int = 128,
    dropout: float = 0.2,
    l2: float = 1e-4,
    name: str = "mri_decoder",
) -> keras.Model:
    """Costruisce il Decoder che mappa `(batch, latent_dim) -> (batch, 4, 768)`.

    Parameters:
        latent_dim: Dimensione `k` del vettore latente `z` in ingresso. Deve essere
            uguale al `latent_dim` dell'Encoder a cui il Decoder viene collegato.
        output_shape: Forma del singolo campione ricostruito senza batch, di default
            `(4, 768)` (4 sequenze MRI x 768 feature BrainIAC).
        d_model: Dimensione interna di ciascun token prima della proiezione finale.
        dropout: Tasso di dropout applicato dopo l'espansione di `z`.
        l2: Coefficiente di regolarizzazione L2 sui pesi dei layer densi.
        name: Nome del modello Keras restituito.

    Returns:
        Un `keras.Model` con input `(batch, latent_dim)` e output
        `(batch, n_sequences, n_features)`.

    Structure example (con `latent_dim=32`, `d_model=128`, `output_shape=(4, 768)`):

        Model: "mri_decoder"
        ┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━┓
        ┃ Layer (type)                         ┃ Output Shape     ┃     Param # ┃
        ┡━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━┩
        │ latent_z_input (InputLayer)          │ (None, 32)       │           0 │
        │ latent_expand (Dense, GELU)          │ (None, 512)      │      16,896 │
        │ expand_dropout (Dropout)             │ (None, 512)      │           0 │
        │ unflatten_tokens (Reshape)           │ (None, 4, 128)   │           0 │
        │ decoder_sequence_pos_embedding       │ (None, 4, 128)   │         512 │
        │ (SequencePositionalEmbedding)        │                  │             │
        │ token_reconstruction (Dense, linear) │ (None, 4, 768)   │      99,072 │
        └──────────────────────────────────────┴──────────────────┴─────────────┘
        Totale: 116,480 parametri
    """
    n_sequences, n_features = _validate_decoder_args(
        latent_dim=latent_dim,
        output_shape=output_shape,
        d_model=d_model,
        dropout=dropout,
        l2=l2,
    )

    # Input: il vettore latente z prodotto dall'Encoder
    inputs = keras.Input(shape=(latent_dim,), name="latent_z_input")

    # 1. Espansione: (batch, latent_dim) -> (batch, n_sequences * d_model)
    # z esce lineare dall'Encoder, quindi qui usiamo GELU per reintrodurre la non-linearità,
    # altrimenti l'espansione e proiezione finale collasserebbero in un'unica mappa lineare.
    x = keras.layers.Dense(
        n_sequences * d_model,
        activation="gelu",
        kernel_regularizer=_make_l2_regularizer(l2),
        name="latent_expand",
    )(inputs)
    if dropout > 0.0:
        x = keras.layers.Dropout(dropout, name="expand_dropout")(x)

    # 2. Reshape: (batch, n_sequences * d_model) -> (batch, n_sequences, d_model)
    # Non cambia i valori, li riorganizza: i primi d_model numeri diventano il token
    # T1, i successivi T1gd, ecc. È l'inverso esatto del Flatten dell'Encoder, che
    # usa lo stesso ordine, quindi ogni token ritorna nella sua posizione.
    x = keras.layers.Reshape((n_sequences, d_model), name="unflatten_tokens")(x)

    # 3. Embedding di sequenza: (batch, n_sequences, d_model) -> stessa forma
    # Somma a ogni token un vettore apprendibile della sua modalità MRI. Il Decoder ha
    # il proprio embedding, separato da quello dell'Encoder; in questo modo, quando nella Fase 2
    # il Decoder viene scartato, i pesi dell'Encoder non vengono toccati.
    x = SequencePositionalEmbedding(
        num_sequences=n_sequences,
        d_model=d_model,
        name="decoder_sequence_pos_embedding",
    )(x)

    # 4. Proiezione finale: (batch, n_sequences, d_model) -> (batch, n_sequences, n_features)
    # Dense su un tensore 3D usa la stessa matrice per tutti i token (simmetrico alla
    # token_projection dell'Encoder). Attivazione lineare: i valori z-score da
    # ricostruire sono reali senza limiti (es. -2.3 o +1.7), una sigmoid li
    # costringerebbe in (0, 1).
    outputs = keras.layers.Dense(
        n_features,
        activation=None,
        kernel_regularizer=_make_l2_regularizer(l2),
        name="token_reconstruction",
    )(x)

    return keras.Model(inputs=inputs, outputs=outputs, name=name)
