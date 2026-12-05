"""
Assemblaggio dell'architettura Autoencoder a due fasi per PCNSL.

Questo modulo collega l'Encoder (`src/models/encoder.py`) e il Decoder
(`src/models/decoder.py`) e definisce i due modelli Keras usati nelle due fasi:

1. **Fase 1 — Pre-training non supervisionato (`build_autoencoder_phase1`):**
   collega `X -> Encoder -> z -> Decoder -> X_hat` e compila il modello con
   loss MSE di ricostruzione sui token MRI `(batch, 4, 768)`.
2. **Fase 2 — Classificazione supervisionata (`build_classifier_phase2`):**
   riusa lo stesso `encoder` addestrato in Fase 1 (congelato o in fine-tuning),
   scarta il `decoder` e aggancia una testa MLP multi-output con le stesse uscite
   sigmoidee della baseline (`OS_1y`, `PFS_1y`), compilata con Binary Cross-Entropy.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, TypeGuard

from tensorflow import keras  # ty: ignore[missing-module-member]

from src.models.decoder import build_decoder
from src.models.encoder import build_encoder, make_l2_regularizer
from src.models.model import check_input_compatibility, check_target_compatibility

__all__ = [
    "Phase1Models",
    "build_autoencoder_phase1",
    "build_classifier_phase2",
    "check_input_compatibility",
    "check_target_compatibility",
]

_OPTIMIZERS = {
    "adam": keras.optimizers.Adam,
    "rmsprop": keras.optimizers.RMSprop,
}


@dataclass(frozen=True)
class Phase1Models:
    """Contenitore dei tre modelli Keras della Fase 1 con pesi condivisi.

    `autoencoder` contiene `encoder` e `decoder` come sottomodelli: addestrare
    `autoencoder.fit(...)` aggiorna automaticamente i pesi di `encoder`, che
    può poi essere passato direttamente a `build_classifier_phase2(bundle.encoder, ...)`.
    """

    autoencoder: keras.Model
    encoder: keras.Model
    decoder: keras.Model


def _is_positive_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _is_number(value: Any) -> TypeGuard[int | float]:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _build_optimizer(
    optimizer_name: str,
    learning_rate: float,
    clipnorm: float | None = None,
) -> keras.optimizers.Optimizer:
    """Valida e costruisce l'ottimizzatore Keras."""
    if optimizer_name not in _OPTIMIZERS:
        raise ValueError(
            f"optimizer deve essere uno tra {sorted(_OPTIMIZERS)}, ricevuto {optimizer_name!r}."
        )
    if not _is_number(learning_rate) or float(learning_rate) <= 0.0:
        raise ValueError(
            f"learning_rate deve essere un numero > 0, ricevuto {learning_rate!r}."
        )

    kwargs: dict[str, Any] = {"learning_rate": float(learning_rate)}
    if clipnorm is not None:
        if not _is_number(clipnorm) or float(clipnorm) <= 0.0:
            raise ValueError(
                f"clipnorm deve essere None o un numero > 0, ricevuto {clipnorm!r}."
            )
        kwargs["clipnorm"] = float(clipnorm)

    return _OPTIMIZERS[optimizer_name](**kwargs)


def build_autoencoder_phase1(
    input_shape: tuple[int, int] = (4, 768),
    d_model: int = 128,
    latent_dim: int = 32,
    attention_on: bool = True,
    num_heads: int = 4,
    ff_multiplier: int = 2,
    encoder_dropout: float = 0.2,
    decoder_dropout: float = 0.2,
    l2: float = 1e-4,
    latent_activation: str | None = None,
    optimizer: str = "adam",
    learning_rate: float = 1e-3,
    clipnorm: float | None = 1.0,
    seed: int | None = None,
    name: str = "mri_autoencoder_phase1",
) -> Phase1Models:
    """Costruisce e compila l'Autoencoder completo per la Fase 1 (MSE).

    Parameters:
        input_shape: Forma del singolo campione `(n_sequences, n_features)`, default `(4, 768)`.
        d_model: Dimensione interna di ciascun token MRI in Encoder e Decoder.
        latent_dim: Dimensione `k` del collo di bottiglia latente `z`.
        attention_on: Interruttore di ablazione Self-Attention nell'Encoder.
        num_heads: Numero di teste di attention (usato solo se `attention_on=True`).
        ff_multiplier: Fattore di espansione del blocco FFN nell'Encoder.
        encoder_dropout: Tasso di dropout nell'Encoder.
        decoder_dropout: Tasso di dropout nel Decoder.
        l2: Coefficiente di regolarizzazione L2 condiviso tra Encoder e Decoder.
        latent_activation: Attivazione del layer latente `z` (default `None`, lineare).
        optimizer: Ottimizzatore (`"adam"` o `"rmsprop"`).
        learning_rate: Learning rate della Fase 1.
        clipnorm: Soglia opzionale di gradient clipping per stabilizzare la MSE (default `1.0`).
        seed: Seed opzionale per inizializzazione riproducibile dei pesi.
        name: Nome del modello Autoencoder restituito.

    Returns:
        Un `Phase1Models(autoencoder, encoder, decoder)` con `autoencoder` già compilato
        con `loss="mse"`.
    """
    if seed is not None:
        keras.utils.set_random_seed(seed)

    encoder = build_encoder(
        input_shape=input_shape,
        d_model=d_model,
        latent_dim=latent_dim,
        attention_on=attention_on,
        num_heads=num_heads,
        ff_multiplier=ff_multiplier,
        dropout=encoder_dropout,
        l2=l2,
        latent_activation=latent_activation,
        name="mri_encoder",
    )
    decoder = build_decoder(
        latent_dim=latent_dim,
        output_shape=input_shape,
        d_model=d_model,
        dropout=decoder_dropout,
        l2=l2,
        name="mri_decoder",
    )

    inputs = keras.Input(shape=input_shape, name="ae_mri_tokens_input")
    latent_z = encoder(inputs)
    reconstructed = decoder(latent_z)

    autoencoder = keras.Model(inputs=inputs, outputs=reconstructed, name=name)
    opt = _build_optimizer(
        optimizer_name=optimizer,
        learning_rate=learning_rate,
        clipnorm=clipnorm,
    )
    autoencoder.compile(optimizer=opt, loss="mse")

    return Phase1Models(
        autoencoder=autoencoder,
        encoder=encoder,
        decoder=decoder,
    )


def build_classifier_phase2(
    encoder: keras.Model,
    targets: Sequence[str] = ("OS_1y", "PFS_1y"),
    hidden_units: Sequence[int] = (32,),
    activation: str = "relu",
    dropout: float = 0.3,
    l2: float = 1e-3,
    freeze_encoder: bool = True,
    optimizer: str = "adam",
    learning_rate: float = 1e-3,
    loss_weights: Mapping[str, float] | None = None,
    clipnorm: float | None = None,
    seed: int | None = None,
    name: str = "mri_ae_classifier_phase2",
) -> keras.Model:
    """Costruisce e compila il classificatore multi-output per la Fase 2 (BCE).

    Riusa lo stesso oggetto `encoder` addestrato in Fase 1:
    - Se `freeze_encoder=True`: blocca i pesi dell'encoder (`encoder.trainable = False`)
      e lo invoca con `training=False`, così i layer di Dropout interni all'encoder
      rimangono spenti e le rappresentazioni `z` sono stabili durante il training della testa MLP.
    - Se `freeze_encoder=False`: lascia l'encoder addestrabile (fine-tuning end-to-end,
      consigliato con `learning_rate` ridotto, es. `1e-4`).

    Parameters:
        encoder: Modello `keras.Model` restituito dalla Fase 1 (`bundle.encoder`).
        targets: Nomi delle uscite binarie (default `("OS_1y", "PFS_1y")`).
        hidden_units: Lista/tupla delle unità dei layer nascosti della testa MLP
            (lista vuota = classificatore lineare su `z`).
        activation: Funzione di attivazione dei layer nascosti della testa MLP.
        dropout: Tasso di dropout applicato nella testa MLP.
        l2: Coefficiente di regolarizzazione L2 sui layer della testa MLP.
        freeze_encoder: Se True congela l'encoder; se False abilita il fine-tuning.
        optimizer: Ottimizzatore (`"adam"` o `"rmsprop"`).
        learning_rate: Learning rate della Fase 2.
        loss_weights: Dizionario opzionale `{target: peso}`. Se `None`, usa `1.0` per ogni target.
        clipnorm: Soglia opzionale di gradient clipping.
        seed: Seed opzionale per inizializzare i pesi della sola testa MLP in modo riproducibile.
        name: Nome del modello classificatore restituito.

    Returns:
        Un `keras.Model` compilato con input `(batch, n_sequences, n_features)` e output
        a dizionario `{target: (batch, 1)}` compatibile con `predict_probabilities` e `metrics.py`.
    """
    target_list = list(targets)
    if not target_list or len(set(target_list)) != len(target_list):
        raise ValueError(
            f"targets deve contenere nomi non vuoti e unici, ricevuto {targets!r}."
        )
    if not isinstance(freeze_encoder, bool):
        raise ValueError(
            f"freeze_encoder deve essere un booleano, ricevuto {freeze_encoder!r}."
        )

    hidden_list = list(hidden_units)
    if not all(_is_positive_int(u) for u in hidden_list):
        raise ValueError(
            f"hidden_units deve contenere solo interi > 0, ricevuto {hidden_units!r}."
        )

    if not isinstance(activation, str):
        raise ValueError(
            f"activation deve essere una stringa, ricevuto {activation!r}."
        )
    try:
        keras.activations.get(activation)
    except (ValueError, TypeError) as exc:
        raise ValueError(
            f"Funzione di attivazione sconosciuta: {activation!r}."
        ) from exc

    if not _is_number(dropout) or not 0.0 <= float(dropout) < 1.0:
        raise ValueError(f"dropout deve essere in [0.0, 1.0), ricevuto {dropout!r}.")
    if not _is_number(l2) or float(l2) < 0.0:
        raise ValueError(f"l2 deve essere >= 0.0, ricevuto {l2!r}.")

    if loss_weights is None:
        resolved_weights = {target: 1.0 for target in target_list}
    else:
        if not isinstance(loss_weights, Mapping) or set(loss_weights) != set(
            target_list
        ):
            raise ValueError(
                f"loss_weights deve avere esattamente una voce per target {target_list}, "
                f"ricevuto {loss_weights!r}."
            )
        if not all(_is_number(w) and float(w) > 0.0 for w in loss_weights.values()):
            raise ValueError(
                f"loss_weights deve contenere numeri > 0, ricevuto {loss_weights!r}."
            )
        resolved_weights = {
            target: float(loss_weights[target]) for target in target_list
        }

    encoder_input_shape = tuple(encoder.inputs[0].shape)[1:]
    if len(encoder_input_shape) != 2 or not all(
        _is_positive_int(d) for d in encoder_input_shape
    ):
        raise ValueError(
            "L'encoder deve avere input 2D fisso (n_sequences, n_features), "
            f"trovato {encoder_input_shape!r}."
        )

    # Congela o sblocca l'encoder PRIMA della compilazione del classificatore
    encoder.trainable = not freeze_encoder

    if seed is not None:
        keras.utils.set_random_seed(seed)

    inputs = keras.Input(
        shape=(int(encoder_input_shape[0]), int(encoder_input_shape[1])),
        name="clf_mri_tokens_input",
    )

    # Con encoder congelato forziamo training=False così il Dropout interno all'encoder
    # non introduce rumore casuale sulle feature latenti z durante il fit della testa MLP.
    x = encoder(inputs, training=False) if freeze_encoder else encoder(inputs)

    for i, units in enumerate(hidden_list, start=1):
        x = keras.layers.Dense(
            units,
            activation=activation,
            kernel_regularizer=make_l2_regularizer(float(l2)),
            name=f"clf_hidden_{i}",
        )(x)
        if float(dropout) > 0.0:
            x = keras.layers.Dropout(float(dropout), name=f"clf_dropout_{i}")(x)

    # Stessa interfaccia a dizionario della baseline MLP in src/models/model.py
    outputs = {
        target: keras.layers.Dense(
            1,
            activation="sigmoid",
            kernel_regularizer=make_l2_regularizer(float(l2)),
            name=target,
        )(x)
        for target in target_list
    }

    classifier = keras.Model(inputs=inputs, outputs=outputs, name=name)
    opt = _build_optimizer(
        optimizer_name=optimizer,
        learning_rate=learning_rate,
        clipnorm=clipnorm,
    )
    classifier.compile(
        optimizer=opt,
        loss={target: "binary_crossentropy" for target in target_list},
        loss_weights=resolved_weights,
    )
    return classifier
