"""
Costruzione dell'Encoder multi-sequenza MRI per l'architettura Autoencoder PCNSL.

L'Encoder riceve un tensore 3D `(batch, 4, 768)` prodotto da
`aggregate_sequences(..., strategy="tokens")` (le 4 sequenze MRI in ordine fisso
`[T1, T1gd, T2, Flair]`, già standardizzate per sequenza con z-score) e lo comprime
in un vettore latente compatto `z` di dimensione `(batch, latent_dim)`.

Supporta l'interruttore `attention_on`:
- `attention_on=True`: include un blocco Pre-LN Multi-Head Self-Attention tra i 4 token
  MRI prima della compressione, permettendo alle sequenze di scambiarsi informazione.
- `attention_on=False`: salta la self-attention e mantiene solo la trasformazione
  per-token (FFN), isolando in modo pulito il contributo dell'attention.
"""

from __future__ import annotations

import math
from typing import Any

from tensorflow import keras  # ty: ignore[missing-module-member]


# helper per garantire che il regolarizzatore L2 sia None se l2=0.0, altrimenti L2(l2)
def make_l2_regularizer(l2: float) -> keras.regularizers.Regularizer | None:
    """Restituisce un regolarizzatore L2 se `l2 > 0`, altrimenti None."""
    if l2 > 0.0:
        return keras.regularizers.L2(l2)
    return None


class SequencePositionalEmbedding(keras.layers.Layer):
    """Somma un embedding apprendibile distinto a ciascuna sequenza MRI (T1, T1gd, T2, Flair).

    Poiché la proiezione `Dense(d_model)` e la `MultiHeadAttention` sono condivise tra i
    token (e la self-attention è equivariante alle permutazioni), questo layer fornisce al
    modello l'identità della modalità MRI corrispondente a ciascuna delle 4 posizioni.
    """

    def __init__(self, num_sequences: int, d_model: int, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        if (
            isinstance(num_sequences, bool)
            or not isinstance(num_sequences, int)
            or num_sequences <= 0
        ):
            raise ValueError(
                f"num_sequences deve essere un intero > 0, ricevuto {num_sequences!r}."
            )
        if isinstance(d_model, bool) or not isinstance(d_model, int) or d_model <= 0:
            raise ValueError(
                f"d_model deve essere un intero > 0, ricevuto {d_model!r}."
            )
        self.num_sequences = num_sequences
        self.d_model = d_model
        self.pos_emb: Any = None

    def build(self, input_shape: Any) -> None:
        # Inizializzazione piccola (stddev=0.02) per non sovrastare
        # gli embedding normalizzati all'inizio del training:
        # gli output del LayerNormalization precedente hanno varianza = 1.0;
        # inizializzare l'embedding di sequenza con deviazione standard piccola
        # fa sì che all'epoca 0 il segnale non venga coperto dal rumore casuale.
        self.pos_emb = self.add_weight(
            name="sequence_embeddings",
            shape=(1, self.num_sequences, self.d_model),
            initializer=keras.initializers.RandomNormal(mean=0.0, stddev=0.02),
            trainable=True,
        )
        super().build(input_shape)

    def call(self, inputs: Any) -> Any:
        # Somma gli embedding di sequenza agli input:
        # (batch, 4, d_model) + (1, 4, d_model)
        return inputs + self.pos_emb

    def get_config(self) -> dict[str, Any]:
        config = super().get_config()
        config.update(
            {
                "num_sequences": self.num_sequences,
                "d_model": self.d_model,
            }
        )
        return config


# helper per validare gli argomenti dell'Encoder prima di costruirlo
def _validate_encoder_args(
    input_shape: tuple[int, int],
    d_model: int,
    latent_dim: int,
    attention_on: bool,
    num_heads: int,
    ff_multiplier: int,
    dropout: float,
    l2: float,
) -> tuple[int, int]:
    """Valida in modo esplicito gli iperparametri dell'Encoder prima di costruire il grafo."""
    if len(input_shape) != 2:
        raise ValueError(
            f"input_shape deve essere (n_sequences, n_features), ricevuto {input_shape!r}."
        )
    n_sequences, n_features = input_shape
    if n_sequences <= 0 or n_features <= 0:
        raise ValueError(f"Dimensioni di input_shape non valide: {input_shape!r}.")

    if isinstance(d_model, bool) or not isinstance(d_model, int) or d_model <= 0:
        raise ValueError(f"d_model deve essere un intero > 0, ricevuto {d_model!r}.")
    if (
        isinstance(latent_dim, bool)
        or not isinstance(latent_dim, int)
        or latent_dim <= 0
    ):
        raise ValueError(
            f"latent_dim deve essere un intero > 0, ricevuto {latent_dim!r}."
        )
    if not isinstance(attention_on, bool):
        raise ValueError(
            f"attention_on deve essere un booleano, ricevuto {attention_on!r}."
        )

    if attention_on:
        if (
            isinstance(num_heads, bool)
            or not isinstance(num_heads, int)
            or num_heads <= 0
        ):
            raise ValueError(
                f"num_heads deve essere un intero > 0, ricevuto {num_heads!r}."
            )
        if d_model % num_heads != 0:
            raise ValueError(
                f"d_model ({d_model}) deve essere divisibile per num_heads ({num_heads})."
            )

    if (
        isinstance(ff_multiplier, bool)
        or not isinstance(ff_multiplier, int)
        or ff_multiplier <= 0
    ):
        raise ValueError(
            f"ff_multiplier deve essere un intero > 0, ricevuto {ff_multiplier!r}."
        )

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


def build_encoder(
    input_shape: tuple[int, int] = (4, 768),
    d_model: int = 128,
    latent_dim: int = 32,
    attention_on: bool = True,
    num_heads: int = 4,
    ff_multiplier: int = 2,
    dropout: float = 0.2,
    l2: float = 1e-4,
    latent_activation: str | None = None,
    name: str = "mri_encoder",
) -> keras.Model:
    """Costruisce l'Encoder multi-sequenza che mappa `(batch, 4, 768) -> (batch, latent_dim)`.

    Parameters:
        input_shape: Forma del singolo campione senza batch, di default `(4, 768)`.
        d_model: Dimensione interna di ciascun token MRI dopo la proiezione iniziale.
        latent_dim: Dimensione `k` del vettore latente di bottleneck `z` (es. 16, 32, 64).
        attention_on: Se True applica Multi-Head Self-Attention tra le 4 sequenze;
            se False elabora ciascuna sequenza indipendentemente (ablazione Attention OFF).
        num_heads: Numero di teste di attention (usato solo se `attention_on=True`).
        ff_multiplier: Fattore di espansione del blocco Feed-Forward (`ff_dim = ff_multiplier * d_model`).
        dropout: Tasso di dropout applicato nei blocchi residui e prima del bottleneck.
        l2: Coefficiente di regolarizzazione L2 sui pesi dei layer densi e di attention.
        latent_activation: Attivazione del layer latente finale. Di default `None` (lineare),
            così `z` può assumere liberamente valori positivi e negativi sia per il Decoder
            sia per il classificatore MLP.
        name: Nome del modello Keras restituito.

    Returns:
        Un `keras.Model` con input `(batch, n_sequences, n_features)` e output `(batch, latent_dim)`.


    Structure example (con `latent_dim=32`, `d_model=128`, `ff_multiplier=2`, `num_heads=4`):

    ========================= attention_on=False =========================
        Model: "mri_encoder"
        ┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━┓
        ┃ Layer (type)                  ┃ Output Shape              ┃         Param # ┃ Connected to               ┃
        ┡━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━━━━━┩
        │ mri_tokens_input (InputLayer) │ (None, 4, 768)            │               0 │ -                          │
        ├───────────────────────────────┼───────────────────────────┼─────────────────┼────────────────────────────┤
        │ token_projection (Dense)      │ (None, 4, 128)            │          98,304 │ mri_tokens_input[0][0]     │
        ├───────────────────────────────┼───────────────────────────┼─────────────────┼────────────────────────────┤
        │ token_projection_ln           │ (None, 4, 128)            │             256 │ token_projection[0][0]     │
        │ (LayerNormalization)          │                           │                 │                            │
        ├───────────────────────────────┼───────────────────────────┼─────────────────┼────────────────────────────┤
        │ sequence_pos_embedding        │ (None, 4, 128)            │             512 │ token_projection_ln[0][0]  │
        │ (SequencePositionalEmbedding) │                           │                 │                            │
        ├───────────────────────────────┼───────────────────────────┼─────────────────┼────────────────────────────┤
        │ embedding_dropout (Dropout)   │ (None, 4, 128)            │               0 │ sequence_pos_embedding[0]… │
        ├───────────────────────────────┼───────────────────────────┼─────────────────┼────────────────────────────┤
        │ ffn_pre_ln                    │ (None, 4, 128)            │             256 │ embedding_dropout[0][0]    │
        │ (LayerNormalization)          │                           │                 │                            │
        ├───────────────────────────────┼───────────────────────────┼─────────────────┼────────────────────────────┤
        │ ffn_expand (Dense)            │ (None, 4, 256)            │          33,024 │ ffn_pre_ln[0][0]           │
        ├───────────────────────────────┼───────────────────────────┼─────────────────┼────────────────────────────┤
        │ ffn_inner_dropout (Dropout)   │ (None, 4, 256)            │               0 │ ffn_expand[0][0]           │
        ├───────────────────────────────┼───────────────────────────┼─────────────────┼────────────────────────────┤
        │ ffn_project (Dense)           │ (None, 4, 128)            │          32,896 │ ffn_inner_dropout[0][0]    │
        ├───────────────────────────────┼───────────────────────────┼─────────────────┼────────────────────────────┤
        │ ffn_residual_dropout          │ (None, 4, 128)            │               0 │ ffn_project[0][0]          │
        │ (Dropout)                     │                           │                 │                            │
        ├───────────────────────────────┼───────────────────────────┼─────────────────┼────────────────────────────┤
        │ ffn_residual_add (Add)        │ (None, 4, 128)            │               0 │ embedding_dropout[0][0],   │
        │                               │                           │                 │ ffn_residual_dropout[0][0] │
        ├───────────────────────────────┼───────────────────────────┼─────────────────┼────────────────────────────┤
        │ pre_bottleneck_ln             │ (None, 4, 128)            │             256 │ ffn_residual_add[0][0]     │
        │ (LayerNormalization)          │                           │                 │                            │
        ├───────────────────────────────┼───────────────────────────┼─────────────────┼────────────────────────────┤
        │ flatten_tokens (Flatten)      │ (None, 512)               │               0 │ pre_bottleneck_ln[0][0]    │
        ├───────────────────────────────┼───────────────────────────┼─────────────────┼────────────────────────────┤
        │ bottleneck_dropout (Dropout)  │ (None, 512)               │               0 │ flatten_tokens[0][0]       │
        ├───────────────────────────────┼───────────────────────────┼─────────────────┼────────────────────────────┤
        │ latent_z (Dense)              │ (None, 32)                │          16,416 │ bottleneck_dropout[0][0]   │
        └───────────────────────────────┴───────────────────────────┴─────────────────┴────────────────────────────┘

        ========================= attention_on=True =========================
        Model: "mri_encoder"
        ┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━┓
        ┃ Layer (type)                  ┃ Output Shape              ┃         Param # ┃ Connected to               ┃
        ┡━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━━━━━┩
        │ mri_tokens_input (InputLayer) │ (None, 4, 768)            │               0 │ -                          │
        ├───────────────────────────────┼───────────────────────────┼─────────────────┼────────────────────────────┤
        │ token_projection (Dense)      │ (None, 4, 128)            │          98,304 │ mri_tokens_input[0][0]     │
        ├───────────────────────────────┼───────────────────────────┼─────────────────┼────────────────────────────┤
        │ token_projection_ln           │ (None, 4, 128)            │             256 │ token_projection[0][0]     │
        │ (LayerNormalization)          │                           │                 │                            │
        ├───────────────────────────────┼───────────────────────────┼─────────────────┼────────────────────────────┤
        │ sequence_pos_embedding        │ (None, 4, 128)            │             512 │ token_projection_ln[0][0]  │
        │ (SequencePositionalEmbedding) │                           │                 │                            │
        ├───────────────────────────────┼───────────────────────────┼─────────────────┼────────────────────────────┤
        │ embedding_dropout (Dropout)   │ (None, 4, 128)            │               0 │ sequence_pos_embedding[0]… │
        ├───────────────────────────────┼───────────────────────────┼─────────────────┼────────────────────────────┤
        │ attn_pre_ln                   │ (None, 4, 128)            │             256 │ embedding_dropout[0][0]    │
        │ (LayerNormalization)          │                           │                 │                            │
        ├───────────────────────────────┼───────────────────────────┼─────────────────┼────────────────────────────┤
        │ mri_self_attention            │ (None, 4, 128)            │          66,048 │ attn_pre_ln[0][0],         │
        │ (MultiHeadAttention)          │                           │                 │ attn_pre_ln[0][0]          │
        ├───────────────────────────────┼───────────────────────────┼─────────────────┼────────────────────────────┤
        │ attn_residual_dropout         │ (None, 4, 128)            │               0 │ mri_self_attention[0][0]   │
        │ (Dropout)                     │                           │                 │                            │
        ├───────────────────────────────┼───────────────────────────┼─────────────────┼────────────────────────────┤
        │ attn_residual_add (Add)       │ (None, 4, 128)            │               0 │ embedding_dropout[0][0],   │
        │                               │                           │                 │ attn_residual_dropout[0][… │
        ├───────────────────────────────┼───────────────────────────┼─────────────────┼────────────────────────────┤
        │ ffn_pre_ln                    │ (None, 4, 128)            │             256 │ attn_residual_add[0][0]    │
        │ (LayerNormalization)          │                           │                 │                            │
        ├───────────────────────────────┼───────────────────────────┼─────────────────┼────────────────────────────┤
        │ ffn_expand (Dense)            │ (None, 4, 256)            │          33,024 │ ffn_pre_ln[0][0]           │
        ├───────────────────────────────┼───────────────────────────┼─────────────────┼────────────────────────────┤
        │ ffn_inner_dropout (Dropout)   │ (None, 4, 256)            │               0 │ ffn_expand[0][0]           │
        ├───────────────────────────────┼───────────────────────────┼─────────────────┼────────────────────────────┤
        │ ffn_project (Dense)           │ (None, 4, 128)            │          32,896 │ ffn_inner_dropout[0][0]    │
        ├───────────────────────────────┼───────────────────────────┼─────────────────┼────────────────────────────┤
        │ ffn_residual_dropout          │ (None, 4, 128)            │               0 │ ffn_project[0][0]          │
        │ (Dropout)                     │                           │                 │                            │
        ├───────────────────────────────┼───────────────────────────┼─────────────────┼────────────────────────────┤
        │ ffn_residual_add (Add)        │ (None, 4, 128)            │               0 │ attn_residual_add[0][0],   │
        │                               │                           │                 │ ffn_residual_dropout[0][0] │
        ├───────────────────────────────┼───────────────────────────┼─────────────────┼────────────────────────────┤
        │ pre_bottleneck_ln             │ (None, 4, 128)            │             256 │ ffn_residual_add[0][0]     │
        │ (LayerNormalization)          │                           │                 │                            │
        ├───────────────────────────────┼───────────────────────────┼─────────────────┼────────────────────────────┤
        │ flatten_tokens (Flatten)      │ (None, 512)               │               0 │ pre_bottleneck_ln[0][0]    │
        ├───────────────────────────────┼───────────────────────────┼─────────────────┼────────────────────────────┤
        │ bottleneck_dropout (Dropout)  │ (None, 512)               │               0 │ flatten_tokens[0][0]       │
        ├───────────────────────────────┼───────────────────────────┼─────────────────┼────────────────────────────┤
        │ latent_z (Dense)              │ (None, 32)                │          16,416 │ bottleneck_dropout[0][0]   │
        └───────────────────────────────┴───────────────────────────┴─────────────────┴────────────────────────────┘


    """
    n_sequences, n_features = _validate_encoder_args(
        input_shape=input_shape,
        d_model=d_model,
        latent_dim=latent_dim,
        attention_on=attention_on,
        num_heads=num_heads,
        ff_multiplier=ff_multiplier,
        dropout=dropout,
        l2=l2,
    )

    # Input: 4 token MRI nell'ordine fisso [T1, T1gd, T2, Flair]
    inputs = keras.Input(shape=(n_sequences, n_features), name="mri_tokens_input")

    # seguo l'ordine dei passi scritti in autoencoder.md giusto per chiarezza

    # 1. Proiezione condivisa per token: (batch, 4, 768) -> (batch, 4, d_model)
    # In Keras, Dense su un tensore 3D applica la stessa matrice W all'ultimo asse di tutti i 4 token.
    x = keras.layers.Dense(
        d_model,
        activation=None,
        use_bias=False,
        kernel_regularizer=make_l2_regularizer(l2),
        name="token_projection",
    )(inputs)
    # epsilon è piccolo per evitare divisione per zero in caso di varianza nulla (batch costante).
    x = keras.layers.LayerNormalization(epsilon=1e-6, name="token_projection_ln")(x)

    # 2. Aggiungiamo l'embedding di posizione: (batch, 4, d_model) -> (batch, 4, d_model)
    x = SequencePositionalEmbedding(
        num_sequences=n_sequences,
        d_model=d_model,
        name="sequence_pos_embedding",
    )(x)
    if dropout > 0.0:
        x = keras.layers.Dropout(dropout, name="embedding_dropout")(x)

    # 3. Blocco di elaborazione con Multi-Head Self-Attention (solo se attention_on=True)
    if attention_on:
        key_dim = d_model // num_heads
        attn_in = keras.layers.LayerNormalization(epsilon=1e-6, name="attn_pre_ln")(x)
        attn_out = keras.layers.MultiHeadAttention(
            num_heads=num_heads,
            key_dim=key_dim,
            dropout=dropout,
            kernel_regularizer=make_l2_regularizer(l2),
            name="mri_self_attention",
        )(attn_in, attn_in)
        if dropout > 0.0:
            attn_out = keras.layers.Dropout(dropout, name="attn_residual_dropout")(
                attn_out
            )
        x = keras.layers.Add(name="attn_residual_add")([x, attn_out])

    # Feed-Forward per-token con connessione residua (presente in entrambe le varianti)
    # Opera su ogni sequenza separatamente: l'unica differenza tra ON e OFF è la self-attention.
    ff_dim = d_model * ff_multiplier
    ffn_in = keras.layers.LayerNormalization(epsilon=1e-6, name="ffn_pre_ln")(x)
    ffn_out = keras.layers.Dense(
        ff_dim,
        activation="gelu",
        kernel_regularizer=make_l2_regularizer(l2),
        name="ffn_expand",
    )(ffn_in)
    if dropout > 0.0:
        ffn_out = keras.layers.Dropout(dropout, name="ffn_inner_dropout")(ffn_out)
    ffn_out = keras.layers.Dense(
        d_model,
        activation=None,
        kernel_regularizer=make_l2_regularizer(l2),
        name="ffn_project",
    )(ffn_out)
    if dropout > 0.0:
        ffn_out = keras.layers.Dropout(dropout, name="ffn_residual_dropout")(ffn_out)
    x = keras.layers.Add(name="ffn_residual_add")([x, ffn_out])

    # 4. Compressione ordinata nel collo di bottiglia latente z
    # Flatten preserva l'ordine delle 4 sequenze: (batch, 4, d_model) -> (batch, 4 * d_model)
    x = keras.layers.LayerNormalization(epsilon=1e-6, name="pre_bottleneck_ln")(x)
    x = keras.layers.Flatten(name="flatten_tokens")(x)
    if dropout > 0.0:
        x = keras.layers.Dropout(dropout, name="bottleneck_dropout")(x)

    # Spazio latente compatto z: (batch, latent_dim)
    latent_z = keras.layers.Dense(
        latent_dim,
        activation=latent_activation,
        kernel_regularizer=make_l2_regularizer(l2),
        name="latent_z",
    )(x)

    return keras.Model(inputs=inputs, outputs=latent_z, name=name)
