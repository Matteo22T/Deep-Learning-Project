# Architettura del modello Autoencoder + MLP

## Schema architetturale

```text
Input X: (batch, 4, 768)
[4 token MRI in ordine fisso: T1, T1gd, T2, Flair]
   |
   v
+----------------------------------------------------------------------+
|                               ENCODER                                |
|                                                                      |
|  1. Proiezione condivisa per token: Dense(d_model) + LayerNorm      |
|     -> (batch, 4, d_model)          [es. d_model = 128]             |
|                                                                      |
|  2. Sequence Embedding apprendibile: + Embedding(4, d_model)        |
|     -> (batch, 4, d_model)          [distingue T1, T1gd, T2, Flair] |
|                                                                      |
|  3. Blocco di elaborazione (interruttore di ablazione):             |
|     +-- Attention ON : MultiHeadAttention(heads=4) + Res + LN + FFN |
|     +-- Attention OFF: FFN per-token (nessuno scambio tra sequenze) |
|     -> (batch, 4, d_model)                                          |
|                                                                      |
|  4. Compressione nel collo di bottiglia:                            |
|     Flatten -> (batch, 4 * d_model) -> Dense(k, activation="gelu")  |
|     -> Spazio latente z: (batch, k) [es. k in {16, 32, 64}]         |
+-------------------------------+--------------------------------------+
                                |
             +------------------+------------------+
             |                                     |
             v                                     v
+----------------------------+      +----------------------------------+
|     FASE 1: DECODER        |      |   FASE 2: CLASSIFICATORE MLP     |
| (Non supervisionata - MSE) |      |    (Supervisionata - BCE)        |
|                            |      |                                  |
| Dense(4 * d_model) + GELU  |      | (Encoder congelato o fine-tuned) |
| Reshape -> (batch, 4, d)   |      | Dense(h1) + Dropout + L2         |
| + Sequence Embedding       |      | Dense(h2) + Dropout + L2 (opz.)  |
| Dense(768, linear)         |      |                                  |
|                            |      | +-- Dense(1, sigmoid) -> "OS_1y" |
| -> X_hat: (batch, 4, 768)  |      | +-- Dense(1, sigmoid) -> "PFS_1y"|
|                            |      |                                  |
| Loss: MSE(X, X_hat)        |      | Loss: BCE("OS_1y") + BCE("PFS_1y")|
+----------------------------+      +----------------------------------+
```

## Spiegazione dell'architettura

### INPUT

`(batch, 4, 768)` è la rappresentazione tokenizzata dei 4 token MRI (T1, T1gd, T2, Flair) dopo la proiezione condivisa e l'embedding di posizione.

- `batch`: numero di pazienti processati insieme.
- `4`: numero di token MRI.
- `768`: dimensione del vettore di embedding per ciascun token.

### 1. Proiezione condivisa per token

Un Dense layer condiviso tra i 4 token trasforma ognuno di essi in un embedding di dimensione `d_model` (es. 128).

Dopodiché, un `LayerNorm` stabilizza il training normalizzando ogni token con media 0 e deviazione standard 1, rendendo i valori compatibili tra token.

### 2. Sequence Embedding

`Sequence Embedding` è un layer che somma un embedding di posizione `(4, d_model)` a ciascun token e viene imparato durante il training.

Questo perché l'Attention layer è insensibile all'ordine dei token: scambiare T1 e FLAIR darebbe lo stesso risultato.

È l'equivalente del positional encoding dei Transformer, ma qui codifica più l'identità della modalità che una posizione.

### 3. Blocco di elaborazione

#### Attention layer ON

Usiamo la `MultiHeadAttention` per permettere ai token di interagire tra loro.

Ogni token genera:
- **Query**: cosa cerco.
- **Key**: cosa offro.
- **Value**: cosa trasmetto.

Il confronto tra Query e Key produce una matrice 4x4 di pesi e determina quanto un token deve "guardare" agli altri token.

Intorno all'Attention layer ci sono componenti standard:

- **Connessione Residua (Res):** `(x + f(x))`. L'informazione originale viene sommata a quella elaborata, permettendo al modello di "ricordare" l'input.
- **LayerNorm (LN):** normalizza l'output dell'Attention layer.
- **Feed Forward Network (FFN):** un piccolo MLP che elabora ulteriormente l'output dell'Attention layer. È composto da `Dense(espansione) + GELU + Dense(d_model)` e viene applicato a ogni token separatamente.

#### Attention layer OFF

Resta solo la FFN per-token, senza interazione tra token.

Ogni token viene elaborato separatamente.

### 4. Collo di bottiglia (Bottleneck)

`Flatten` trasforma `(batch, 4, d_model)` in `(batch, 4 * d_model)` (es. `4 * 128 = 512`).

Successivamente, `Dense(k, GELU)` riduce la dimensione a `k` (es. 16, 32, 64) e permette di ottenere lo spazio latente:

`z: (batch, k)`

Da `(4 x 768)` passiamo a `(k)`.

Il `Flatten`, a differenza del Pooling, non perde informazione su quale token ha detto cosa.

**GELU** è una ReLU più morbida.

---

## Fase 1: DECODER

Il decoder fa il percorso inverso:

1. `Dense(4 * d_model) + GELU` espande `z`.
2. `Reshape` lo riporta a `(4, d_model)`.
3. Si risomma l'embedding di sequenza, perché il decoder deve sapere quale token sta ricostruendo (altrimenti i 4 token sarebbero indistinguibili).
4. `Dense(768, linear)` ricostruisce le feature.

L'attivazione è lineare (e non sigmoid) perché le feature sono numeri reali senza limiti noti.

**MSE (Mean Squared Error)** misura la differenza tra `X` e `X_hat`.

---

## Fase 2: CLASSIFICATORE MLP

Si scarta il decoder e si attacca un MLP a `z`.

### Encoder congelato o fine-tuned?

**Congelato (Frozen):**
- I pesi non cambiano.
- Si addestra solo l'MLP.
- Meno rischio di overfitting.
- Tuttavia, `z` non si adatta al compito.

**Fine-tuned:**
- Si aggiorna anche l'encoder (di solito con learning rate piccolo).
- Più flessibile.
- Tuttavia, con pochi pazienti può sovradattarsi.

### Regolarizzazione

- **Dropout:** spegne a caso una frazione dei neuroni a ogni passo, costringendo la rete a non dipendere da singole unità.
- **L2:** penalizza pesi grandi aggiungendo alla loss la somma dei loro quadrati.

### Due teste di output

Sono presenti due teste di output:

- `Dense(1, sigmoid)` per `OS_1y`.
- `Dense(1, sigmoid)` per `PFS_1y`.

Ciascuna restituisce una probabilità tra 0 e 1.

È un esempio di **Multi-Task Learning**: i due compiti condividono la rappresentazione, il che può aiutare entrambi.

**BCE (Binary Cross-Entropy)** è la loss standard per la classificazione binaria.

La loss totale è la somma delle due BCE:

`Loss = BCE(OS_1y) + BCE(PFS_1y)`

---

## Punti di attenzione

### Data Leakage

L'autoencoder va addestrato solo sui pazienti di training, senza mai vedere quelli di test, altrimenti i risultati sono gonfiati.

### Iperparametri da esplorare

- `d_model`
- `k` (dimensione latente)
- Numero di teste di Attention.
- `h1` / `h2` (dimensioni dei layer nascosti dell'MLP).
- Intensità del Dropout.
- Intensità della regolarizzazione L2.

---

## Schema delle funzioni da implementare in `src/models/autoencoder.py`

### 1. SequencePositionalEmbedding

```python
SequencePositionalEmbedding(keras.layers.Layer)
```

Layer serializzabile che aggiunge il peso apprendibile di forma `(1, n_sequences, d_model)`.

### 2. build_encoder

```python
build_encoder(
    input_shape,
    d_model,
    latent_dim,
    attention_on,
    num_heads,
    dropout,
    l2
) -> keras.Model
```

Costruisce l'encoder.

### 3. build_decoder

```python
build_decoder(
    latent_dim,
    output_shape,
    d_model,
    dropout,
    l2
) -> keras.Model
```

Costruisce il decoder.

### 4. build_autoencoder_phase1

```python
build_autoencoder_phase1(
    config,
    input_shape,
    seed,
    overrides
) -> tuple[keras.Model, keras.Model]
```

Restituisce `(autoencoder, encoder)` già compilati con MSE.

### 5. build_classifier_phase2

```python
build_classifier_phase2(
    encoder,
    config,
    seed,
    overrides
) -> keras.Model
```

- Congela o meno l'encoder.
- Aggancia la testa MLP a 2 uscite: `OS_1y` e `PFS_1y`.
- Compila il modello con `binary_crossentropy`.

---

## Possibile TODO

- [ ] Riduzione dell'embedding con PCA prima dell'autoencoder.