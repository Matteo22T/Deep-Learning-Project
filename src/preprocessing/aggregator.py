from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Literal

import numpy as np
import pandas as pd

from src.data.loader import extract_real_patient_id

"""
    Nel nostro dataset abbiamo 4 sequenze MRI (T1, T1gd, T2, Flair) per ciascun patient_id,
    e vogliamo aggregarle in un'unica rappresentazione per ogni patient_id.

    STRUTTURA:
    Il file contiene 3 modalità per aggregare le sequenze:
    1. mean: calcola la media delle feature attraverso le 4 sequenze per ciascun patient_id
    risultato: 1 embedding da 768 feature

    2. concat: concatena le feature delle 4 sequenze per ciascun patient_id,
    producendo un vettore di feature 4 volte più grande dell'originale
    risultato: 1 embedding da 3072 feature

    3. per_sequence: mantiene separate le feature di ogni sequenza, mantenendo la stessa
    quantità di informazione ma preservando la distinzione per sequenza
    risultato: 4 embedding da 768 feature ciascuno
"""

AggregationStrategy = Literal["mean", "concat", "per_sequence"]


@dataclass(frozen=True)
class AggregatedDataset:
    """Questa classe raccoglie i risultati dell'aggregazione delle sequenze.

    Attributes:
        features: Array NumPy 2D di forma (n_samples, n_features) contenente le feature aggregate
        patient_ids: Lista di identificatori univoci delle osservazioni (inclusi i singoli timepoint)
        base_patient_ids: Lista di identificatori univoci dei pazienti reali, senza suffissi dei timepoint
        sequences: Nome della sequenza per ciascuna riga in features, solo se strategy è "per_sequence", altrimenti None
        sequence_order: Ordine delle sequenze MRI
        strategy: Strategia di aggregazione usata per produrre le feature
        os_1y: Etichette opzionali di sopravvivenza globale a 1 anno per ciascuna osservazione, se disponibili
        pfs_1y: Etichette opzionali di sopravvivenza libera da progressione a 1 anno per ciascuna osservazione, se disponibili
    """

    features: np.ndarray
    patient_ids: list[str]
    base_patient_ids: list[str]
    sequences: list[str] | None
    sequence_order: tuple[str, ...]
    strategy: AggregationStrategy
    os_1y: np.ndarray | None = None
    pfs_1y: np.ndarray | None = None


def _get_feature_columns(df: pd.DataFrame, feature_prefix: str = "f") -> list[str]:
    """Restituisce le colonne delle feature corrispondenti a `feature_prefix`, ordinate numericamente se possibile."""
    cols = [c for c in df.columns if c.startswith(feature_prefix)]
    if not cols:
        raise ValueError(f"No feature columns found with prefix '{feature_prefix}'.")

    def _sort_key(col: str) -> tuple[int, str]:
        suffix = col[len(feature_prefix) :]
        return (0, f"{int(suffix):08d}") if suffix.isdigit() else (1, col)

    return sorted(cols, key=_sort_key)


def aggregate_sequences(
    df: pd.DataFrame,
    config: SimpleNamespace,
) -> AggregatedDataset:
    """Aggrega le 4 sequenze MRI per singolo timepoint/osservazione (`patient_id`).

    Nota metodologica — Opzione B (Osservazioni a livello di timepoint):
    - Approccio scelto: Ogni `patient_id` distinto (che rappresenta uno specifico
      timepoint come `PCNSL041_baseline` o `PCNSL041_pre-bx`, oppure un ID campione
      sintetico) viene aggregato attraverso le sue quattro sequenze MRI (`T1`, `T1gd`,
      `T2`, `Flair`) in una propria rappresentazione, senza fare la media tra diversi
      timepoint longitudinali dello stesso paziente. Sia il `patient_id` a livello di
      timepoint sia il `base_patient_id` reale univoco vengono preservati nei metadati.
    - Vantaggi e limiti: Preserva l'informazione specifica del timepoint (es.
      `baseline` vs `pre-bx`) per il training, mantenendo al contempo tutti i timepoint
      di un paziente nello stesso fold di CV e consentendo l'aggregazione delle
      predizioni a livello di paziente in fase di valutazione. Il limite principale è
      che i pazienti con due timepoint contribuiscono con più osservazioni di training
      e possono avere un peso maggiore sulla loss; le loro righe sono inoltre correlate
      e non vanno mai trattate come pazienti indipendenti.
    - Alternativa considerata: L'Opzione A fa la media degli embedding tra i timepoint
      disponibili di un paziente prima della modellazione, dando a ogni paziente unico
      lo stesso numero/peso di campioni al costo di mescolare o perdere il segnale
      specifico del timepoint.
    """
    strategy: AggregationStrategy = config.preprocessing.aggregation.strategy  # type: ignore[assignment]
    feature_prefix = str(config.preprocessing.features.prefix)
    strict_sequences = bool(config.preprocessing.aggregation.strict_sequences)
    allow_duplicates = bool(config.preprocessing.aggregation.allow_duplicates)
    sequence_order: tuple[str, ...] = tuple(
        str(s) for s in config.preprocessing.sequences.order
    )
    if strategy not in ("mean", "concat", "per_sequence"):
        raise ValueError(
            f"Unsupported aggregation strategy '{strategy}'. "
            "Expected one of: 'mean', 'concat', 'per_sequence'."
        )

    required_cols = {"patient_id", "sequence"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    feat_cols = _get_feature_columns(df, feature_prefix=feature_prefix)
    n_features = len(feat_cols)
    expected_set = set(sequence_order)

    has_os = "OS_1y" in df.columns
    has_pfs = "PFS_1y" in df.columns
    has_labels = has_os and has_pfs

    out_features_list: list[np.ndarray] = []
    out_patient_ids: list[str] = []
    out_base_ids: list[str] = []
    out_sequences: list[str] = []
    out_os: list[float] = []
    out_pfs: list[float] = []

    # Itera su ogni patient_id (es. PCNSL041_baseline)
    for pid, grp in df.groupby("patient_id", sort=False):
        # pid_str è ad es. "PCNSL041_baseline", base_id è ad es. "PCNSL041"
        pid_str = str(pid)
        base_id = extract_real_patient_id(pid_str)
        # Sequenze presenti nel gruppo corrente come Series di stringhe (T1, T1gd, T2, Flair)
        seq_series = grp["sequence"].astype(str)

        if not allow_duplicates and seq_series.duplicated().any():
            # Controlla se esistono 2 righe con la stessa sequenza per lo stesso patient_id (non consentito)
            dups = seq_series[seq_series.duplicated()].unique().tolist()
            raise ValueError(
                f"Duplicate sequences found for observation '{pid_str}': {dups}"
            )

        actual_set = set(seq_series.tolist())
        # Verifica che le sequenze presenti nel gruppo corrente coincidano con l'insieme atteso
        if strict_sequences and actual_set != expected_set:
            raise ValueError(
                f"Observation '{pid_str}' has sequences {sorted(actual_set)}, "
                f"expected exact set {sorted(expected_set)}."
            )

        # Crea la lista delle sequenze presenti (es. ["T1", "T1gd", "T2", "Flair"] se strict_sequences è True, o un sottoinsieme se False)
        present_seqs = [s for s in sequence_order if s in actual_set]
        if not present_seqs:
            raise ValueError(
                f"Observation '{pid_str}' contains none of the expected sequences "
                f"{sequence_order}."
            )

        if has_labels:
            os_unique = grp["OS_1y"].unique()
            pfs_unique = grp["PFS_1y"].unique()
            # Verifica che le etichette siano coerenti tra le sequenze dello stesso patient_id
            if len(os_unique) != 1 or len(pfs_unique) != 1:
                raise ValueError(
                    f"Inconsistent labels across sequences for observation '{pid_str}'."
                )
            # Salva le etichette come float per inserirle nel dataset di output
            obs_os = float(os_unique[0])
            obs_pfs = float(pfs_unique[0])

        # Dizionario per sequenza: chiave = nome della sequenza, valore = embedding (array 1D da 768 feature)
        seq_to_vec: dict[str, np.ndarray] = {}
        for s in present_seqs:
            # Estrae i valori delle feature per la sequenza corrente dal DataFrame del gruppo
            vecs = grp.loc[seq_series == s, feat_cols].to_numpy(dtype=np.float32)
            # Se allow_duplicates è True calcola la media degli embedding per quella sequenza,
            # altrimenti prende il primo (poiché deve esserci una sola riga per sequenza)
            seq_to_vec[s] = vecs.mean(axis=0) if allow_duplicates else vecs[0]

        if strategy == "mean":
            """
                vantaggi:
                - riduce la dimensionalità
                - mantiene la stessa dimensione dell'embedding
                - riduce il numero di parametri del modello
                svantaggi:
                - mescola le informazioni delle sequenze
                - non permette di distinguere quanto contribuisce ciascuna sequenza
                - le differenze tra sequenze possono risultare attenuate o perse nella media
            """
            stacked = np.stack([seq_to_vec[s] for s in present_seqs], axis=0)
            agg_vec = stacked.mean(axis=0).astype(np.float32, copy=False)
            out_features_list.append(agg_vec)
            out_patient_ids.append(pid_str)
            out_base_ids.append(base_id)
            if has_labels:
                out_os.append(obs_os)
                out_pfs.append(obs_pfs)

        elif strategy == "concat":
            """
                vantaggi:
                - conserva tutta l'informazione delle sequenze
                - il modello può apprendere relazioni diverse tra le sequenze
                svantaggi:
                - la dimensionalità aumenta di 4 volte
                - il modello deve gestire un numero maggiore di feature
                - aumenta il rischio di overfitting
            """
            if len(present_seqs) != len(sequence_order):
                raise ValueError(
                    f"Concatenation requires all sequences {sequence_order} for "
                    f"observation '{pid_str}', found {present_seqs}."
                )
            concat_vec = np.concatenate(
                [seq_to_vec[s] for s in sequence_order], axis=0
            ).astype(np.float32, copy=False)
            out_features_list.append(concat_vec)
            out_patient_ids.append(pid_str)
            out_base_ids.append(base_id)
            if has_labels:
                out_os.append(obs_os)
                out_pfs.append(obs_pfs)

        else:  # strategy == "per_sequence"
            """
                vantaggi:
                - conserva tutta l'informazione delle sequenze
                - il modello può apprendere relazioni diverse tra le sequenze
                svantaggi:
                - il numero di righe aumenta di 4 volte
                - il modello deve gestire più campioni correlati
                - aumenta il rischio di overfitting
            """
            for s in present_seqs:
                out_features_list.append(seq_to_vec[s].astype(np.float32, copy=False))
                out_patient_ids.append(pid_str)
                out_base_ids.append(base_id)
                out_sequences.append(s)
                if has_labels:
                    out_os.append(obs_os)
                    out_pfs.append(obs_pfs)

    if out_features_list:
        # Impila la lista di vettori di feature in un array NumPy 2D di forma (n_samples, n_features)
        features = np.vstack(out_features_list).astype(np.float32, copy=False)
    else:
        expected_dim = (
            n_features * len(sequence_order) if strategy == "concat" else n_features
        )
        features = np.empty((0, expected_dim), dtype=np.float32)

    return AggregatedDataset(
        features=features,
        patient_ids=out_patient_ids,
        base_patient_ids=out_base_ids,
        sequences=out_sequences if strategy == "per_sequence" else None,
        sequence_order=sequence_order,
        strategy=strategy,
        os_1y=np.asarray(out_os, dtype=np.float32) if has_labels else None,
        pfs_1y=np.asarray(out_pfs, dtype=np.float32) if has_labels else None,
    )
