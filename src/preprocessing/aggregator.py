"""
Aggregazione delle 4 sequenze MRI (T1, T1gd, T2, Flair) per ciascun `patient_id`.

STRUTTURA:
Il modulo supporta 4 modalità di aggregazione delle sequenze:
1. `mean`: calcola la media delle feature sulle 4 sequenze -> array 2D `(N, 768)`.
2. `concat`: concatena le 4 sequenze nell'ordine fisso -> array 2D `(N, 3072)`.
3. `per_sequence`: mantiene 1 riga separata per ogni sequenza -> array 2D `(4*N, 768)`.
4. `tokens`: impila le 4 sequenze come 4 token distinti nell'ordine fisso
   `[T1, T1gd, T2, Flair]` -> tensore 3D `(N, 4, 768)` per l'Autoencoder/Transformer.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Literal

import numpy as np
import pandas as pd

from src.data.loader import extract_real_patient_id, is_synthetic_patient_id

AggregationStrategy = Literal["mean", "concat", "per_sequence", "tokens"]


@dataclass(frozen=True)
class AggregatedDataset:
    """Contenitore immutabile per i risultati dell'aggregazione delle sequenze.

    Attributes:
        features: Array NumPy 2D `(n_samples, n_features)` per `mean`/`concat`/`per_sequence`,
            oppure 3D `(n_samples, n_sequences, n_features)` per `tokens` (es. `(N, 4, 768)`).
        patient_ids: Identificatori univoci delle osservazioni (inclusi i singoli timepoint o ID sintetici).
        base_patient_ids: Identificatori base dei pazienti reali (senza suffisso timepoint)
            oppure l'ID sintetico completo per i campioni sintetici.
        sequences: Nome della sequenza per ciascuna riga in `features` solo per `per_sequence`, altrimenti None.
        sequence_order: Ordine fisso delle sequenze MRI.
        strategy: Strategia di aggregazione usata per produrre `features`.
        os_1y: Etichette opzionali di sopravvivenza globale a 1 anno (None se assenti, es. sintetici non etichettati).
        pfs_1y: Etichette opzionali di sopravvivenza libera da progressione a 1 anno (None se assenti).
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
    """Restituisce le colonne delle feature con prefisso `feature_prefix`, ordinate numericamente."""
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

    Supporta sia vettori piatti per la baseline MLP (`mean`, `concat`, `per_sequence`)
    sia tensori 3D `(N, 4, 768)` per l'architettura Autoencoder + Transformer (`tokens`).
    Se le colonne `OS_1y` e `PFS_1y` non sono presenti (es. sintetici senza etichette
    in Fase 1), restituisce `os_1y=None` e `pfs_1y=None`.
    """
    raw_strategy = str(config.preprocessing.aggregation.strategy)
    if raw_strategy not in ("mean", "concat", "per_sequence", "tokens"):
        raise ValueError(
            f"Unsupported aggregation strategy '{raw_strategy}'. "
            "Expected one of: 'mean', 'concat', 'per_sequence', 'tokens'."
        )
    strategy: AggregationStrategy = raw_strategy  # type: ignore[assignment]

    feature_prefix = str(config.preprocessing.features.prefix)
    strict_sequences = bool(config.preprocessing.aggregation.strict_sequences)
    allow_duplicates = bool(config.preprocessing.aggregation.allow_duplicates)
    sequence_order: tuple[str, ...] = tuple(
        str(s) for s in config.preprocessing.sequences.order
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

    # Itera su ogni patient_id (es. PCNSL041_baseline oppure ID sintetico A...__B...)
    for pid, grp in df.groupby("patient_id", sort=False):
        pid_str = str(pid)
        # Per i sintetici mantiene l'ID completo; per i reali rimuove il suffisso del timepoint
        base_id = (
            pid_str
            if is_synthetic_patient_id(pid_str)
            else extract_real_patient_id(pid_str)
        )
        seq_series = grp["sequence"].astype(str)

        if not allow_duplicates and seq_series.duplicated().any():
            dups = seq_series[seq_series.duplicated()].unique().tolist()
            raise ValueError(
                f"Duplicate sequences found for observation '{pid_str}': {dups}"
            )

        actual_set = set(seq_series.tolist())
        if strict_sequences and actual_set != expected_set:
            raise ValueError(
                f"Observation '{pid_str}' has sequences {sorted(actual_set)}, "
                f"expected exact set {sorted(expected_set)}."
            )

        present_seqs = [s for s in sequence_order if s in actual_set]
        if not present_seqs:
            raise ValueError(
                f"Observation '{pid_str}' contains none of the expected sequences "
                f"{sequence_order}."
            )

        obs_os = 0.0
        obs_pfs = 0.0
        if has_labels:
            os_unique = grp["OS_1y"].unique()
            pfs_unique = grp["PFS_1y"].unique()
            if len(os_unique) != 1 or len(pfs_unique) != 1:
                raise ValueError(
                    f"Inconsistent labels across sequences for observation '{pid_str}'."
                )
            obs_os = float(os_unique[0])
            obs_pfs = float(pfs_unique[0])

        # Estrae l'embedding 1D (768,) per ciascuna sequenza presente
        seq_to_vec: dict[str, np.ndarray] = {}
        for s in present_seqs:
            vecs = grp.loc[seq_series == s, feat_cols].to_numpy(dtype=np.float32)
            seq_to_vec[s] = vecs.mean(axis=0) if allow_duplicates else vecs[0]

        if strategy == "mean":
            # Media delle 4 sequenze -> vettore (768,)
            stacked = np.stack([seq_to_vec[s] for s in present_seqs], axis=0)
            agg_vec = stacked.mean(axis=0).astype(np.float32, copy=False)
            out_features_list.append(agg_vec)
            out_patient_ids.append(pid_str)
            out_base_ids.append(base_id)
            if has_labels:
                out_os.append(obs_os)
                out_pfs.append(obs_pfs)

        elif strategy == "concat":
            # Concatenazione delle 4 sequenze nell'ordine fisso -> vettore (3072,)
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

        elif strategy == "tokens":
            # Impilamento come 4 token separati nell'ordine fisso -> matrice (4, 768)
            if len(present_seqs) != len(sequence_order):
                raise ValueError(
                    f"Token stacking requires all sequences {sequence_order} for "
                    f"observation '{pid_str}', found {present_seqs}."
                )
            tokens_mat = np.stack(
                [seq_to_vec[s] for s in sequence_order], axis=0
            ).astype(np.float32, copy=False)
            out_features_list.append(tokens_mat)
            out_patient_ids.append(pid_str)
            out_base_ids.append(base_id)
            if has_labels:
                out_os.append(obs_os)
                out_pfs.append(obs_pfs)

        else:  # strategy == "per_sequence"
            # Una riga distinta per ciascuna sequenza -> 4 vettori (768,)
            for s in present_seqs:
                out_features_list.append(seq_to_vec[s].astype(np.float32, copy=False))
                out_patient_ids.append(pid_str)
                out_base_ids.append(base_id)
                out_sequences.append(s)
                if has_labels:
                    out_os.append(obs_os)
                    out_pfs.append(obs_pfs)

    if out_features_list:
        if strategy == "tokens":
            # Tensore 3D (n_samples, 4, 768) per Autoencoder e Transformer
            features = np.stack(out_features_list, axis=0).astype(
                np.float32, copy=False
            )
        else:
            # Matrice 2D (n_samples, n_features)
            features = np.vstack(out_features_list).astype(np.float32, copy=False)
    else:
        if strategy == "tokens":
            features = np.empty(
                (0, len(sequence_order), n_features), dtype=np.float32
            )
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