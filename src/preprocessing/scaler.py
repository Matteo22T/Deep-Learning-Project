from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import pandas as pd

"""
    Nel progetto abbiamo 4 sequenze MRI (T1, T1gd, T2, Flair) per ciascun patient_id e vogliamo
    standardizzare le feature per sequenza prima di aggregarle in un'unica rappresentazione.

    Utilizziamo la standardizzazione z-score, definita come (x - mean) / std.
    IMPORTANTE: media e deviazione standard vengono calcolate solo sul training set di ciascun
    fold, mai sull'intero dataset, e gli stessi valori vengono applicati ai set di validazione
    e test per evitare data leakage.
"""


# Usato per memorizzare media e deviazione standard di ciascuna sequenza sul training set di ogni fold
@dataclass
class _SequenceStats:
    """Statistiche di standardizzazione per sequenza calcolate esclusivamente sui dati di training."""

    mean: np.ndarray
    scale: np.ndarray
    # Maschera delle feature a varianza nulla nel training set, per evitare divisioni per zero
    zero_variance_mask: np.ndarray


class PerSequenceStandardScaler:
    """Scaler Z-score specifico per fold e per sequenza, applicato prima dell'aggregazione.

    Nota metodologica — Z-score per sequenza prima dell'aggregazione:
    - Approccio scelto: Fittare un vettore separato di media e deviazione standard per
      ciascuna sequenza MRI (`T1`, `T1gd`, `T2`, `Flair`) esclusivamente sui dati del
      fold di training, trasformare i dati di validazione/test usando tali parametri
      senza rifittare, ed eseguire l'aggregazione delle sequenze (`mean` o `concat`)
      successivamente. Le feature con varianza nulla (o quasi nulla) nel fold di
      training vengono mappate in sicurezza a `0.0` invece di produrre `NaN` o `inf`.
    - Vantaggi e limiti: Ogni sequenza MRI ha la propria distribuzione delle feature;
      lo scaling per sequenza prima della fusione evita che differenze di scala numerica
      guidino in modo sproporzionato l'aggregazione e garantisce un preprocessing privo
      di leakage tra i fold. Il limite è dover memorizzare e applicare in modo coerente
      quattro insiemi separati di parametri di normalizzazione.
    - Alternativa considerata: Aggregare prima le quattro sequenze e applicare lo Z-score
      dopo normalizzerebbe la rappresentazione già fusa anziché ciascuna modalità in modo
      indipendente, rischiando di mascherare le differenze distributive tra sequenze.
    """

    def __init__(
        self,
        config: SimpleNamespace,
    ) -> None:
        """
        Parameters:
            config: Oggetto di configurazione contenente le impostazioni dello scaler.
        """
        self.sequences: tuple[str, ...] = tuple(
            str(s) for s in config.preprocessing.sequences.order
        )
        self.feature_prefix: str = str(config.preprocessing.features.prefix)
        self.eps: float = float(config.preprocessing.scaling.epsilon)
        if self.eps <= 0.0:
            raise ValueError("config.preprocessing.scaling.epsilon must be positive.")
        if not self.sequences:
            raise ValueError("config.preprocessing.sequences.order must be non-empty.")
        # Memorizza media e deviazione standard di ciascuna sequenza sul training set del fold
        self._stats_by_seq: dict[str, _SequenceStats] = {}
        # Memorizza i nomi delle colonne delle feature risolti dal DataFrame di training
        self._feature_cols: list[str] = []

    def _resolve_feature_cols(self, df: pd.DataFrame) -> list[str]:
        """
        Identifica le colonne delle feature nel DataFrame in base al prefisso specificato
        e le ordina numericamente se possibile.
        """
        cols = [c for c in df.columns if c.startswith(self.feature_prefix)]
        if not cols:
            raise ValueError(
                f"No feature columns found with prefix '{self.feature_prefix}'."
            )

        def _sort_key(col: str) -> tuple[int, str]:
            suffix = col[len(self.feature_prefix) :]
            return (0, f"{int(suffix):08d}") if suffix.isdigit() else (1, col)

        return sorted(cols, key=_sort_key)

    def _validate_known_sequences(self, df: pd.DataFrame, context: str) -> pd.Series:
        """
        Verifica che le sequenze presenti nel DataFrame siano un sottoinsieme di quelle in config.
        """
        seq_col = df["sequence"].astype(str)
        allowed_set = set(self.sequences)
        unknown_seqs = sorted(set(seq_col.tolist()) - allowed_set)
        if unknown_seqs:
            raise ValueError(
                f"Unknown sequence values in {context}: {unknown_seqs}. "
                f"Expected subset of configured sequences: {list(self.sequences)}."
            )
        return seq_col

    def fit(self, df_train: pd.DataFrame) -> PerSequenceStandardScaler:
        """Fitta media e deviazione standard per sequenza esclusivamente sulle righe di training."""
        if "sequence" not in df_train.columns:
            raise ValueError("Training DataFrame must contain a 'sequence' column.")

        seq_col = self._validate_known_sequences(df_train, context="training data")

        # Risolve e salva le colonne delle feature, azzerando eventuali statistiche precedenti
        feat_cols = self._resolve_feature_cols(df_train)
        self._feature_cols = feat_cols
        self._stats_by_seq.clear()

        # Itera su ogni sequenza e calcola media e deviazione standard delle relative feature
        for seq in self.sequences:
            # Estrae i valori delle feature per la sequenza corrente dal DataFrame di training
            # (es. per seq="T1", vals è un array 2D di forma (n_samples, n_features))
            vals = df_train.loc[seq_col == seq, feat_cols].to_numpy(dtype=np.float64)
            if vals.shape[0] == 0:
                raise ValueError(
                    f"Cannot fit scaler for sequence '{seq}': zero training rows found."
                )

            # axis=0 calcola media e std per ciascuna colonna di feature su tutte le righe della sequenza,
            # ottenendo 1 valore per ogni feature
            mean = np.mean(vals, axis=0, dtype=np.float64)
            # ddof=0 usa la deviazione standard della popolazione (divisione per N invece di N-1)
            std = np.std(vals, axis=0, ddof=0, dtype=np.float64)
            # Identifica le feature a varianza nulla (std <= eps) per evitare divisioni per zero nello scaling
            # e imposta per esse uno scale sicuro pari a 1.0
            zero_var_mask = (~np.isfinite(std)) | (std <= self.eps)
            safe_scale = np.where(zero_var_mask, 1.0, std)

            # Salva le statistiche calcolate
            self._stats_by_seq[seq] = _SequenceStats(
                mean=mean.astype(np.float32),
                scale=safe_scale.astype(np.float32),
                zero_variance_mask=zero_var_mask,
            )

        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Trasforma le feature usando le statistiche fittate sul training senza rifittare."""
        if not self._stats_by_seq:
            raise RuntimeError(
                "PerSequenceStandardScaler must be fitted before transform."
            )
        if "sequence" not in df.columns:
            raise ValueError("Input DataFrame must contain a 'sequence' column.")

        seq_col = self._validate_known_sequences(df, context="input data")
        # Verifica che le colonne delle feature nel DataFrame in ingresso coincidano con quelle del fit
        cols = self._resolve_feature_cols(df)
        if cols != self._feature_cols:
            raise ValueError(
                f"Feature columns mismatch: expected {len(self._feature_cols)} columns, "
                f"got {len(cols)}."
            )

        out = df.copy()

        # Itera su ogni sequenza
        for seq, stats in self._stats_by_seq.items():
            # Maschera booleana che indica quali righe corrispondono alla sequenza corrente
            mask = seq_col == seq
            if not mask.any():
                continue

            # Estrae i valori grezzi delle feature per la sequenza corrente
            raw = out.loc[mask, cols].to_numpy(dtype=np.float32)
            # Applica la standardizzazione z-score usando media e std calcolate sul training set
            scaled = (raw - stats.mean) / stats.scale
            # Imposta a 0.0 le feature a varianza nulla
            scaled[:, stats.zero_variance_mask] = 0.0
            # Sostituisce eventuali NaN o infiniti con 0.0 per garantire stabilità numerica
            scaled = np.nan_to_num(scaled, nan=0.0, posinf=0.0, neginf=0.0).astype(
                np.float32, copy=False
            )
            # Aggiorna il DataFrame con i valori scalati per la sequenza corrente
            out.loc[mask, cols] = scaled

        return out

    def fit_transform(self, df_train: pd.DataFrame) -> pd.DataFrame:
        """Fitta sui dati di training e restituisce il DataFrame di training trasformato."""
        return self.fit(df_train).transform(df_train)
