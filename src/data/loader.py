"""
Caricamento e validazione strutturale dei dataset PCNSL (reali e sintetici).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def is_synthetic_patient_id(patient_id: str) -> bool:
    """Restituisce True se l'ID corrisponde a un paziente sintetico (formato A...__B...)."""
    return "__" in str(patient_id)


def extract_real_patient_id(full_id: str) -> str:
    """Estrae l'ID base del paziente reale (es. PCNSL041) rimuovendo il suffisso del timepoint."""
    return full_id.split("_")[0]


def get_synthetic_parents(synth_id: str) -> tuple[str, str]:
    """Estrae i genitori reali A (Host) e B (Donor) da un ID sintetico.

    Formato atteso: A<paziente>_<tp>__B<paziente>_<tp>
    """
    parts = synth_id.split("__")
    if len(parts) != 2:
        raise ValueError(f"Synthetic ID format is invalid: {synth_id}")

    # Rimuove i prefissi 'A' e 'B' ed estrae gli ID base dei due genitori reali
    host_id = extract_real_patient_id(parts[0][1:])
    donor_id = extract_real_patient_id(parts[1][1:])

    return host_id, donor_id


def validate_dataframe_integrity(
    df: pd.DataFrame, dataset_name: str, expected_rows: int, has_labels: bool = True
) -> None:
    """Esegue le verifiche strutturali e cliniche di integrità sul DataFrame."""
    print(f"\n--- Validazione {dataset_name} ---")

    # Controllo della dimensionalità
    assert len(df) == expected_rows, f"Expected {expected_rows} rows, found {len(df)}"
    print(f"✓ Numero corretto di righe: {len(df)}.")

    # Verifica che ogni patient_id abbia esattamente 4 sequenze MRI
    seq_counts = df.groupby("patient_id")["sequence"].nunique()
    assert (seq_counts == 4).all(), "some patients do not have exactly 4 sequences!"

    # Verifica che le sequenze siano esattamente T1, T1gd, T2, Flair
    expected_seqs = {"T1", "T1gd", "T2", "Flair"}
    actual_seqs = set(df["sequence"].unique())
    assert actual_seqs == expected_seqs, f"Anomalous sequences found: {actual_seqs}"
    print("✓ Sequenze T1, T1gd, T2, Flair presenti per tutti.")

    # Controllo dei 768 embedding BrainIAC e assenza di NaN
    feature_cols = [col for col in df.columns if col.startswith("f")]
    assert len(feature_cols) == 768, f"Expected 768 features, found {len(feature_cols)}"
    assert not df[feature_cols].isna().any().any(), (
        "Found NaN values in the embeddings!"
    )
    print("✓ Nessun valore mancante nei 768 embedding BrainIAC.")

    # Controlli di logica clinica (solo se il dataset include le etichette)
    if has_labels:
        # A. Se PFS_1y == 1, allora OS_1y DEVE essere 1
        violations = df[(df["PFS_1y"] == 1) & (df["OS_1y"] == 0)]
        assert violations.empty, (
            f"Clinical violation: Found {len(violations)} cases with PFS=1 and OS=0"
        )

        # B. L'etichetta deve essere identica tra le 4 sequenze dello stesso timepoint
        label_variance = df.groupby("patient_id")[["OS_1y", "PFS_1y"]].nunique()
        assert bool((label_variance == 1).to_numpy().all()), (
            "Labels are not identical across the 4 sequences of the same timepoint!"
        )
        print("✓ Logica clinica e coerenza delle etichette verificate.")


def load_synthetic_unlabeled_dataset(
    data_dir: str | Path,
    filename: str = "synthetic_with_labels.csv",
    validate: bool = True,
) -> pd.DataFrame:
    """Carica i pazienti sintetici rimuovendo subito le etichette ereditate (OS_1y, PFS_1y).

    Usato nella Fase 1 (pre-addestramento non supervisionato dell'autoencoder):
    mantiene solo ID sintetici, sequenze e i 768 embedding, garantendo che le
    etichette dei sintetici non possano mai entrare nella pipeline.
    """
    csv_path = Path(data_dir) / filename
    if not csv_path.exists() or not csv_path.is_file():
        raise FileNotFoundError(f"Synthetic dataset not found: {csv_path}")

    df_synth = pd.read_csv(csv_path)

    # Verifica che ogni riga appartenga a un ID sintetico valido (con genitori A e B parsabili)
    unique_ids = df_synth["patient_id"].astype(str).unique()
    for sid in unique_ids:
        if not is_synthetic_patient_id(sid):
            raise ValueError(
                f"Non-synthetic patient ID detected in {csv_path}: {sid!r}."
            )
        get_synthetic_parents(sid)

    # Scarta esplicitamente le etichette cliniche ereditate
    df_unlabeled = df_synth.drop(columns=["OS_1y", "PFS_1y"], errors="ignore")

    if validate:
        validate_dataframe_integrity(
            df_unlabeled,
            dataset_name=f"{filename} (senza etichette)",
            expected_rows=len(df_unlabeled),
            has_labels=False,
        )

    return df_unlabeled


def load_all_datasets(
    data_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Carica tutti i quattro CSV del progetto (sintetico, reale interno, reale esterno e GT)."""
    df_synth = pd.read_csv(data_dir / "synthetic_with_labels.csv")
    df_real_in = pd.read_csv(data_dir / "real_with_labels.csv")
    df_real_out = pd.read_csv(data_dir / "real_without_labels.csv")
    df_gt = pd.read_csv(data_dir / "real_without_labels_ground_truth.csv")
    return df_synth, df_real_in, df_real_out, df_gt
