"""
Sanity check della pipeline MLP: serve a capire se le AUC vicine (o sotto) 0.5
dipendono da un errore nel codice oppure dal fatto che negli embedding non c'è
segnale su OS_1y / PFS_1y.

Si usa sempre la configurazione canonica scelta dalla Nested CV dell'MLP
(aggregazione `mean`, hidden [32], dropout 0.5, L2 1e-2; 3 epoche come il refit
nel Test 2, 30 epoche nei controlli positivi Test 0 e Test 1),
gli stessi fold esterni a livello paziente e gli stessi moduli del repo
(scaler per sequenza, aggregatore, `build_model`, `train_fixed_epochs`).

Test 0 — Segnale artificiale (controllo positivo garantito)
    Ai pazienti con etichetta 1 si aggiunge apposta un piccolo spostamento su 20
    feature scelte a caso (0, 0.25, 0.5, 1 deviazioni standard). Se la pipeline è
    corretta l'AUC deve salire con la forza del segnale; con 0 deve restare circa 0.5.
    Controlla tutto il percorso: etichette, fold, scaler, modello, aggregazione per
    paziente e calcolo dell'AUC.

Test 1 — Reale vs sintetico (le due popolazioni sono distinguibili?)
    Etichetta: 0 = osservazione reale, 1 = paziente sintetico. Dice quanto i
    sintetici sono diversi dai reali nello spazio degli embedding.
    Anti-leakage: in training vanno i reali dei pazienti di training e i sintetici
    con entrambi i genitori (A e B) nel training; in validazione i reali dei pazienti
    di validazione e i sintetici con almeno un genitore in validazione.

Test 2 — Etichette permutate (quanto è normale un'AUC sotto 0.5?)
    Le coppie (OS_1y, PFS_1y) vengono mescolate a caso tra i pazienti reali
    (tutti i timepoint di un paziente restano con la stessa etichetta) e si ripete
    la CV a 5 fold. Così si ottiene la distribuzione dell'AUC quando il segnale
    non esiste per costruzione. Il run con le etichette vere viene confrontato con
    questa distribuzione (p-value empirico per permutazione).
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Configurazione canonica dell'MLP (results/kaggle_nested_cv/.../canonical_m6_config.yaml)
CANONICAL_STRATEGY = "mean"
CANONICAL_OVERRIDES = {"hidden_units": [32], "dropout": 0.5, "l2": 0.01}
CANONICAL_EPOCHS = 3

# Test 0: quante feature ricevono il segnale artificiale e di quanto (in deviazioni standard)
N_SIGNAL_FEATURES = 20
SIGNAL_DELTAS = (0.0, 0.25, 0.5, 1.0)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--config", default="configs/experiment_config.yaml")
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--output-dir", default="results/sanity_check")
    parser.add_argument(
        "--n-permutations",
        type=int,
        default=200,
        help="Numero di permutazioni delle etichette per il Test 2 (default: 200).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=CANONICAL_EPOCHS,
        help="Epoche per il Test 2 (default: 3, come il refit canonico dell'MLP).",
    )
    parser.add_argument(
        "--control-epochs",
        type=int,
        default=30,
        help="Epoche per i controlli positivi, Test 0 e Test 1 (default: 30).",
    )
    return parser.parse_args()


def main() -> int:
    args = _parse_args()

    # Deve essere impostato PRIMA di importare TensorFlow (CPU deterministica)
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    os.environ.setdefault("TF_DETERMINISTIC_OPS", "1")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from sklearn.metrics import roc_auc_score
    from tensorflow import keras  # ty: ignore[missing-module-member]

    from src.data.loader import extract_real_patient_id, get_synthetic_parents
    from src.data.splitter import generate_patient_folds
    from src.evaluation.metrics import aggregate_predictions_to_patient_level
    from src.models.model import build_model
    from src.preprocessing.aggregator import aggregate_sequences
    from src.preprocessing.scaler import PerSequenceStandardScaler
    from src.training.nested_cv import load_real_internal_dataset, predict_probabilities
    from src.training.trainer import train_fixed_epochs
    from src.utils.config import ConfigLoader
    from src.utils.reproducibility import set_global_seed

    logging.basicConfig(level=logging.WARNING)
    config = ConfigLoader(args.config).get_config()
    config.preprocessing.aggregation.strategy = CANONICAL_STRATEGY
    targets = list(config.experiment.targets)
    base_seed = int(config.experiment.random_seed)
    set_global_seed(base_seed)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir = Path(args.data_dir)

    df_real = load_real_internal_dataset(data_dir)
    df_synth = pd.read_csv(data_dir / "synthetic_with_labels.csv")
    df_synth = df_synth.drop(columns=["OS_1y", "PFS_1y"], errors="ignore")

    # Stessi 5 fold esterni a livello paziente della Nested CV dell'MLP
    folds = generate_patient_folds(df_real, config=config, df_synth=None)

    def base_ids_of(df: pd.DataFrame) -> pd.Series:
        return df["patient_id"].astype(str).apply(extract_real_patient_id)

    def fit_and_predict(cfg, x_train, y_train, x_val, seed, n_epochs):
        """Costruisce il modello canonico, lo addestra per `n_epochs` epoche e predice."""
        keras.backend.clear_session()
        model = build_model(
            config=cfg,
            input_shape=x_train.shape[1:],
            seed=seed,
            overrides=CANONICAL_OVERRIDES,
        )
        res = train_fixed_epochs(
            model=model,
            x_train=x_train,
            y_train=y_train,
            n_epochs=n_epochs,
            config=cfg,
            seed=seed,
        )
        return predict_probabilities(
            model=res.model,
            features=x_val,
            targets=list(cfg.experiment.targets),
            batch_size=int(cfg.training.batch_size),
        )

    real_base = base_ids_of(df_real)
    feat_cols = [
        c
        for c in df_real.columns
        if c.startswith(str(config.preprocessing.features.prefix))
    ]

    # ------------------------------------------------------------------
    # Test 0 — Segnale artificiale (controllo positivo garantito)
    # ------------------------------------------------------------------
    print(f"Test 0: segnale artificiale ({args.control_epochs} epoche)")
    rng_sig = np.random.default_rng(base_seed)
    feat_std = df_real[feat_cols].to_numpy(dtype=np.float64).std(axis=0)
    # Per ogni target si scelgono N_SIGNAL_FEATURES feature a caso (diverse tra i target)
    chosen = rng_sig.choice(
        len(feat_cols), size=N_SIGNAL_FEATURES * len(targets), replace=False
    )
    signal_features = {
        t: chosen[i * N_SIGNAL_FEATURES : (i + 1) * N_SIGNAL_FEATURES]
        for i, t in enumerate(targets)
    }

    test0_rows = []
    for delta in SIGNAL_DELTAS:
        # Ai pazienti positivi (etichetta 1) si sposta in alto il valore di quelle feature
        # di `delta` deviazioni standard, in tutte le sequenze e in tutti i timepoint
        df_sig = df_real.copy()
        values = df_sig[feat_cols].to_numpy(dtype=np.float64, copy=True)
        for t in targets:
            pos = np.flatnonzero(df_sig[t].to_numpy() == 1)
            idx = signal_features[t]
            values[np.ix_(pos, idx)] += delta * feat_std[idx]
        df_sig = pd.concat(
            [
                df_sig.drop(columns=feat_cols),
                pd.DataFrame(values, columns=feat_cols, index=df_sig.index),
            ],
            axis=1,
        )

        pooled = {t: ([], []) for t in targets}
        for fold in folds:
            val_set = set(fold.val_real_patient_ids)
            df_tr = df_sig.loc[~real_base.isin(val_set)]
            df_va = df_sig.loc[real_base.isin(val_set)]
            scaler = PerSequenceStandardScaler(config)
            agg_tr = aggregate_sequences(scaler.fit_transform(df_tr), config=config)
            agg_va = aggregate_sequences(scaler.transform(df_va), config=config)
            assert agg_tr.os_1y is not None and agg_tr.pfs_1y is not None
            assert agg_va.os_1y is not None and agg_va.pfs_1y is not None
            y_tr = {
                "OS_1y": agg_tr.os_1y.astype(np.float32),
                "PFS_1y": agg_tr.pfs_1y.astype(np.float32),
            }
            probs = fit_and_predict(
                config,
                agg_tr.features,
                {t: y_tr[t] for t in targets},
                agg_va.features,
                seed=base_seed + fold.fold_idx,
                n_epochs=args.control_epochs,
            )
            y_va = {"OS_1y": agg_va.os_1y, "PFS_1y": agg_va.pfs_1y}
            for t in targets:
                pp = aggregate_predictions_to_patient_level(
                    patient_ids=agg_va.patient_ids,
                    base_patient_ids=agg_va.base_patient_ids,
                    y_true=y_va[t].astype(np.int64),
                    y_prob=probs[t],
                )
                pooled[t][0].append(pp.y_true)
                pooled[t][1].append(pp.y_prob)
        row = {"delta_std": delta}
        for t in targets:
            row[f"{t}_roc_auc"] = float(
                roc_auc_score(
                    np.concatenate(pooled[t][0]), np.concatenate(pooled[t][1])
                )
            )
        test0_rows.append(row)
        print(
            f"  delta = {delta:.2f} std: "
            + ", ".join(f"{t} AUC = {row[f'{t}_roc_auc']:.3f}" for t in targets)
        )
    test0_df = pd.DataFrame(test0_rows)
    test0_df.to_csv(out_dir / "test0_planted_signal.csv", index=False)

    # ------------------------------------------------------------------
    # Test 1 — Reale vs sintetico
    # ------------------------------------------------------------------
    print(f"\nTest 1: reale vs sintetico ({args.control_epochs} epoche)")
    cfg_rs = copy.deepcopy(config)
    cfg_rs.experiment.targets = ["is_synthetic"]
    cfg_rs.training.loss_weights = {"is_synthetic": 1.0}

    synth_ids = df_synth["patient_id"].astype(str)
    synth_parents = synth_ids.apply(get_synthetic_parents)

    test1_rows = []
    oof_true: list[np.ndarray] = []
    oof_prob: list[np.ndarray] = []
    for fold in folds:
        val_set = set(fold.val_real_patient_ids)
        synth_in_val = synth_parents.apply(
            lambda p, vs=val_set: p[0] in vs or p[1] in vs
        )

        df_train = pd.concat(
            [
                df_real.loc[~real_base.isin(val_set)].drop(columns=targets),
                df_synth.loc[~synth_in_val],
            ],
            ignore_index=True,
        )
        df_val = pd.concat(
            [
                df_real.loc[real_base.isin(val_set)].drop(columns=targets),
                df_synth.loc[synth_in_val],
            ],
            ignore_index=True,
        )

        # Scaler fittato solo sul training del fold, poi aggregazione `mean`
        scaler = PerSequenceStandardScaler(cfg_rs)
        agg_train = aggregate_sequences(scaler.fit_transform(df_train), config=cfg_rs)
        agg_val = aggregate_sequences(scaler.transform(df_val), config=cfg_rs)

        y_train = np.array(
            ["__" in pid for pid in agg_train.patient_ids], dtype=np.float32
        )
        y_val = np.array(["__" in pid for pid in agg_val.patient_ids], dtype=np.int64)

        probs = fit_and_predict(
            cfg_rs,
            agg_train.features,
            {"is_synthetic": y_train},
            agg_val.features,
            seed=base_seed + fold.fold_idx,
            n_epochs=args.control_epochs,
        )["is_synthetic"]

        auc = float(roc_auc_score(y_val, probs))
        test1_rows.append(
            {
                "fold": fold.fold_idx,
                "n_train_real": int((y_train == 0).sum()),
                "n_train_synth": int((y_train == 1).sum()),
                "n_val_real": int((y_val == 0).sum()),
                "n_val_synth": int((y_val == 1).sum()),
                "roc_auc": auc,
            }
        )
        oof_true.append(y_val)
        oof_prob.append(probs)
        print(f"  fold {fold.fold_idx}: AUC = {auc:.3f}")

    test1_df = pd.DataFrame(test1_rows)
    test1_oof_auc = float(
        roc_auc_score(np.concatenate(oof_true), np.concatenate(oof_prob))
    )
    test1_df.to_csv(out_dir / "test1_real_vs_synthetic_folds.csv", index=False)
    print(f"  AUC complessiva (OOF) = {test1_oof_auc:.3f}")

    # ------------------------------------------------------------------
    # Test 2 — Etichette permutate
    # ------------------------------------------------------------------
    print(
        f"\nTest 2: etichette permutate ({args.n_permutations} permutazioni, {args.epochs} epoche)"
    )

    # Etichette a livello paziente (devono essere uguali in tutti i timepoint)
    labels_by_patient = (
        df_real[targets]
        .assign(base_id=real_base)
        .groupby("base_id")[targets]
        .agg(["min", "max"])
    )
    for t in targets:
        if not (labels_by_patient[(t, "min")] == labels_by_patient[(t, "max")]).all():
            raise ValueError(
                f"Etichetta {t} diversa tra timepoint dello stesso paziente."
            )
    patient_labels = pd.DataFrame(
        {t: labels_by_patient[(t, "min")].astype(int) for t in targets}
    )
    patient_ids_sorted = patient_labels.index.to_numpy()

    # Le feature non dipendono dalle etichette: scaling e aggregazione una sola volta per fold
    fold_data = []
    for fold in folds:
        train_set = set(fold.train_real_patient_ids)
        val_set = set(fold.val_real_patient_ids)
        df_tr = df_real.loc[real_base.isin(train_set)]
        df_va = df_real.loc[real_base.isin(val_set)]
        scaler = PerSequenceStandardScaler(config)
        agg_tr = aggregate_sequences(scaler.fit_transform(df_tr), config=config)
        agg_va = aggregate_sequences(scaler.transform(df_va), config=config)
        fold_data.append((fold, agg_tr, agg_va))

    def run_cv(labels: pd.DataFrame) -> dict[str, float]:
        """CV a 5 fold con le etichette date; restituisce l'AUC OOF a livello paziente."""
        pooled = {t: ([], []) for t in targets}
        for fold, agg_tr, agg_va in fold_data:
            y_tr = {
                t: labels.loc[agg_tr.base_patient_ids, t].to_numpy(dtype=np.float32)
                for t in targets
            }
            probs = fit_and_predict(
                config,
                agg_tr.features,
                y_tr,
                agg_va.features,
                seed=base_seed + fold.fold_idx,
                n_epochs=args.epochs,
            )
            for t in targets:
                pp = aggregate_predictions_to_patient_level(
                    patient_ids=agg_va.patient_ids,
                    base_patient_ids=agg_va.base_patient_ids,
                    y_true=labels.loc[agg_va.base_patient_ids, t].to_numpy(
                        dtype=np.int64
                    ),
                    y_prob=probs[t],
                )
                pooled[t][0].append(pp.y_true)
                pooled[t][1].append(pp.y_prob)
        return {
            t: float(
                roc_auc_score(
                    np.concatenate(pooled[t][0]), np.concatenate(pooled[t][1])
                )
            )
            for t in targets
        }

    observed = run_cv(patient_labels)
    print(
        "  etichette vere: "
        + ", ".join(f"{t} AUC = {observed[t]:.3f}" for t in targets)
    )

    rng = np.random.default_rng(base_seed)
    perm_rows = []
    for k in range(args.n_permutations):
        # Mescola le coppie (OS, PFS) tra i pazienti: restano coerenti tra loro
        shuffled = patient_labels.iloc[rng.permutation(len(patient_labels))].to_numpy()
        perm_labels = pd.DataFrame(shuffled, index=patient_ids_sorted, columns=targets)
        aucs = run_cv(perm_labels)
        perm_rows.append(
            {"permutation": k, **{f"{t}_roc_auc": aucs[t] for t in targets}}
        )
        if (k + 1) % 20 == 0:
            print(f"  {k + 1}/{args.n_permutations} permutazioni fatte")

    perm_df = pd.DataFrame(perm_rows)
    perm_df.to_csv(out_dir / "test2_permutation_aucs.csv", index=False)

    test2_summary = {}
    for t in targets:
        null = perm_df[f"{t}_roc_auc"].to_numpy()
        test2_summary[t] = {
            "observed_auc": observed[t],
            "null_mean": float(null.mean()),
            "null_std": float(null.std(ddof=1)),
            "null_p05": float(np.percentile(null, 5)),
            "null_p95": float(np.percentile(null, 95)),
            "fraction_null_below_0.5": float((null < 0.5).mean()),
            # p-value per permutazione: quanto spesso il caso fa meglio o uguale al vero
            "p_value": float(((null >= observed[t]).sum() + 1) / (len(null) + 1)),
        }

    summary = {
        "canonical_config": {
            "aggregation": CANONICAL_STRATEGY,
            **CANONICAL_OVERRIDES,
            "epochs_test2": args.epochs,
            "epochs_controls": args.control_epochs,
        },
        "test0_planted_signal": {
            "n_signal_features": N_SIGNAL_FEATURES,
            "results": test0_rows,
        },
        "test1_real_vs_synthetic": {
            "oof_roc_auc": test1_oof_auc,
            "fold_roc_auc_mean": float(test1_df["roc_auc"].mean()),
            "fold_roc_auc_std": float(test1_df["roc_auc"].std(ddof=1)),
        },
        "test2_permutation": {"n_permutations": args.n_permutations, **test2_summary},
    }
    with (out_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    # Figura: distribuzione dell'AUC con etichette permutate vs etichette vere
    fig, axes = plt.subplots(
        1, len(targets), figsize=(5 * len(targets), 4), sharey=True
    )
    for ax, t in zip(np.atleast_1d(axes), targets):
        ax.hist(perm_df[f"{t}_roc_auc"], bins=20, color="#9aa7b8", edgecolor="white")
        ax.axvline(0.5, color="black", linestyle=":", label="caso (0.5)")
        ax.axvline(observed[t], color="#c0392b", linewidth=2, label="etichette vere")
        ax.set_title(f"{t}: p = {test2_summary[t]['p_value']:.2f}")
        ax.set_xlabel("ROC-AUC OOF (livello paziente)")
        ax.legend(fontsize=8)
    np.atleast_1d(axes)[0].set_ylabel("numero di permutazioni")
    fig.tight_layout()
    fig.savefig(out_dir / "test2_permutation_hist.jpeg", dpi=300)
    plt.close(fig)

    print("\nRiepilogo")
    for row in test0_rows:
        print(
            f"  Test 0 segnale {row['delta_std']:.2f} std: "
            + ", ".join(f"{t} AUC = {row[f'{t}_roc_auc']:.3f}" for t in targets)
        )
    print(f"  Test 1 reale vs sintetico: AUC OOF = {test1_oof_auc:.3f}")
    for t in targets:
        s = test2_summary[t]
        print(
            f"  Test 2 {t}: vera = {s['observed_auc']:.3f} | caso: media {s['null_mean']:.3f}, "
            f"5-95% [{s['null_p05']:.3f}, {s['null_p95']:.3f}], "
            f"sotto 0.5 nel {100 * s['fraction_null_below_0.5']:.0f}% | p = {s['p_value']:.3f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
