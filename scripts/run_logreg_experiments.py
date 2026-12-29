"""
Esperimenti con la regressione logistica: c'è segnale su OS_1y / PFS_1y negli
embedding BrainIAC?

La regressione logistica è il modello più semplice possibile (un peso per feature
più un bias). Se nemmeno lei trova segnale, il problema non è l'architettura
(MLP, Autoencoder, attention) ma i dati.

Protocollo comune a tutti gli esperimenti (stesso della Nested CV di MLP e AE)
    - 5 fold esterni a livello paziente (StratifiedKFold sui 3 strati clinici) e
      4 fold interni dentro ogni training esterno, generati con le funzioni del repo;
    - z-score per sequenza fittato SOLO sui pazienti reali del training del blocco;
    - un modello separato per ciascun target (OS_1y, PFS_1y);
    - selezione dell'iperparametro sui fold interni (media dell'AUC a livello
      paziente; a parità vince il candidato più regolarizzato/più semplice),
      refit sul training esterno e predizione sul fold esterno;
    - probabilità mediate sui timepoint dello stesso paziente, AUC a livello paziente
      sulle predizioni OOF dei 5 fold (pooled).

Griglia dei candidati (20 per target)
    vista delle 4 sequenze: `mean` (768) oppure `concat` (3072)
    riduzione: nessuna oppure PCA a 10 componenti (fittata sul training del blocco)
    C (inverso della forza della regolarizzazione L2): 1e-4, 1e-3, 1e-2, 1e-1, 1

Esperimenti
    E1  Nested CV con seed 42: stessi fold di MLP e AE, confronto diretto.
    E2  Nested CV ripetuta con molti seed: quanto cambia l'AUC cambiando solo i fold.
    E3  Etichette permutate (seed 42): distribuzione dell'AUC quando il segnale non
        esiste per costruzione e p-value del risultato vero.
    E4  Segnale artificiale (controllo positivo): ai pazienti positivi si sposta di
        `delta` deviazioni standard un gruppo di 20 feature. Dimostra che la pipeline
        il segnale lo trova, quando c'è.
    E5  Una sequenza alla volta (T1, T1gd, T2, Flair), su più seed.
    E6  Aumento con i sintetici (quota 0, 0.5, 1, tutti), su più seed: i sintetici
        con entrambi i genitori nel training del blocco entrano con le etichette dei
        genitori; la validazione resta solo su pazienti reali.
    E7  Etichette permutate per ogni singola sequenza, con l'AUC mediata su 3 seed:
        dice se le differenze tra sequenze viste in E5 (es. T1gd molto sotto 0.5)
        sono compatibili con il caso.
"""

from __future__ import annotations

import os

# Un thread per processo: il parallelismo è tra processi (joblib), non dentro BLAS
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import copy
import json
import logging
import sys
import time
import warnings
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.loader import extract_real_patient_id
from src.data.splitter import (
    generate_inner_patient_splits,
    generate_patient_folds,
    get_synthetic_ids_within_train_patients,
)
from src.evaluation.bootstrap_ci import compute_patient_bootstrap_ci
from src.preprocessing.aggregator import aggregate_sequences
from src.preprocessing.scaler import PerSequenceStandardScaler
from src.training.nested_cv import load_real_internal_dataset
from src.utils.config import ConfigLoader

TARGETS = ("OS_1y", "PFS_1y")
SEQUENCES = ("T1", "T1gd", "T2", "Flair")
C_GRID = (1e-4, 1e-3, 1e-2, 1e-1, 1.0)
REDUCERS = ("none", "pca10")
PCA_COMPONENTS = 10
VIEWS_ALL = ("mean", "concat")
# Ordine di preferenza a parità di AUC interna: prima il più semplice
VIEW_RANK = {"mean": 0, "concat": 1, **{f"seq:{s}": 0 for s in SEQUENCES}}
REDUCER_RANK = {"pca10": 0, "none": 1}

# E4: numero di feature che ricevono il segnale artificiale (per target)
N_SIGNAL_FEATURES = 20
SIGNAL_DELTAS = (0.0, 0.1, 0.2, 0.3, 0.5)
# E6: quote di sintetici rispetto al numero di pazienti reali di training (inf = tutti)
SYNTH_RATIOS = (0.0, 0.5, 1.0, float("inf"))

# Un candidato: (target, vista, riduzione, C)
Candidate = tuple[str, str, str, float]


# ----------------------------------------------------------------------------
# Dati: blocchi train/val già scalati e cache dei fold
# ----------------------------------------------------------------------------
@dataclass(frozen=True)
class Block:
    """Un training e la sua validazione, già scalati, in forma (n, 4, 768)."""

    train_tokens: np.ndarray
    train_base_ids: np.ndarray
    val_tokens: np.ndarray
    val_base_ids: np.ndarray
    # Sintetici con ENTRAMBI i genitori nel training del blocco (vuoto se non richiesti)
    synth_tokens: np.ndarray
    synth_ids: np.ndarray


@dataclass(frozen=True)
class FoldCache:
    fold_idx: int
    outer: Block
    inner: tuple[Block, ...]


def _base_ids(df: pd.DataFrame) -> pd.Series:
    return df["patient_id"].astype(str).apply(extract_real_patient_id)


def _make_block(
    df_real: pd.DataFrame,
    real_base: pd.Series,
    train_pids: tuple[str, ...],
    val_pids: tuple[str, ...],
    df_synth: pd.DataFrame | None,
    cfg: SimpleNamespace,
) -> Block:
    df_tr = df_real.loc[real_base.isin(train_pids)]
    df_va = df_real.loc[real_base.isin(val_pids)]
    # Lo scaler vede solo i reali del training: lo spazio delle feature non cambia
    # al variare della quota di sintetici
    scaler = PerSequenceStandardScaler(cfg).fit(df_tr)
    agg_tr = aggregate_sequences(scaler.transform(df_tr), config=cfg)
    agg_va = aggregate_sequences(scaler.transform(df_va), config=cfg)

    n_feat = agg_tr.features.shape[-1]
    synth_tokens = np.empty((0, len(SEQUENCES), n_feat), dtype=np.float32)
    synth_ids = np.empty(0, dtype=str)
    if df_synth is not None:
        eligible = get_synthetic_ids_within_train_patients(df_synth, train_pids)
        if eligible:
            df_s = df_synth.loc[df_synth["patient_id"].isin(eligible)]
            agg_s = aggregate_sequences(scaler.transform(df_s), config=cfg)
            synth_tokens = agg_s.features
            synth_ids = np.asarray(agg_s.patient_ids)

    return Block(
        train_tokens=agg_tr.features,
        train_base_ids=np.asarray(agg_tr.base_patient_ids),
        val_tokens=agg_va.features,
        val_base_ids=np.asarray(agg_va.base_patient_ids),
        synth_tokens=synth_tokens,
        synth_ids=synth_ids,
    )


def build_cache(
    df_real: pd.DataFrame,
    cfg: SimpleNamespace,
    seed: int,
    df_synth: pd.DataFrame | None = None,
) -> list[FoldCache]:
    """Fold esterni e interni per `seed`, con le stesse funzioni della Nested CV del repo."""
    cfg = copy.deepcopy(cfg)
    cfg.experiment.random_seed = int(seed)
    real_base = _base_ids(df_real)
    cache = []
    for fold in generate_patient_folds(df_real, config=cfg, df_synth=None):
        outer = _make_block(
            df_real,
            real_base,
            fold.train_real_patient_ids,
            fold.val_real_patient_ids,
            df_synth,
            cfg,
        )
        df_outer_train = df_real.loc[real_base.isin(fold.train_real_patient_ids)]
        inner = tuple(
            _make_block(
                df_real,
                real_base,
                split.train_real_patient_ids,
                split.val_real_patient_ids,
                df_synth,
                cfg,
            )
            for split in generate_inner_patient_splits(
                df_outer_train, config=cfg, outer_fold_idx=fold.fold_idx
            )
        )
        cache.append(FoldCache(fold_idx=fold.fold_idx, outer=outer, inner=inner))
    return cache


# ----------------------------------------------------------------------------
# Modello
# ----------------------------------------------------------------------------
def _view(tokens: np.ndarray, view: str) -> np.ndarray:
    if view == "mean":
        return tokens.mean(axis=1)
    if view == "concat":
        return tokens.reshape(len(tokens), -1)
    if view.startswith("seq:"):
        return tokens[:, SEQUENCES.index(view[4:])]
    raise ValueError(f"Vista sconosciuta: {view}")


def _training_set(
    block: Block,
    labels: pd.DataFrame,
    synth_labels: pd.DataFrame | None,
    ratio: float,
    rng_seed: int,
) -> tuple[np.ndarray, pd.DataFrame]:
    """Reali del training più (se ratio > 0) una quota di sintetici eleggibili."""
    tokens = block.train_tokens
    y = labels.loc[block.train_base_ids].reset_index(drop=True)
    if ratio > 0 and len(block.synth_ids) > 0:
        if synth_labels is None:
            raise ValueError("Servono le etichette dei sintetici per ratio > 0.")
        n_patients = len(set(block.train_base_ids))
        k = len(block.synth_ids) if np.isinf(ratio) else round(ratio * n_patients)
        k = min(k, len(block.synth_ids))
        pick = np.random.default_rng(rng_seed).permutation(len(block.synth_ids))[:k]
        tokens = np.concatenate([tokens, block.synth_tokens[pick]])
        y_s = synth_labels.loc[block.synth_ids[pick]].reset_index(drop=True)
        y = pd.concat([y, y_s], ignore_index=True)
    return tokens, y


def _predict_block(
    block: Block,
    candidates: list[Candidate],
    labels: pd.DataFrame,
    synth_labels: pd.DataFrame | None,
    ratio: float,
    rng_seed: int,
) -> dict[Candidate, np.ndarray]:
    """Allena ogni candidato sul training del blocco e predice sulla sua validazione.

    La PCA dipende solo da (vista, riduzione): si fitta una volta e si riusa per
    tutti i C e i target.
    """
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression

    tokens_tr, y_tr = _training_set(block, labels, synth_labels, ratio, rng_seed)
    by_space: dict[tuple[str, str], list[Candidate]] = defaultdict(list)
    for cand in candidates:
        by_space[(cand[1], cand[2])].append(cand)

    out: dict[Candidate, np.ndarray] = {}
    for (view, reducer), cands in by_space.items():
        x_tr = _view(tokens_tr, view)
        x_va = _view(block.val_tokens, view)
        if reducer == "pca10":
            pca = PCA(n_components=min(PCA_COMPONENTS, len(x_tr) - 1), random_state=0)
            x_tr = pca.fit_transform(x_tr)
            x_va = pca.transform(x_va)
        for cand in cands:
            target, _, _, c_value = cand
            clf = LogisticRegression(C=c_value, max_iter=5000)
            clf.fit(x_tr, y_tr[target].to_numpy())
            out[cand] = clf.predict_proba(x_va)[:, 1]
    return out


def _patient_level(
    base_ids: np.ndarray, probs: np.ndarray, labels: pd.Series
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Media delle probabilità sui timepoint dello stesso paziente."""
    prob = pd.Series(probs).groupby(base_ids).mean()
    return prob.index.to_numpy(), labels.loc[prob.index].to_numpy(), prob.to_numpy()


def _auc(y: np.ndarray, p: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score

    return float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else float("nan")


def _selection_key(cand: Candidate, score: float) -> tuple:
    _, view, reducer, c_value = cand
    # AUC interna più alta; a parità: C più piccolo, vista e riduzione più semplici
    return (-score, c_value, VIEW_RANK[view], REDUCER_RANK[reducer])


def nested_cv(
    cache: list[FoldCache],
    labels: pd.DataFrame,
    views: tuple[str, ...] = VIEWS_ALL,
    synth_labels: pd.DataFrame | None = None,
    ratio: float = 0.0,
    seed: int = 0,
    keep_details: bool = False,
) -> dict:
    """Nested CV completa. Restituisce l'AUC OOF pooled e (opzionale) i dettagli."""
    grid = [
        (t, v, r, c) for t in TARGETS for v in views for r in REDUCERS for c in C_GRID
    ]
    oof = {t: ([], [], []) for t in TARGETS}  # id, y, prob
    fold_rows = []
    inner_rows = []
    for fc in cache:
        scores: dict[Candidate, list[float]] = defaultdict(list)
        for j, blk in enumerate(fc.inner):
            preds = _predict_block(
                blk,
                grid,
                labels,
                synth_labels,
                ratio,
                rng_seed=seed * 10_000 + fc.fold_idx * 100 + j,
            )
            for cand, probs in preds.items():
                _, y, p = _patient_level(blk.val_base_ids, probs, labels[cand[0]])
                scores[cand].append(_auc(y, p))
        mean_scores = {c: float(np.nanmean(v)) for c, v in scores.items()}
        selected = {
            t: min(
                (c for c in grid if c[0] == t),
                key=lambda c: _selection_key(c, mean_scores[c]),
            )
            for t in TARGETS
        }
        preds = _predict_block(
            fc.outer,
            list(selected.values()),
            labels,
            synth_labels,
            ratio,
            rng_seed=seed * 10_000 + fc.fold_idx * 100 + 99,
        )
        for t, cand in selected.items():
            ids, y, p = _patient_level(fc.outer.val_base_ids, preds[cand], labels[t])
            oof[t][0].extend(ids)
            oof[t][1].extend(y)
            oof[t][2].extend(p)
            fold_rows.append(
                {
                    "fold": fc.fold_idx,
                    "target": t,
                    "view": cand[1],
                    "reducer": cand[2],
                    "C": cand[3],
                    "inner_auc": mean_scores[cand],
                    "outer_auc": _auc(y, p),
                    "n_val_patients": len(ids),
                }
            )
        if keep_details:
            for cand, s in mean_scores.items():
                inner_rows.append(
                    {
                        "fold": fc.fold_idx,
                        "target": cand[0],
                        "view": cand[1],
                        "reducer": cand[2],
                        "C": cand[3],
                        "inner_auc_mean": s,
                        "selected": selected[cand[0]] == cand,
                    }
                )

    result = {
        "auc": {t: _auc(np.asarray(oof[t][1]), np.asarray(oof[t][2])) for t in TARGETS},
        "fold_auc_mean": {
            t: float(
                np.nanmean([r["outer_auc"] for r in fold_rows if r["target"] == t])
            )
            for t in TARGETS
        },
    }
    if keep_details:
        result["folds"] = fold_rows
        result["inner"] = inner_rows
        result["oof"] = {
            t: pd.DataFrame(
                {"patient_id": oof[t][0], "y_true": oof[t][1], "y_prob": oof[t][2]}
            )
            for t in TARGETS
        }
    return result


# ----------------------------------------------------------------------------
# Job eseguiti in parallelo (ognuno ricostruisce la sua cache: è veloce e
# evita di trasferire array tra processi)
# ----------------------------------------------------------------------------
def _quiet() -> None:
    logging.disable(logging.WARNING)
    warnings.filterwarnings("ignore")


def job_nested(
    df_real,
    cfg,
    labels,
    seed,
    views=VIEWS_ALL,
    df_synth=None,
    synth_labels=None,
    ratio=0.0,
    keep_details=False,
):
    _quiet()
    cache = build_cache(df_real, cfg, seed, df_synth=df_synth if ratio > 0 else None)
    return nested_cv(
        cache,
        labels,
        views=views,
        synth_labels=synth_labels,
        ratio=ratio,
        seed=seed,
        keep_details=keep_details,
    )


def job_permutations(df_real, cfg, labels, seed, perm_indices, perm_seed):
    _quiet()
    cache = build_cache(df_real, cfg, seed)
    out = []
    for k in perm_indices:
        # Si mescolano le coppie (OS, PFS) tra i pazienti: restano coerenti tra loro
        rng = np.random.default_rng([perm_seed, k])
        perm = pd.DataFrame(
            labels.to_numpy()[rng.permutation(len(labels))],
            index=labels.index,
            columns=labels.columns,
        )
        res = nested_cv(cache, perm, seed=seed)
        out.append(
            {"permutation": k, **{f"{t}_roc_auc": res["auc"][t] for t in TARGETS}}
        )
    return out


def job_sequence_permutations(
    df_real, cfg, labels, seeds, view, perm_indices, perm_seed
):
    """Come `job_permutations`, ma per una sola vista e con l'AUC mediata su più seed.

    L'indice -1 corrisponde alle etichette vere.
    """
    _quiet()
    caches = [build_cache(df_real, cfg, s) for s in seeds]
    out = []
    for k in perm_indices:
        perm = labels
        if k >= 0:
            rng = np.random.default_rng([perm_seed, k])
            perm = pd.DataFrame(
                labels.to_numpy()[rng.permutation(len(labels))],
                index=labels.index,
                columns=labels.columns,
            )
        aucs = [
            nested_cv(c, perm, views=(view,), seed=s)["auc"]
            for c, s in zip(caches, seeds)
        ]
        out.append(
            {
                "view": view,
                "permutation": k,
                **{
                    f"{t}_roc_auc": float(np.mean([a[t] for a in aucs]))
                    for t in TARGETS
                },
            }
        )
    return out


def plant_signal(df_real: pd.DataFrame, delta: float, seed: int) -> pd.DataFrame:
    """Sposta di `delta` std un gruppo di feature nei pazienti con etichetta 1."""
    feat_cols = [c for c in df_real.columns if c.startswith("f") and c[1:].isdigit()]
    values = df_real[feat_cols].to_numpy(dtype=np.float64, copy=True)
    feat_std = values.std(axis=0)
    chosen = np.random.default_rng(seed).choice(
        len(feat_cols), size=N_SIGNAL_FEATURES * len(TARGETS), replace=False
    )
    for i, t in enumerate(TARGETS):
        idx = chosen[i * N_SIGNAL_FEATURES : (i + 1) * N_SIGNAL_FEATURES]
        pos = np.flatnonzero(df_real[t].to_numpy() == 1)
        values[np.ix_(pos, idx)] += delta * feat_std[idx]
    out = df_real.copy()
    out[feat_cols] = values.astype(np.float32)
    return out


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--config", default="configs/experiment_config.yaml")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--output-dir", default="results/logreg_nested_cv")
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Seed dei fold di E1/E3/E4 (default: quello del config, 42).",
    )
    parser.add_argument(
        "--n-seeds", type=int, default=30, help="Seed per E2 (default 30)."
    )
    parser.add_argument(
        "--n-seeds-small", type=int, default=10, help="Seed per E5 ed E6 (default 10)."
    )
    parser.add_argument("--n-permutations", type=int, default=200)
    parser.add_argument(
        "--n-permutations-seq",
        type=int,
        default=100,
        help="Permutazioni per ciascuna sequenza in E7 (default 100).",
    )
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument(
        "--experiments",
        default="e1,e2,e3,e4,e5,e6,e7",
        help="Sottoinsieme da eseguire, es. 'e1,e3'.",
    )
    return parser.parse_args()


def _ci(values: np.ndarray) -> dict[str, float]:
    return {
        "mean": float(np.mean(values)),
        "std": float(np.std(values, ddof=1)),
        "min": float(np.min(values)),
        "p2.5": float(np.percentile(values, 2.5)),
        "median": float(np.median(values)),
        "p97.5": float(np.percentile(values, 97.5)),
        "max": float(np.max(values)),
    }


def main() -> int:
    args = _parse_args()
    from joblib import Parallel, delayed

    _quiet()
    cfg = ConfigLoader(args.config).get_config()
    cfg.preprocessing.aggregation.strategy = "tokens"
    seed = int(cfg.experiment.random_seed) if args.seed is None else args.seed
    todo = {e.strip().lower() for e in args.experiments.split(",") if e.strip()}

    data_dir = Path(args.data_dir)
    out_dir = Path(args.output_dir)
    (out_dir / "tables").mkdir(parents=True, exist_ok=True)
    (out_dir / "figures").mkdir(parents=True, exist_ok=True)

    df_real = load_real_internal_dataset(data_dir)
    real_base = _base_ids(df_real)
    labels = (
        df_real.assign(base=real_base)
        .groupby("base")[list(TARGETS)]
        .first()
        .astype(int)
    )
    df_synth = pd.read_csv(data_dir / "synthetic_with_labels.csv")
    synth_labels = df_synth.groupby("patient_id")[list(TARGETS)].first().astype(int)

    pool = Parallel(n_jobs=args.n_jobs, backend="loky")
    summary_path = out_dir / "summary.json"
    summary: dict = (
        json.loads(summary_path.read_text()) if summary_path.exists() else {}
    )
    summary["protocol"] = {
        "outer_folds": int(cfg.splitting.n_splits),
        "inner_folds": int(cfg.tuning.inner_n_splits),
        "views": list(VIEWS_ALL),
        "reducers": list(REDUCERS),
        "pca_components": PCA_COMPONENTS,
        "C_grid": list(C_GRID),
        "n_candidates_per_target": len(VIEWS_ALL) * len(REDUCERS) * len(C_GRID),
        "selection": "media AUC paziente sui fold interni; a parità C minore",
        "patient_aggregation": "media delle probabilità sui timepoint",
    }

    def save() -> None:
        summary_path.write_text(json.dumps(summary, indent=2))

    seeds_e2 = list(range(args.n_seeds))
    seeds_small = list(range(args.n_seeds_small))

    # E1 ---------------------------------------------------------------------
    if "e1" in todo:
        t0 = time.time()
        res = job_nested(df_real, cfg, labels, seed, keep_details=True)
        folds_df = pd.DataFrame(res["folds"])
        folds_df.to_csv(out_dir / "tables" / "e1_outer_folds.csv", index=False)
        pd.DataFrame(res["inner"]).to_csv(
            out_dir / "tables" / "e1_inner_candidates.csv", index=False
        )
        pd.concat(
            [df.assign(target=t) for t, df in res["oof"].items()], ignore_index=True
        ).to_csv(out_dir / "tables" / "e1_oof_predictions.csv", index=False)
        e1 = {"seed": seed}
        for t in TARGETS:
            oof = res["oof"][t]
            from sklearn.metrics import roc_auc_score

            ci = compute_patient_bootstrap_ci(
                oof["y_true"].to_numpy(),
                oof["y_prob"].to_numpy(),
                roc_auc_score,
                n_resamples=2000,
                confidence_level=0.95,
                stratified=True,
                random_state=seed,
            )
            ft = folds_df[folds_df["target"] == t]
            e1[t] = {
                "oof_auc": res["auc"][t],
                "oof_bootstrap_ci": [ci.ci_low, ci.ci_high],
                "fold_auc_mean": res["fold_auc_mean"][t],
                "fold_auc": ft["outer_auc"].round(4).tolist(),
                "inner_auc_of_selected": ft["inner_auc"].round(4).tolist(),
                "selected": ft[["view", "reducer", "C"]].to_dict("records"),
            }
        summary["e1_nested_seed42"] = e1
        save()
        print(
            f"E1 ({time.time() - t0:.0f}s): "
            + ", ".join(f"{t} AUC = {res['auc'][t]:.3f}" for t in TARGETS)
        )

    # E2 ---------------------------------------------------------------------
    if "e2" in todo:
        t0 = time.time()
        results = pool(delayed(job_nested)(df_real, cfg, labels, s) for s in seeds_e2)
        e2 = pd.DataFrame(
            [
                {
                    "seed": s,
                    **{f"{t}_roc_auc": r["auc"][t] for t in TARGETS},
                    **{f"{t}_fold_mean": r["fold_auc_mean"][t] for t in TARGETS},
                }
                for s, r in zip(seeds_e2, results)
            ]
        )
        e2.to_csv(out_dir / "tables" / "e2_seeds.csv", index=False)
        summary["e2_seeds"] = {
            "seeds": seeds_e2,
            **{t: _ci(e2[f"{t}_roc_auc"].to_numpy()) for t in TARGETS},
        }
        save()
        print(
            f"E2 ({time.time() - t0:.0f}s): "
            + ", ".join(
                f"{t} media {e2[f'{t}_roc_auc'].mean():.3f} "
                f"[{e2[f'{t}_roc_auc'].min():.3f}, {e2[f'{t}_roc_auc'].max():.3f}]"
                for t in TARGETS
            )
        )

    # E3 ---------------------------------------------------------------------
    if "e3" in todo:
        t0 = time.time()
        observed = job_nested(df_real, cfg, labels, seed)["auc"]
        n_chunks = min(args.n_permutations, 48)
        chunks = np.array_split(np.arange(args.n_permutations), n_chunks)
        rows = [
            r
            for part in pool(
                delayed(job_permutations)(
                    df_real, cfg, labels, seed, ch.tolist(), 12345
                )
                for ch in chunks
            )
            for r in part
        ]
        perm = pd.DataFrame(rows).sort_values("permutation")
        perm.to_csv(out_dir / "tables" / "e3_permutation_aucs.csv", index=False)
        e3: dict[str, Any] = {"seed": seed, "n_permutations": len(perm)}
        for t in TARGETS:
            null = perm[f"{t}_roc_auc"].to_numpy()
            e3[t] = {
                "observed_auc": observed[t],
                "null": _ci(null),
                "fraction_null_below_0.40": float((null < 0.40).mean()),
                "fraction_null_below_observed": float((null < observed[t]).mean()),
                # p-value a una coda: quanto spesso il caso fa meglio o uguale al vero
                "p_value": float(((null >= observed[t]).sum() + 1) / (len(null) + 1)),
            }
        summary["e3_permutation"] = e3
        save()
        print(
            f"E3 ({time.time() - t0:.0f}s): "
            + ", ".join(
                f"{t} vera {e3[t]['observed_auc']:.3f}, caso 95% "
                f"[{e3[t]['null']['p2.5']:.3f}, {e3[t]['null']['p97.5']:.3f}], "
                f"p = {e3[t]['p_value']:.3f}"
                for t in TARGETS
            )
        )

    # E4 ---------------------------------------------------------------------
    if "e4" in todo:
        t0 = time.time()
        results = pool(
            delayed(job_nested)(plant_signal(df_real, d, seed), cfg, labels, seed)
            for d in SIGNAL_DELTAS
        )
        e4 = pd.DataFrame(
            [
                {"delta_std": d, **{f"{t}_roc_auc": r["auc"][t] for t in TARGETS}}
                for d, r in zip(SIGNAL_DELTAS, results)
            ]
        )
        e4.to_csv(out_dir / "tables" / "e4_planted_signal.csv", index=False)
        summary["e4_planted_signal"] = {
            "seed": seed,
            "n_signal_features": N_SIGNAL_FEATURES,
            "results": e4.to_dict("records"),
        }
        save()
        print(f"E4 ({time.time() - t0:.0f}s):")
        print(e4.round(3).to_string(index=False))

    # E5 ---------------------------------------------------------------------
    if "e5" in todo:
        t0 = time.time()
        variants = {
            "all (mean/concat)": VIEWS_ALL,
            **{s: (f"seq:{s}",) for s in SEQUENCES},
        }
        jobs = [(name, s) for name in variants for s in seeds_small]
        results = pool(
            delayed(job_nested)(df_real, cfg, labels, s, views=variants[name])
            for name, s in jobs
        )
        e5 = pd.DataFrame(
            [
                {
                    "sequences": name,
                    "seed": s,
                    **{f"{t}_roc_auc": r["auc"][t] for t in TARGETS},
                }
                for (name, s), r in zip(jobs, results)
            ]
        )
        e5.to_csv(out_dir / "tables" / "e5_per_sequence.csv", index=False)
        agg = e5.groupby("sequences", sort=False)[
            [f"{t}_roc_auc" for t in TARGETS]
        ].agg(["mean", "std", "min", "max"])
        summary["e5_per_sequence"] = {
            "seeds": seeds_small,
            "results": {
                name: {t: _ci(g[f"{t}_roc_auc"].to_numpy()) for t in TARGETS}
                for name, g in e5.groupby("sequences", sort=False)
            },
        }
        save()
        print(f"E5 ({time.time() - t0:.0f}s):")
        print(agg.round(3).to_string())

    # E6 ---------------------------------------------------------------------
    if "e6" in todo:
        t0 = time.time()
        jobs = [(r, s) for r in SYNTH_RATIOS for s in seeds_small]
        results = pool(
            delayed(job_nested)(
                df_real,
                cfg,
                labels,
                s,
                df_synth=df_synth,
                synth_labels=synth_labels,
                ratio=r,
            )
            for r, s in jobs
        )
        e6 = pd.DataFrame(
            [
                {
                    "ratio": "all" if np.isinf(r) else r,
                    "seed": s,
                    **{f"{t}_roc_auc": res["auc"][t] for t in TARGETS},
                }
                for (r, s), res in zip(jobs, results)
            ]
        )
        e6.to_csv(out_dir / "tables" / "e6_synthetic_ratio.csv", index=False)
        base = e6[e6["ratio"] == 0.0].set_index("seed")
        e6_sum = {"seeds": seeds_small, "results": {}}
        for r, g in e6.groupby("ratio", sort=False):
            g = g.set_index("seed")
            e6_sum["results"][str(r)] = {
                t: {
                    **_ci(g[f"{t}_roc_auc"].to_numpy()),
                    # Stessi fold per ogni quota: confronto appaiato seed per seed
                    "mean_diff_vs_ratio0": float(
                        (g[f"{t}_roc_auc"] - base[f"{t}_roc_auc"]).mean()
                    ),
                    "n_seeds_better_than_ratio0": int(
                        (g[f"{t}_roc_auc"] > base[f"{t}_roc_auc"]).sum()
                    ),
                }
                for t in TARGETS
            }
        summary["e6_synthetic_ratio"] = e6_sum
        save()
        print(f"E6 ({time.time() - t0:.0f}s):")
        print(
            e6.groupby("ratio", sort=False)[[f"{t}_roc_auc" for t in TARGETS]]
            .agg(["mean", "std"])
            .round(3)
            .to_string()
        )

    # E7 ---------------------------------------------------------------------
    if "e7" in todo:
        t0 = time.time()
        seeds_e7 = [0, 1, 2]
        views = [f"seq:{s}" for s in SEQUENCES]
        indices = np.arange(-1, args.n_permutations_seq)
        chunks = np.array_split(indices, max(1, min(len(indices), 12)))
        rows = [
            r
            for part in pool(
                delayed(job_sequence_permutations)(
                    df_real, cfg, labels, seeds_e7, v, ch.tolist(), 777
                )
                for v in views
                for ch in chunks
            )
            for r in part
        ]
        e7 = pd.DataFrame(rows).sort_values(["view", "permutation"])
        e7.to_csv(out_dir / "tables" / "e7_sequence_permutations.csv", index=False)
        e7_sum: dict[str, Any] = {
            "seeds": seeds_e7,
            "n_permutations": int(args.n_permutations_seq),
        }
        print(f"E7 ({time.time() - t0:.0f}s):")
        for v, g in e7.groupby("view", sort=False):
            v_key = str(v)
            obs = g[g["permutation"] == -1].iloc[0]
            null = g[g["permutation"] >= 0]
            e7_sum[v_key] = {}
            for t in TARGETS:
                n = null[f"{t}_roc_auc"].to_numpy()
                o = float(obs[f"{t}_roc_auc"])
                e7_sum[v_key][t] = {
                    "observed_auc_mean_3_seeds": o,
                    "null": _ci(n),
                    # Due code: quanto è insolito il valore vero, sopra o sotto
                    "p_value_upper": float(((n >= o).sum() + 1) / (len(n) + 1)),
                    "p_value_lower": float(((n <= o).sum() + 1) / (len(n) + 1)),
                }
                print(
                    f"  {v_key} {t}: vera {o:.3f} | caso media {n.mean():.3f} "
                    f"[{np.percentile(n, 2.5):.3f}, {np.percentile(n, 97.5):.3f}] | "
                    f"p sopra {e7_sum[v_key][t]['p_value_upper']:.3f}, "
                    f"p sotto {e7_sum[v_key][t]['p_value_lower']:.3f}"
                )
        summary["e7_sequence_permutation"] = e7_sum
        save()

    _make_figures(out_dir)
    print(f"\nRisultati in {out_dir}")
    return 0


def _make_figures(out_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tables = out_dir / "tables"
    summary = json.loads((out_dir / "summary.json").read_text())

    # Figura 1: caso (permutazioni) e variabilità dei fold (seed) a confronto
    perm_path, seeds_path = tables / "e3_permutation_aucs.csv", tables / "e2_seeds.csv"
    if perm_path.exists() and seeds_path.exists():
        perm, seeds = pd.read_csv(perm_path), pd.read_csv(seeds_path)
        fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
        bins = np.linspace(0.1, 0.9, 33)
        for ax, t in zip(axes, TARGETS):
            ax.hist(
                perm[f"{t}_roc_auc"],
                bins=bins,
                density=True,
                color="#9aa7b8",
                edgecolor="white",
                label="etichette permutate (seed 42)",
            )
            ax.hist(
                seeds[f"{t}_roc_auc"],
                bins=bins,
                density=True,
                histtype="step",
                linewidth=2,
                color="#2a6f97",
                label="etichette vere, seed diversi",
            )
            obs = summary["e3_permutation"][t]["observed_auc"]
            ax.axvline(
                obs,
                color="#c0392b",
                linewidth=2,
                label=f"etichette vere, seed 42 ({obs:.2f})",
            )
            ax.axvline(0.5, color="black", linestyle=":")
            ax.set_title(f"{t}: p = {summary['e3_permutation'][t]['p_value']:.2f}")
            ax.set_xlabel("ROC-AUC OOF (livello paziente)")
            ax.legend(fontsize=8)
        axes[0].set_ylabel("densità")
        fig.tight_layout()
        fig.savefig(out_dir / "figures" / "e2_e3_seeds_vs_permutations.png", dpi=200)
        plt.close(fig)

    # Figura 2: controllo positivo, singole sequenze, sintetici
    paths = [
        tables / f
        for f in (
            "e4_planted_signal.csv",
            "e5_per_sequence.csv",
            "e6_synthetic_ratio.csv",
        )
    ]
    if all(p.exists() for p in paths):
        e4, e5, e6 = (pd.read_csv(p) for p in paths)
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        colors = {"OS_1y": "#2a6f97", "PFS_1y": "#e07a5f"}
        for t in TARGETS:
            axes[0].plot(
                e4["delta_std"], e4[f"{t}_roc_auc"], "o-", color=colors[t], label=t
            )
        axes[0].set_xlabel("segnale aggiunto (deviazioni standard)")
        axes[0].set_ylabel("ROC-AUC OOF")
        axes[0].set_title("E4: segnale artificiale")
        for ax, df, col, title in (
            (axes[1], e5, "sequences", "E5: una sequenza alla volta"),
            (axes[2], e6, "ratio", "E6: quota di sintetici"),
        ):
            groups = list(dict.fromkeys(df[col].astype(str)))
            x = np.arange(len(groups))
            for k, t in enumerate(TARGETS):
                g = df.assign(_g=df[col].astype(str)).groupby("_g", sort=False)[
                    f"{t}_roc_auc"
                ]
                m, s = g.mean().loc[groups], g.std().loc[groups]
                ax.errorbar(
                    x + (k - 0.5) * 0.2,
                    m,
                    yerr=s,
                    fmt="o",
                    capsize=4,
                    color=colors[t],
                    label=t,
                )
            ax.set_xticks(x, groups, rotation=15)
            ax.set_title(title + " (media ± std sui seed)")
        for ax in axes:
            ax.axhline(0.5, color="black", linestyle=":")
            ax.set_ylim(0.2, 1.02)
            ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out_dir / "figures" / "e4_e5_e6_controls.png", dpi=200)
        plt.close(fig)


if __name__ == "__main__":
    raise SystemExit(main())
