#!/usr/bin/env python3
from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

# Assicura che la root del repository sia importabile se eseguito come `python scripts/run_nested_cv.py`
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _parse_args() -> argparse.Namespace:
    """Legge gli argomenti da riga di comando per lanciare la Nested CV su soli dati reali."""
    parser = argparse.ArgumentParser(
        description=(
            "Esegue la Nested CV a livello paziente sui soli dati reali "
            "usando un file di configurazione YAML validato."
        )
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "configs" / "experiment_config.yaml",
        help="Percorso al file experiment_config.yaml.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=REPO_ROOT / "data",
        help="Cartella contenente real_with_labels.csv (es. /kaggle/input/<dataset>).",
    )
    parser.add_argument(
        "--real-filename",
        type=str,
        default="real_with_labels.csv",
        help="Nome del file CSV reale interno con etichette dentro --data-dir.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "results" / "nested_cv_real_only",
        help="Cartella di output per tabelle, configurazione congelata e grafici.",
    )
    parser.add_argument(
        "--cpu-only",
        action="store_true",
        help="Nasconde le GPU prima di importare TensorFlow per esecuzione deterministica su CPU.",
    )
    parser.add_argument(
        "--deterministic-ops",
        action="store_true",
        help="Abilita le operazioni deterministiche di TensorFlow.",
    )
    parser.add_argument(
        "--keras-verbose",
        type=int,
        choices=(0, 1, 2),
        default=0,
        help="Livello di verbosità di Keras model.fit (default: 0).",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Salta la generazione dei grafici PNG.",
    )
    parser.add_argument(
        "--skip-data-validation",
        action="store_true",
        help="Salta i controlli di validate_dataframe_integrity() (es. per test rapidi).",
    )
    return parser.parse_args()


def _print_summary(result) -> None:
    """Stampa a terminale il riepilogo delle metriche (AUC, F1, Accuracy) e della coerenza clinica."""
    from src.evaluation.metrics import SCALAR_METRIC_NAMES

    print("\n" + "=" * 78)
    print("RIEPILOGO NESTED CV SOLI DATI REALI (VALUTAZIONE A LIVELLO PAZIENTE UNICO)")
    print("=" * 78)

    for target in result.targets:
        print(f"\nTarget: {target}")
        print(
            f"  {'Metric':<14} {'Fold Mean (95% t-CI)':<28} {'Pooled OOF (95% Boot CI)'}"
        )
        print("  " + "-" * 72)
        # Stampa solo le metriche scalari attive (roc_auc, f1, accuracy)
        for metric in SCALAR_METRIC_NAMES:
            f_ci = result.fold_metric_summaries[target][metric]
            b_ci = result.oof_bootstrap_cis[target][metric]
            fold_str = (
                f"{f_ci.point_estimate:.3f} [{f_ci.ci_low:.3f}, {f_ci.ci_high:.3f}]"
            )
            oof_str = (
                f"{b_ci.point_estimate:.3f} [{b_ci.ci_low:.3f}, {b_ci.ci_high:.3f}]"
            )
            print(f"  {metric:<14} {fold_str:<28} {oof_str}")

        cm = result.oof_metrics_by_target[target]["confusion_matrix"]
        print(
            f"  Matrice di confusione OOF (N={result.oof_metrics_by_target[target]['n_patients']}): "
            f"TP={cm['tp']}, TN={cm['tn']}, FP={cm['fp']}, FN={cm['fn']}"
        )

    if result.clinical_consistency_raw is not None:
        cc = result.clinical_consistency_raw
        print("\nDiagnostica di Coerenza Clinica (Predizioni Originali Indipendenti):")
        print(
            f"  Violazioni probabilistiche (p_PFS > p_OS): "
            f"{cc.n_probability_violations}/{cc.n_patients} "
            f"(margine max={cc.max_probability_violation_margin:.4f})"
        )
        print(
            f"  Violazioni binarie (PFS=1, OS=0 @ {cc.decision_threshold:.2f}): "
            f"{cc.n_binary_violations}/{cc.n_patients}"
        )

    print("\nConfigurazione Canonica Congelata (Selezionata solo da CV interna):")
    print(f"  Candidate ID       : {result.canonical_m6_candidate.candidate_id}")
    print(
        f"  Aggregation        : {result.canonical_m6_candidate.aggregation_strategy}"
    )
    print(f"  Model overrides    : {result.canonical_m6_candidate.model_overrides}")
    print(f"  Ref. median epochs : {result.canonical_m6_median_epoch}")
    print("=" * 78 + "\n")


def main() -> int:
    """Punto di ingresso principale dello script CLI."""
    args = _parse_args()

    # Deve essere impostato PRIMA di importare TensorFlow
    if args.cpu_only:
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    logger = logging.getLogger(__name__)
    import tensorflow as tf

    if args.deterministic_ops:
        tf.config.experimental.enable_op_determinism()

    from src.training.nested_cv import (
        load_real_internal_dataset,
        run_nested_cv,
        save_nested_cv_artifacts,
    )
    from src.utils.config import ConfigLoader

    logger.info("Caricamento configurazione da %s", args.config)
    config = ConfigLoader(args.config).get_config()

    logger.info(
        "Caricamento coorte reale interna da %s", args.data_dir / args.real_filename
    )
    df_real = load_real_internal_dataset(
        data_dir=args.data_dir,
        filename=args.real_filename,
        validate=not args.skip_data_validation,
    )

    result = run_nested_cv(
        df_real=df_real,
        config=config,
        verbose=args.keras_verbose,
    )

    logger.info("Esecuzione del nested CV completata.")

    saved_artifacts = save_nested_cv_artifacts(result, output_dir=args.output_dir)
    logger.info(
        "Salvati %d file di tabelle/configurazione in %s",
        len(saved_artifacts),
        args.output_dir,
    )

    if not args.no_plots:
        from src.evaluation.plotting import generate_nested_cv_figures

        saved_figs = generate_nested_cv_figures(result, output_dir=args.output_dir)
        logger.info("Salvate %d figure in %s/figures", len(saved_figs), args.output_dir)

    _print_summary(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
