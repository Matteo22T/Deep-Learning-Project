"""
Script eseguibile per lanciare la Nested CV 5x4 dell'Autoencoder a due fasi
(Strategia A: tuning al 100% di sintetici in Fase 1, classificazione solo reali in Fase 2)
confrontando `Attention OFF` vs `Attention ON` sugli stessi 5 outer fold della baseline.

Esempio d'uso:
    uv run python scripts/run_autoencoder_nested_cv.py
    uv run python scripts/run_autoencoder_nested_cv.py --attention-modes both --synthetic-ratio 1.0
    uv run python scripts/run_autoencoder_nested_cv.py --attention-modes on --synthetic-ratio all
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.data.loader import validate_dataframe_integrity
from src.evaluation.metrics import SCALAR_METRIC_NAMES
from src.training.autoencoder_nested_cv import (
    AENestedCVResult,
    run_autoencoder_nested_cv,
    save_autoencoder_nested_cv_artifacts,
)
from src.training.nested_cv import load_real_internal_dataset
from src.utils.config import ConfigLoader

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def _parse_ratio(raw: str) -> float | None:
    if raw.strip().lower() in {"all", "none"}:
        return None
    val = float(raw)
    if val <= 0.0:
        raise argparse.ArgumentTypeError(
            f"--synthetic-ratio deve essere > 0 oppure 'all', ricevuto {raw!r}."
        )
    return val


def _load_synthetic_dataset(synth_path: Path) -> pd.DataFrame:
    if not synth_path.exists() or not synth_path.is_file():
        raise FileNotFoundError(f"Synthetic dataset not found: {synth_path}")
    df_synth = pd.read_csv(synth_path)
    if not df_synth["patient_id"].astype(str).str.contains("__", regex=False).all():
        raise ValueError(
            f"Non-synthetic patient IDs detected in {synth_path}; expected 'Host__Donor' format."
        )
    has_labels = {"OS_1y", "PFS_1y"}.issubset(df_synth.columns)
    validate_dataframe_integrity(
        df_synth,
        dataset_name=synth_path.name,
        expected_rows=len(df_synth),
        has_labels=has_labels,
    )
    return df_synth


def _build_ablation_summary_rows(
    results_by_mode: dict[bool, AENestedCVResult],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for attn_on, res in results_by_mode.items():
        p1_mse_mean = float(
            np.mean([r.phase1_best_val_mse for r in res.outer_fold_results])
        )
        for target in res.targets:
            for metric in SCALAR_METRIC_NAMES:
                oof_ci = res.oof_bootstrap_cis[target][metric]
                fold_ci = res.fold_metric_summaries[target][metric]
                rows.append(
                    {
                        "attention_on": attn_on,
                        "synthetic_ratio": res.synthetic_ratio,
                        "target": target,
                        "metric": metric,
                        "oof_point_estimate": oof_ci.point_estimate,
                        "oof_ci_low": oof_ci.ci_low,
                        "oof_ci_high": oof_ci.ci_high,
                        "fold_mean": fold_ci.point_estimate,
                        "phase1_outer_val_mse_mean": p1_mse_mean,
                        "canonical_latent_dim": res.canonical_candidate.latent_dim,
                        "canonical_clf_hidden_units": str(
                            list(res.canonical_candidate.clf_hidden_units)
                        ),
                    }
                )
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Esegue la Nested CV 5x4 dell'Autoencoder PCNSL (Attention OFF / ON)."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/experiment_config.yaml"),
        help="Percorso al file YAML centralizzato (default: configs/experiment_config.yaml).",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data"),
        help="Cartella contenente real_with_labels.csv e il CSV sintetico (default: data).",
    )
    parser.add_argument(
        "--real-file",
        type=str,
        default="real_with_labels.csv",
        help="Nome del file reale etichettato dentro --data-dir.",
    )
    parser.add_argument(
        "--synth-file",
        type=str,
        default="synthetic_with_labels.csv",
        help="Nome del file sintetico dentro --data-dir.",
    )
    parser.add_argument(
        "--attention-modes",
        choices=["both", "off", "on"],
        default="both",
        help="Varianti di ablazione da eseguire (default: both).",
    )
    parser.add_argument(
        "--synthetic-ratio",
        type=_parse_ratio,
        default=1.0,
        help="Quota sintetica Fase 1 rispetto ai reali di training (default: 1.0 = 100%%, oppure 'all').",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/autoencoder_nested_cv"),
        help="Cartella radice di output per tabelle, predizioni OOF e config canoniche.",
    )
    parser.add_argument(
        "--verbose",
        type=int,
        default=0,
        help="Livello di verbosità di Keras fit() (default: 0).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = ConfigLoader(args.config).get_config()

    df_real = load_real_internal_dataset(
        data_dir=args.data_dir,
        filename=args.real_file,
        validate=True,
    )
    df_synth = _load_synthetic_dataset(args.data_dir / args.synth_file)

    modes: list[bool]
    if args.attention_modes == "both":
        modes = [False, True]
    elif args.attention_modes == "off":
        modes = [False]
    else:
        modes = [True]

    ratio_tag = (
        "all"
        if args.synthetic_ratio is None
        else f"r{round(args.synthetic_ratio * 100)}"
    )
    results_by_mode: dict[bool, AENestedCVResult] = {}

    for attn_on in modes:
        mode_name = "attention_on" if attn_on else "attention_off"
        run_dir = args.output_dir / f"{ratio_tag}_{mode_name}"
        logger.info(
            "=== Avvio run %s (ratio=%s) -> %s ===",
            mode_name,
            args.synthetic_ratio,
            run_dir,
        )

        res = run_autoencoder_nested_cv(
            df_real=df_real,
            df_synth=df_synth,
            config=config,
            attention_on=attn_on,
            synthetic_ratio=args.synthetic_ratio,
            verbose=args.verbose,
        )
        saved = save_autoencoder_nested_cv_artifacts(res, run_dir)
        results_by_mode[attn_on] = res

        logger.info(
            "Completato %s | Canonico: %s (k=%d, hidden=%s, epoca=%d) | Artefatti in %s",
            mode_name,
            res.canonical_candidate.candidate_id,
            res.canonical_candidate.latent_dim,
            list(res.canonical_candidate.clf_hidden_units),
            res.canonical_median_epoch,
            saved["summary_metrics_csv"].parent,
        )

    summary_df = pd.DataFrame(_build_ablation_summary_rows(results_by_mode))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    ablation_csv = args.output_dir / f"ablation_comparison_{ratio_tag}.csv"
    summary_df.to_csv(ablation_csv, index=False)

    print("\n=== Riepilogo Autoencoder Nested CV ===")
    print(summary_df.to_string(index=False))
    print(f"\nTabella comparativa salvata in: {ablation_csv}")


if __name__ == "__main__":
    main()
