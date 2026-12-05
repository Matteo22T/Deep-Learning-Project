"""
Unit test veloci (senza addestramento TensorFlow/Keras reale) per la pipeline
Autoencoder a due fasi:
- `src/training/autoencoder_trainer.py` (split per gruppo, validazione, Fase 1 MSE mockata)
- `src/training/autoencoder_nested_cv.py` (orchestrazione Nested CV, splitter reale,
  scaler fit-only-on-real, anti-leakage genitori, riuso encoder per `latent_dim`, export)
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest
import yaml

from src.data.loader import get_synthetic_parents
from src.preprocessing.aggregator import AggregatedDataset
from src.training import autoencoder_nested_cv as ae_ncv
from src.training.autoencoder_nested_cv import (
    build_ae_candidate_grid,
    run_autoencoder_nested_cv,
    save_autoencoder_nested_cv_artifacts,
)
from src.training.autoencoder_trainer import (
    Phase1TrainingResult,
    make_phase2_trainer_config,
    split_synthetic_phase1_train_val,
    train_phase1_with_early_stopping,
)
from src.training.trainer import TrainingResult
from src.utils.config import ConfigLoader

_SEQUENCES = ("T1", "T1gd", "T2", "Flair")
_N_FEATURES = 16


class _DummyAutoencoder:
    """Stub leggero al posto di un `keras.Model` per testare `train_phase1_with_early_stopping`."""

    def __init__(self, n_sequences: int = 4, n_features: int = _N_FEATURES) -> None:
        self.inputs = [SimpleNamespace(shape=(None, n_sequences, n_features))]
        self.optimizer = SimpleNamespace(iterations=0)
        self.fit_calls: list[dict[str, Any]] = []

    def fit(
        self,
        x: np.ndarray,
        y: np.ndarray,
        validation_data: tuple[np.ndarray, np.ndarray],
        epochs: int,
        batch_size: int,
        shuffle: bool,
        callbacks: list[Any],
        verbose: int,
    ) -> SimpleNamespace:
        np.testing.assert_array_equal(x, y)
        np.testing.assert_array_equal(validation_data[0], validation_data[1])
        self.optimizer.iterations += 1
        self.fit_calls.append(
            {
                "n_train": len(x),
                "n_val": len(validation_data[0]),
                "epochs": epochs,
                "batch_size": batch_size,
                "shuffle": shuffle,
                "n_callbacks": len(callbacks),
                "verbose": verbose,
            }
        )
        return SimpleNamespace(
            history={
                "loss": [0.95, 0.72][:epochs],
                "val_loss": [0.90, 0.68][:epochs],
            }
        )


def _make_mini_config(tmp_path: Path) -> Any:
    """Crea una configurazione YAML ridotta (3 outer x 2 inner) per unit test."""
    raw = {
        "experiment": {
            "name": "test_ae_nested_cv",
            "random_seed": 42,
            "targets": ["OS_1y", "PFS_1y"],
        },
        "splitting": {
            "n_splits": 3,
            "synthetic_ratios": [0.0],
            "fold_seed_stride": 1,
            "quota_integer_tol": 1.0e-9,
        },
        "preprocessing": {
            "features": {"prefix": "f"},
            "sequences": {"order": list(_SEQUENCES)},
            "scaling": {"epsilon": 1.0e-8},
            "aggregation": {
                "strategy": "mean",
                "strict_sequences": True,
                "allow_duplicates": False,
            },
        },
        "evaluation": {
            "decision_threshold": 0.5,
            "patient_aggregation": "mean_prob",
            "bootstrap_resamples": 100,
            "bootstrap_stratified": True,
            "confidence_level": 0.95,
            "check_clinical_consistency": True,
            "run_exploratory_consistency_correction": False,
        },
        "tuning": {
            "protocol": "nested_cv",
            "inner_n_splits": 2,
            "inner_seed_stride": 100,
            "selection_metric": "roc_auc",
            "tie_breaker_metrics": ["f1", "accuracy"],
            "refit_epoch_strategy": "median_best_epoch",
            "search_space": {
                "aggregation_strategies": ["mean"],
            },
        },
        "autoencoder": {
            "aggregation_strategy": "tokens",
            "attention_modes": [False, True],
            "architecture": {
                "d_model": 16,
                "latent_dim": 8,
                "attention_on": True,
                "num_heads": 4,
                "ff_multiplier": 2,
                "encoder_dropout": 0.1,
                "decoder_dropout": 0.1,
                "l2": 1.0e-4,
                "latent_activation": None,
            },
            "phase1": {
                "include_real_train_unlabeled": False,
                "val_fraction": 0.25,
                "optimizer": "adam",
                "learning_rate": 1.0e-3,
                "clipnorm": 1.0,
                "batch_size": 4,
                "max_epochs": 2,
                "early_stopping": {
                    "monitor": "val_loss",
                    "patience": 2,
                    "restore_best_weights": True,
                },
            },
            "phase2": {
                "freeze_encoder": True,
                "hidden_units": [8],
                "activation": "relu",
                "dropout": 0.1,
                "l2": 1.0e-3,
                "optimizer": "adam",
                "learning_rate": 1.0e-3,
                "clipnorm": None,
                "loss_weights": {"OS_1y": 1.0, "PFS_1y": 1.0},
                "batch_size": 4,
                "max_epochs": 2,
                "early_stopping": {
                    "monitor": "val_loss",
                    "patience": 2,
                    "restore_best_weights": True,
                },
            },
            "search_space": {
                "latent_dim": [4, 8],
                "clf_hidden_units": [[], [8]],
                "clf_dropout": [0.1],
                "clf_l2": [1.0e-3],
            },
        },
    }
    cfg_path = tmp_path / "mini_ae_config.yaml"
    cfg_path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    return ConfigLoader(cfg_path).get_config()


def _make_mini_datasets(
    n_real_patients: int = 18,
    n_features: int = _N_FEATURES,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Costruisce un mini dataset reale (`000`, `001`, ...) e sintetici `P<host>__P<donor>`."""
    rng = np.random.default_rng(seed)
    real_rows: list[dict[str, Any]] = []
    real_ids = [f"{i:03d}" for i in range(n_real_patients)]

    for i, pid in enumerate(real_ids):
        label = 0 if i < n_real_patients // 2 else 1
        shift = 0.6 if label == 1 else -0.6
        for seq in _SEQUENCES:
            feats = rng.normal(loc=shift, scale=1.0, size=n_features)
            row: dict[str, Any] = {
                "patient_id": pid,
                "sequence": seq,
                "OS_1y": label,
                "PFS_1y": label,
            }
            for f_idx, val in enumerate(feats):
                row[f"f{f_idx}"] = float(val)
            real_rows.append(row)

    synth_rows: list[dict[str, Any]] = []
    for host in real_ids:
        for donor in real_ids:
            if host == donor:
                continue
            sid = f"P{host}__P{donor}"
            for seq in _SEQUENCES:
                feats = rng.normal(loc=0.0, scale=1.2, size=n_features)
                row = {"patient_id": sid, "sequence": seq}
                for f_idx, val in enumerate(feats):
                    row[f"f{f_idx}"] = float(val)
                synth_rows.append(row)

    return pd.DataFrame(real_rows), pd.DataFrame(synth_rows)


# =============================================================================
# 1. Unit test su `autoencoder_trainer.py` (zero TensorFlow)
# =============================================================================


def test_split_synthetic_phase1_groups_and_determinism() -> None:
    rng = np.random.default_rng(0)
    # 10 soggetti sintetici, ciascuno con 2 timepoint (20 campioni totali)
    base_ids = tuple(f"S{i // 2:02d}" for i in range(20))
    patient_ids = tuple(f"S{i // 2:02d}_t{i % 2}" for i in range(20))
    agg = AggregatedDataset(
        features=rng.standard_normal((20, 4, _N_FEATURES)).astype(np.float32),
        patient_ids=patient_ids,
        base_patient_ids=base_ids,
        os_1y=None,
        pfs_1y=None,
        sequences=None,
        sequence_order=_SEQUENCES,
        strategy="tokens",
    )

    x_tr1, x_va1 = split_synthetic_phase1_train_val(agg, val_fraction=0.2, seed=42)
    x_tr2, x_va2 = split_synthetic_phase1_train_val(agg, val_fraction=0.2, seed=42)

    assert len(x_tr1) + len(x_va1) == 20
    # 20% di 10 gruppi = 2 gruppi = 4 campioni in val, 16 in train (nessun gruppo spezzato)
    assert len(x_va1) == 4
    assert len(x_tr1) == 16
    np.testing.assert_array_equal(x_tr1, x_tr2)
    np.testing.assert_array_equal(x_va1, x_va2)


def test_train_phase1_with_stub_autoencoder_and_retrain_guard(tmp_path: Path) -> None:
    cfg = _make_mini_config(tmp_path)
    rng = np.random.default_rng(1)
    agg = AggregatedDataset(
        features=rng.standard_normal((12, 4, _N_FEATURES)).astype(np.float32),
        patient_ids=tuple(f"P{i:03d}__P{i + 1:03d}" for i in range(12)),
        base_patient_ids=tuple(f"P{i:03d}__P{i + 1:03d}" for i in range(12)),
        os_1y=None,
        pfs_1y=None,
        sequences=None,
        sequence_order=_SEQUENCES,
        strategy="tokens",
    )

    dummy_ae = _DummyAutoencoder(n_sequences=4, n_features=_N_FEATURES)
    fake_bundle: Any = SimpleNamespace(
        autoencoder=dummy_ae,
        encoder=SimpleNamespace(),
        decoder=SimpleNamespace(),
    )

    res = train_phase1_with_early_stopping(
        bundle=fake_bundle, agg_synth=agg, config=cfg, seed=42
    )
    assert res.epochs_trained == 2
    assert res.best_epoch == 2
    assert res.best_val_mse == pytest.approx(0.68)
    assert res.n_synth_train + res.n_synth_val == 12
    assert len(dummy_ae.fit_calls) == 1

    # Un modello già addestrato deve essere rifiutato per prevenire leakage tra fold
    with pytest.raises(ValueError, match="già stato addestrato"):
        train_phase1_with_early_stopping(
            bundle=fake_bundle, agg_synth=agg, config=cfg, seed=42
        )


def test_make_phase2_trainer_config_exposes_phase2_as_training(tmp_path: Path) -> None:
    cfg = _make_mini_config(tmp_path)
    wrapped = make_phase2_trainer_config(cfg)
    assert wrapped.training.batch_size == cfg.autoencoder.phase2.batch_size
    assert wrapped.training.max_epochs == cfg.autoencoder.phase2.max_epochs


# =============================================================================
# 2. Unit test su `autoencoder_nested_cv.py` (modelli mockati, splitter/scaler reali)
# =============================================================================


def test_build_ae_candidate_grid_size_and_ordering(tmp_path: Path) -> None:
    cfg = _make_mini_config(tmp_path)
    grid = build_ae_candidate_grid(cfg)
    # 2 latent_dim x 2 clf_hidden_units x 1 dropout x 1 l2 = 4 candidati
    assert len(grid) == 4
    assert [c.latent_dim for c in grid] == [4, 4, 8, 8]
    assert [c.clf_hidden_units for c in grid] == [(), (8,), (), (8,)]


@pytest.mark.parametrize("attention_on", [False, True])
def test_run_autoencoder_nested_cv_orchestration_and_encoder_reuse(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    attention_on: bool,
) -> None:
    cfg = _make_mini_config(tmp_path)
    df_real, df_synth = _make_mini_datasets(n_real_patients=18, seed=42)

    phase1_calls = 0
    phase2_inner_calls = 0
    phase2_refit_calls = 0

    def _fake_build_p1(**kwargs: Any) -> Any:
        assert kwargs["input_shape"] == (4, _N_FEATURES)
        assert kwargs["attention_on"] is attention_on
        return SimpleNamespace(
            autoencoder=SimpleNamespace(name="fake_ae"),
            encoder=SimpleNamespace(latent_dim=kwargs["latent_dim"]),
            decoder=SimpleNamespace(name="fake_dec"),
        )

    def _fake_train_p1(
        bundle: Any,
        agg_synth: AggregatedDataset,
        config: Any,
        seed: int | None = None,
        verbose: int = 0,
    ) -> Phase1TrainingResult:
        nonlocal phase1_calls
        phase1_calls += 1
        assert agg_synth.features.ndim == 3
        assert agg_synth.features.shape[1:] == (4, _N_FEATURES)
        assert np.all(np.isfinite(agg_synth.features))
        return Phase1TrainingResult(
            bundle=bundle,
            history={"loss": [0.8, 0.6], "val_loss": [0.75, 0.62]},
            epochs_trained=2,
            best_epoch=2,
            best_val_mse=0.62,
            n_synth_train=max(1, len(agg_synth.features) - 1),
            n_synth_val=1,
        )

    def _fake_build_p2(encoder: Any, **kwargs: Any) -> Any:
        return SimpleNamespace(
            encoder=encoder,
            latent_dim=encoder.latent_dim,
            hidden_units=tuple(kwargs["hidden_units"]),
        )

    def _fake_train_p2_es(
        model: Any,
        x_train: Any,
        y_train: Any,
        x_val: Any,
        y_val: Any,
        config: Any,
        seed: int | None = None,
        verbose: int = 0,
    ) -> TrainingResult:
        nonlocal phase2_inner_calls
        phase2_inner_calls += 1
        assert np.asarray(x_train).shape[1:] == (4, _N_FEATURES)
        assert np.asarray(x_val).shape[1:] == (4, _N_FEATURES)
        assert set(y_train.keys()) == {"OS_1y", "PFS_1y"}
        return TrainingResult(
            model=model,
            history={"loss": [0.6, 0.5], "val_loss": [0.65, 0.55]},
            epochs_trained=2,
            best_epoch=2,
        )

    def _fake_train_p2_fixed(
        model: Any,
        x_train: Any,
        y_train: Any,
        n_epochs: int,
        config: Any,
        seed: int | None = None,
        verbose: int = 0,
    ) -> TrainingResult:
        nonlocal phase2_refit_calls
        phase2_refit_calls += 1
        assert n_epochs == 2
        assert np.asarray(x_train).shape[1:] == (4, _N_FEATURES)
        return TrainingResult(
            model=model,
            history={"loss": [0.5] * n_epochs},
            epochs_trained=n_epochs,
            best_epoch=None,
        )

    def _fake_predict_probs(
        model: Any, features: np.ndarray, targets: Any, batch_size: int = 16
    ) -> dict[str, np.ndarray]:
        scores = np.mean(features, axis=(1, 2))
        probs = 1.0 / (1.0 + np.exp(-scores))
        return {str(t): probs.astype(np.float64) for t in targets}

    monkeypatch.setattr(ae_ncv, "build_autoencoder_phase1", _fake_build_p1)
    monkeypatch.setattr(ae_ncv, "train_phase1_with_early_stopping", _fake_train_p1)
    monkeypatch.setattr(ae_ncv, "build_classifier_phase2", _fake_build_p2)
    monkeypatch.setattr(ae_ncv, "train_with_early_stopping", _fake_train_p2_es)
    monkeypatch.setattr(ae_ncv, "train_fixed_epochs", _fake_train_p2_fixed)
    monkeypatch.setattr(ae_ncv, "predict_probabilities", _fake_predict_probs)
    monkeypatch.setattr(ae_ncv.keras.backend, "clear_session", lambda: None)

    result = run_autoencoder_nested_cv(
        df_real=df_real,
        df_synth=df_synth,
        config=cfg,
        attention_on=attention_on,
        synthetic_ratio=1.0,
        verbose=0,
    )

    # 3 outer x 2 inner x 2 latent_dim = 12 inner Phase-1 + 3 outer refit Phase-1 = 15 chiamate
    # (senza riuso dell'encoder sarebbero state 3 x 2 x 4 + 3 = 27)
    assert phase1_calls == 15
    assert phase2_inner_calls == 3 * 2 * 4
    assert phase2_refit_calls == 3
    assert result.attention_on is attention_on
    assert result.synthetic_ratio == 1.0
    assert len(result.outer_fold_results) == 3

    # Ogni paziente reale compare esattamente una volta nelle predizioni OOF
    for target in ("OS_1y", "PFS_1y"):
        oof = result.oof_predictions[target]
        assert len(oof.base_patient_ids) == 18
        assert len(set(oof.base_patient_ids)) == 18
        assert np.all((oof.y_prob >= 0.0) & (oof.y_prob <= 1.0))
        assert np.isfinite(result.oof_metrics_by_target[target]["roc_auc"])

    # Export artefatti e verifica che `canonical_ae_config.yaml` sia ricaricabile da ConfigLoader
    out_dir = tmp_path / f"artifacts_attn_{attention_on}"
    saved = save_autoencoder_nested_cv_artifacts(result, out_dir)
    expected_keys = {
        "inner_cv_candidates",
        "canonical_ae_selection",
        "outer_fold_metrics",
        "summary_metrics_csv",
        "oof_predictions",
        "summary_report_json",
        "training_histories",
        "canonical_ae_config",
    }
    assert set(saved.keys()) == expected_keys
    for path in saved.values():
        assert path.exists() and path.stat().st_size > 0

    reloaded_cfg = ConfigLoader(saved["canonical_ae_config"]).get_config()
    assert reloaded_cfg.autoencoder.architecture.attention_on is attention_on
    assert (
        reloaded_cfg.autoencoder.architecture.latent_dim
        == result.canonical_candidate.latent_dim
    )


def test_parent_leakage_assertion_catches_leaked_synthetic() -> None:
    leaked_ids = ["P000__P001", "P002__P005"]
    host, donor = get_synthetic_parents("P002__P005")
    assert host == "002" and donor == "005"

    with pytest.raises(AssertionError, match="Parent leakage"):
        ae_ncv._assert_no_synthetic_parent_leakage(
            leaked_ids,
            forbidden_real_ids={"005"},
            context="unit_test",
        )


def test_run_autoencoder_nested_cv_rejects_swapped_real_and_synth(
    tmp_path: Path,
) -> None:
    cfg = _make_mini_config(tmp_path)
    df_real, df_synth = _make_mini_datasets(n_real_patients=18, seed=42)

    with pytest.raises(ValueError, match="ID sintetici dentro df_real"):
        run_autoencoder_nested_cv(
            df_real=df_synth, df_synth=df_synth, config=cfg, attention_on=False
        )
    with pytest.raises(ValueError, match="ID non sintetici dentro df_synth"):
        run_autoencoder_nested_cv(
            df_real=df_real, df_synth=df_real, config=cfg, attention_on=False
        )
