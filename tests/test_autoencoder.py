"""
Test unitari per l'architettura Autoencoder a due fasi (Encoder, Decoder,
assemblaggio Fase 1 / Fase 2) e per la validazione della sezione `autoencoder`
in `ConfigLoader`.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml
from tensorflow import keras  # ty: ignore[missing-module-member]

from src.models.autoencoder import (
    Phase1Models,
    build_autoencoder_phase1,
    build_classifier_phase2,
    check_input_compatibility,
    check_target_compatibility,
)
from src.models.decoder import build_decoder
from src.models.encoder import (
    SequencePositionalEmbedding,
    build_encoder,
    make_l2_regularizer,
)
from src.utils.config import ConfigLoader

# =============================================================================
# 1. Encoder & SequencePositionalEmbedding
# =============================================================================


def test_make_l2_regularizer() -> None:
    assert make_l2_regularizer(0.0) is None
    reg = make_l2_regularizer(1e-4)
    assert isinstance(reg, keras.regularizers.L2)


def test_sequence_positional_embedding_shape_and_config() -> None:
    layer = SequencePositionalEmbedding(num_sequences=4, d_model=16, name="seq_pos")
    x = np.zeros((3, 4, 16), dtype=np.float32)
    y = layer(x)

    assert tuple(y.shape) == (3, 4, 16)
    # Con input nullo, l'uscita coincide con i pesi di embedding appresi
    np.testing.assert_allclose(y.numpy()[0], y.numpy()[1])

    cfg = layer.get_config()
    assert cfg["num_sequences"] == 4
    assert cfg["d_model"] == 16
    rebuilt = SequencePositionalEmbedding.from_config(cfg)
    assert rebuilt.num_sequences == 4
    assert rebuilt.d_model == 16


def test_sequence_positional_embedding_invalid_args() -> None:
    with pytest.raises(ValueError, match="num_sequences"):
        SequencePositionalEmbedding(num_sequences=0, d_model=16)
    with pytest.raises(ValueError, match="num_sequences"):
        SequencePositionalEmbedding(num_sequences=True, d_model=16)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="d_model"):
        SequencePositionalEmbedding(num_sequences=4, d_model=-8)


@pytest.mark.parametrize("attention_on", [False, True])
def test_build_encoder_shapes_and_attention_ablation(attention_on: bool) -> None:
    enc = build_encoder(
        input_shape=(4, 768),
        d_model=128,
        latent_dim=32,
        attention_on=attention_on,
        num_heads=4,
    )
    x = np.random.default_rng(0).standard_normal((5, 4, 768)).astype(np.float32)
    z = enc(x, training=False)

    assert tuple(z.shape) == (5, 32)
    assert np.all(np.isfinite(z.numpy()))

    layer_names = {layer.name for layer in enc.layers}
    if attention_on:
        assert "mri_self_attention" in layer_names
        assert "attn_residual_add" in layer_names
    else:
        assert "mri_self_attention" not in layer_names
        assert "attn_residual_add" not in layer_names


def test_build_encoder_attention_on_has_more_params_than_off() -> None:
    enc_off = build_encoder(
        input_shape=(4, 32), d_model=16, latent_dim=8, attention_on=False
    )
    enc_on = build_encoder(
        input_shape=(4, 32), d_model=16, latent_dim=8, attention_on=True, num_heads=4
    )
    assert enc_on.count_params() > enc_off.count_params()


def test_build_encoder_linear_bottleneck_allows_negative_values() -> None:
    keras.utils.set_random_seed(42)
    enc = build_encoder(
        input_shape=(4, 32),
        d_model=16,
        latent_dim=16,
        attention_on=True,
        latent_activation=None,
    )
    x = np.random.default_rng(1).standard_normal((10, 4, 32)).astype(np.float32)
    z = enc(x, training=False).numpy()
    assert np.any(z < 0.0) and np.any(z > 0.0)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"input_shape": (4,)},
        {"input_shape": (0, 32)},
        {"d_model": 0},
        {"latent_dim": -4},
        {"attention_on": "yes"},
        {"d_model": 16, "num_heads": 5, "attention_on": True},
        {"ff_multiplier": 0},
        {"dropout": 1.0},
        {"dropout": -0.1},
        {"l2": -1e-4},
    ],
)
def test_build_encoder_invalid_args(kwargs: dict[str, Any]) -> None:
    base: dict[str, Any] = {
        "input_shape": (4, 32),
        "d_model": 16,
        "latent_dim": 8,
        "attention_on": True,
        "num_heads": 4,
    }
    base.update(kwargs)
    with pytest.raises(ValueError):
        build_encoder(**base)


# =============================================================================
# 2. Decoder
# =============================================================================


def test_build_decoder_shapes_and_linear_output() -> None:
    keras.utils.set_random_seed(42)
    dec = build_decoder(latent_dim=32, output_shape=(4, 768), d_model=128)
    z = np.random.default_rng(2).standard_normal((6, 32)).astype(np.float32)
    x_hat = dec(z, training=False).numpy()

    assert x_hat.shape == (6, 4, 768)
    assert np.all(np.isfinite(x_hat))
    # L'uscita lineare deve poter assumere valori sia positivi sia negativi
    assert np.any(x_hat < 0.0) and np.any(x_hat > 0.0)
    assert dec.get_layer("token_reconstruction").activation is keras.activations.linear


@pytest.mark.parametrize(
    "kwargs",
    [
        {"latent_dim": 0},
        {"latent_dim": True},
        {"output_shape": (768,)},
        {"output_shape": (4, 0)},
        {"d_model": -16},
        {"dropout": 1.0},
        {"l2": -0.01},
    ],
)
def test_build_decoder_invalid_args(kwargs: dict[str, Any]) -> None:
    base: dict[str, Any] = {
        "latent_dim": 8,
        "output_shape": (4, 32),
        "d_model": 16,
    }
    base.update(kwargs)
    with pytest.raises(ValueError):
        build_decoder(**base)


# =============================================================================
# 3. Assemblaggio Fase 1 (Autoencoder MSE) & Fase 2 (Classificatore BCE)
# =============================================================================


def test_phase1_and_phase2_shared_weights_and_frozen_encoder() -> None:
    rng = np.random.default_rng(42)
    X = rng.standard_normal((12, 4, 32)).astype(np.float32)
    y = {
        "OS_1y": rng.integers(0, 2, size=12).astype(np.float32),
        "PFS_1y": rng.integers(0, 2, size=12).astype(np.float32),
    }

    bundle = build_autoencoder_phase1(
        input_shape=(4, 32),
        d_model=16,
        latent_dim=8,
        attention_on=True,
        num_heads=4,
        seed=42,
    )
    assert isinstance(bundle, Phase1Models)
    check_input_compatibility(bundle.autoencoder, X)

    # Salva pesi iniziali dell'encoder e verifica che la Fase 1 li aggiorni
    enc_w_init = [w.numpy().copy() for w in bundle.encoder.weights]
    hist1 = bundle.autoencoder.fit(X, X, epochs=2, batch_size=6, verbose=0)
    assert len(hist1.history["loss"]) == 2
    assert all(np.isfinite(v) for v in hist1.history["loss"])

    enc_w_after_p1 = [w.numpy().copy() for w in bundle.encoder.weights]
    assert any(
        not np.allclose(a, b) for a, b in zip(enc_w_init, enc_w_after_p1, strict=True)
    ), "Il training di Fase 1 deve aggiornare i pesi condivisi dell'encoder."

    # Fase 2 con encoder congelato: i pesi dell'encoder non devono cambiare
    clf = build_classifier_phase2(
        bundle.encoder,
        targets=("OS_1y", "PFS_1y"),
        hidden_units=(16,),
        freeze_encoder=True,
        seed=42,
    )
    assert bundle.encoder.trainable is False
    check_input_compatibility(clf, X)
    check_target_compatibility(clf, y, n_samples=len(X))

    hist2 = clf.fit(X, y, epochs=2, batch_size=6, verbose=0)
    assert len(hist2.history["loss"]) == 2

    enc_w_after_p2 = [w.numpy().copy() for w in bundle.encoder.weights]
    for before, after in zip(enc_w_after_p1, enc_w_after_p2, strict=True):
        np.testing.assert_array_equal(before, after)

    preds = clf.predict(X, verbose=0)
    assert set(preds.keys()) == {"OS_1y", "PFS_1y"}
    for target, probs in preds.items():
        assert probs.shape == (12, 1), f"Shape inattesa per {target}"
        assert np.all((probs >= 0.0) & (probs <= 1.0))


def test_phase2_fine_tuning_updates_encoder_weights() -> None:
    rng = np.random.default_rng(7)
    X = rng.standard_normal((12, 4, 32)).astype(np.float32)
    y = {
        "OS_1y": rng.integers(0, 2, size=12).astype(np.float32),
        "PFS_1y": rng.integers(0, 2, size=12).astype(np.float32),
    }

    bundle = build_autoencoder_phase1(
        input_shape=(4, 32),
        d_model=16,
        latent_dim=8,
        attention_on=False,
        seed=7,
    )
    enc_w_before = [w.numpy().copy() for w in bundle.encoder.weights]

    clf = build_classifier_phase2(
        bundle.encoder,
        hidden_units=(),  # testa lineare su z
        freeze_encoder=False,
        learning_rate=1e-2,
        seed=7,
    )
    assert bundle.encoder.trainable is True
    clf.fit(X, y, epochs=2, batch_size=6, verbose=0)

    enc_w_after = [w.numpy().copy() for w in bundle.encoder.weights]
    assert any(
        not np.allclose(a, b) for a, b in zip(enc_w_before, enc_w_after, strict=True)
    ), "Con freeze_encoder=False i pesi dell'encoder devono aggiornarsi."


def test_phase1_seed_reproducibility() -> None:
    x = np.random.default_rng(123).standard_normal((4, 4, 32)).astype(np.float32)
    b1 = build_autoencoder_phase1(
        input_shape=(4, 32), d_model=16, latent_dim=8, attention_on=True, seed=99
    )
    b2 = build_autoencoder_phase1(
        input_shape=(4, 32), d_model=16, latent_dim=8, attention_on=True, seed=99
    )
    out1 = b1.autoencoder(x, training=False).numpy()
    out2 = b2.autoencoder(x, training=False).numpy()
    np.testing.assert_allclose(out1, out2)


def test_phase2_invalid_args() -> None:
    enc = build_encoder(
        input_shape=(4, 32), d_model=16, latent_dim=8, attention_on=False
    )

    with pytest.raises(ValueError, match="targets"):
        build_classifier_phase2(enc, targets=())
    with pytest.raises(ValueError, match="hidden_units"):
        build_classifier_phase2(enc, hidden_units=(-1,))
    with pytest.raises(ValueError, match="loss_weights"):
        build_classifier_phase2(
            enc, targets=("OS_1y", "PFS_1y"), loss_weights={"OS_1y": 1.0}
        )
    with pytest.raises(ValueError, match="optimizer"):
        build_classifier_phase2(enc, optimizer="sgd")


# =============================================================================
# 4. Validazione sezione `autoencoder` in ConfigLoader
# =============================================================================


def test_real_experiment_config_loads_autoencoder_section() -> None:
    cfg = ConfigLoader("configs/experiment_config.yaml").get_config()
    assert hasattr(cfg, "autoencoder")
    assert cfg.autoencoder.aggregation_strategy == "tokens"
    assert (
        cfg.autoencoder.architecture.d_model % cfg.autoencoder.architecture.num_heads
        == 0
    )
    assert cfg.autoencoder.search_space.latent_dim == [16, 32, 64]


def _load_raw_experiment_config() -> dict[str, Any]:
    with Path("configs/experiment_config.yaml").open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    assert isinstance(data, dict)
    return data


def test_config_loader_without_autoencoder_remains_valid(tmp_path: Path) -> None:
    data = _load_raw_experiment_config()
    data.pop("autoencoder", None)
    cfg_path = tmp_path / "no_ae.yaml"
    cfg_path.write_text(yaml.safe_dump(data), encoding="utf-8")

    cfg = ConfigLoader(cfg_path).get_config()
    assert not hasattr(cfg, "autoencoder")


@pytest.mark.parametrize(
    "mutator, match",
    [
        (
            lambda ae: ae.__setitem__("aggregation_strategy", "mean"),
            "aggregation_strategy",
        ),
        (lambda ae: ae["architecture"].__setitem__("num_heads", 5), "divisible"),
        (lambda ae: ae["phase1"].__setitem__("val_fraction", 1.0), "val_fraction"),
        (
            lambda ae: ae["phase2"].__setitem__("loss_weights", {"OS_1y": 1.0}),
            "loss_weights",
        ),
        (
            lambda ae: ae["search_space"].__setitem__("latent_dim", [16, 16]),
            "duplicates",
        ),
    ],
)
def test_config_loader_rejects_invalid_autoencoder_section(
    tmp_path: Path, mutator: Any, match: str
) -> None:
    data = copy.deepcopy(_load_raw_experiment_config())
    mutator(data["autoencoder"])
    cfg_path = tmp_path / "bad_ae.yaml"
    cfg_path.write_text(yaml.safe_dump(data), encoding="utf-8")

    with pytest.raises(ValueError, match=match):
        ConfigLoader(cfg_path)
