"""
Caricatore di configurazione per file YAML.

Permette di caricare e validare un file YAML e accedere ai parametri come attributi:
    config = ConfigLoader("percorso/al/config.yaml").get_config()
    config.experiment.name
    config.splitting.n_splits
    config.preprocessing.features.prefix
    config.preprocessing.sequences.order
"""

from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any, TypeGuard

import yaml

_ALLOWED_TARGETS = {"OS_1y", "PFS_1y"}
# Solo le tre metriche scelte per il progetto (tutte da massimizzare)
_ALLOWED_TUNING_METRICS = {"roc_auc", "f1", "accuracy"}
_ALLOWED_TUNING_AGGREGATIONS = {"mean", "concat"}
_ALLOWED_OPTIMIZERS = {"adam", "rmsprop"}


def _is_strict_int(value: Any) -> TypeGuard[int]:
    """Restituisce True solo per interi veri (escludendo i booleani)."""
    return isinstance(value, int) and not isinstance(value, bool)


def _is_strict_number(value: Any) -> TypeGuard[int | float]:
    """Restituisce True solo per numeri finiti int/float (escludendo i booleani)."""
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _to_namespace(value: Any) -> Any:
    """Converte ricorsivamente i dizionari in SimpleNamespace e le liste elemento per elemento."""
    if isinstance(value, dict):
        return SimpleNamespace(**{str(k): _to_namespace(v) for k, v in value.items()})
    if isinstance(value, list):
        return [_to_namespace(item) for item in value]
    return value


class ConfigLoader:
    """Carica, valida ed espone le impostazioni YAML come oggetti SimpleNamespace annidati."""

    def __init__(self, config_path: str | Path) -> None:
        self.config_path = Path(config_path)
        self.raw_data: dict[str, Any] = self._load_yaml(self.config_path)
        self._validate(self.raw_data)
        self.config: SimpleNamespace = _to_namespace(self.raw_data)

    @staticmethod
    def _load_yaml(path: Path) -> dict[str, Any]:
        """Legge il file YAML dal disco e verifica che il livello radice sia un dizionario."""
        if not path.exists() or not path.is_file():
            raise FileNotFoundError(f"Configuration file not found: {path}")
        with path.open("r", encoding="utf-8") as handle:
            loaded = yaml.safe_load(handle)
        if not isinstance(loaded, dict):
            raise ValueError(
                f"Top-level YAML configuration must be a mapping, got {type(loaded).__name__}."
            )
        return loaded

    @staticmethod
    def _validate(data: dict[str, Any]) -> None:
        """Valida tutte le sezioni obbligatorie e opzionali del file di configurazione."""
        # 1. Impostazioni generali dell'esperimento
        exp = data.get("experiment")
        if not isinstance(exp, dict):
            raise ValueError("Missing or invalid 'experiment' section.")
        random_seed = exp.get("random_seed")
        if not _is_strict_int(random_seed):
            raise ValueError("config.experiment.random_seed must be an integer.")

        targets: list[str] | None = None
        if "targets" in exp:
            targets = exp["targets"]
            if (
                not isinstance(targets, list)
                or len(targets) == 0
                or not all(
                    isinstance(t, str) and t in _ALLOWED_TARGETS for t in targets
                )
            ):
                raise ValueError(
                    f"config.experiment.targets must be a non-empty list of valid targets "
                    f"from {sorted(_ALLOWED_TARGETS)}."
                )
            if len(set(targets)) != len(targets):
                raise ValueError(
                    "config.experiment.targets must not contain duplicates."
                )

        # 2. Impostazioni di suddivisione (splitting)
        split = data.get("splitting")
        if not isinstance(split, dict):
            raise ValueError("Missing or invalid 'splitting' section.")

        n_splits = split.get("n_splits")
        if not _is_strict_int(n_splits) or n_splits < 2:
            raise ValueError("config.splitting.n_splits must be an integer >= 2.")

        ratios = split.get("synthetic_ratios")
        if not isinstance(ratios, list) or len(ratios) == 0:
            raise ValueError(
                "config.splitting.synthetic_ratios must be a non-empty list."
            )

        seen_ratios: set[float] = set()
        for r in ratios:
            if not _is_strict_number(r):
                raise ValueError(f"Invalid synthetic ratio type/value: {r!r}")
            r_float = float(r)
            if r_float < 0.0:
                raise ValueError(f"Synthetic ratio cannot be negative: {r!r}")
            if r_float in seen_ratios:
                raise ValueError(f"Duplicate synthetic ratio is not allowed: {r!r}")
            seen_ratios.add(r_float)

        # Verifica che i rapporti siano ordinati in modo non decrescente (0% <= 25% <= 50% <= ...)
        ratio_floats = [float(r) for r in ratios]
        if ratio_floats != sorted(ratio_floats):
            raise ValueError(
                "config.splitting.synthetic_ratios must be sorted in non-decreasing order "
                "for nested quota sampling."
            )

        stride = split.get("fold_seed_stride", 1)
        if not _is_strict_int(stride) or stride < 0:
            raise ValueError(
                "config.splitting.fold_seed_stride must be a non-negative integer."
            )

        tol = split.get("quota_integer_tol", 1e-9)
        if not _is_strict_number(tol) or float(tol) <= 0.0:
            raise ValueError(
                "config.splitting.quota_integer_tol must be a positive number."
            )

        # 3. Impostazioni di preprocessing
        prep = data.get("preprocessing")
        if not isinstance(prep, dict):
            raise ValueError("Missing or invalid 'preprocessing' section.")

        feats = prep.get("features")
        if (
            not isinstance(feats, dict)
            or not isinstance(feats.get("prefix"), str)
            or not feats["prefix"]
        ):
            raise ValueError(
                "config.preprocessing.features.prefix must be a non-empty string."
            )

        seqs = prep.get("sequences")
        order = seqs.get("order") if isinstance(seqs, dict) else None
        if (
            not isinstance(order, list)
            or len(order) == 0
            or not all(isinstance(s, str) and s for s in order)
        ):
            raise ValueError(
                "config.preprocessing.sequences.order must be a non-empty list of strings."
            )
        if len(set(order)) != len(order):
            raise ValueError(
                "config.preprocessing.sequences.order must not contain duplicate entries."
            )

        scaling = prep.get("scaling")
        eps = scaling.get("epsilon") if isinstance(scaling, dict) else None
        if not _is_strict_number(eps) or float(eps) <= 0.0:
            raise ValueError(
                "config.preprocessing.scaling.epsilon must be a positive number."
            )

        agg = prep.get("aggregation")
        if not isinstance(agg, dict):
            raise ValueError("Missing or invalid 'preprocessing.aggregation' section.")
        strategy = agg.get("strategy")
        if strategy not in ("mean", "concat", "per_sequence", "tokens"):
            raise ValueError(
                f"Invalid aggregation strategy {strategy!r}; expected 'mean', 'concat', 'per_sequence', or 'tokens'."
            )
        if not isinstance(agg.get("strict_sequences"), bool):
            raise ValueError(
                "config.preprocessing.aggregation.strict_sequences must be a boolean."
            )
        if not isinstance(agg.get("allow_duplicates"), bool):
            raise ValueError(
                "config.preprocessing.aggregation.allow_duplicates must be a boolean."
            )

        # 4. Impostazioni opzionali di valutazione (experiment_config.yaml)
        if "evaluation" in data:
            ConfigLoader._validate_evaluation(data["evaluation"])

        # 5. Impostazioni opzionali di tuning (experiment_config.yaml)
        if "tuning" in data:
            ConfigLoader._validate_tuning(data["tuning"])

        # 6. Sezioni opzionali per modello e training (indipendenti dal framework)
        if "model" in data and not isinstance(data["model"], dict):
            raise ValueError("config.model must be a mapping when provided.")
        if "training" in data and not isinstance(data["training"], dict):
            raise ValueError("config.training must be a mapping when provided.")

        # 7. Sezione opzionale per l'architettura Autoencoder a due fasi
        if "autoencoder" in data:
            ConfigLoader._validate_autoencoder(data["autoencoder"], targets=targets)

    @staticmethod
    def _validate_evaluation(ev: Any) -> None:
        """Valida la sezione `evaluation` della configurazione."""
        if not isinstance(ev, dict):
            raise ValueError("Invalid 'evaluation' section: expected a mapping.")

        threshold = ev.get("decision_threshold")
        if not _is_strict_number(threshold) or not (0.0 < float(threshold) < 1.0):
            raise ValueError(
                "config.evaluation.decision_threshold must be a number strictly in (0, 1)."
            )

        patient_agg = ev.get("patient_aggregation")
        if patient_agg != "mean_prob":
            raise ValueError(
                f"Invalid config.evaluation.patient_aggregation {patient_agg!r}; expected 'mean_prob'."
            )

        n_resamples = ev.get("bootstrap_resamples")
        if not _is_strict_int(n_resamples) or n_resamples < 100:
            raise ValueError(
                "config.evaluation.bootstrap_resamples must be an integer >= 100."
            )

        if not isinstance(ev.get("bootstrap_stratified"), bool):
            raise ValueError(
                "config.evaluation.bootstrap_stratified must be a boolean."
            )

        conf_level = ev.get("confidence_level")
        if not _is_strict_number(conf_level) or not (0.0 < float(conf_level) < 1.0):
            raise ValueError(
                "config.evaluation.confidence_level must be a number strictly in (0, 1)."
            )

        if not isinstance(ev.get("check_clinical_consistency"), bool):
            raise ValueError(
                "config.evaluation.check_clinical_consistency must be a boolean."
            )

        if not isinstance(ev.get("run_exploratory_consistency_correction"), bool):
            raise ValueError(
                "config.evaluation.run_exploratory_consistency_correction must be a boolean."
            )

    @staticmethod
    def _validate_tuning(tuning: Any) -> None:
        """Valida la sezione `tuning` (protocollo, metriche di selezione e spazio di ricerca)."""
        if not isinstance(tuning, dict):
            raise ValueError("Invalid 'tuning' section: expected a mapping.")

        protocol = tuning.get("protocol")
        if protocol != "nested_cv":
            raise ValueError(
                f"Invalid config.tuning.protocol {protocol!r}; expected 'nested_cv'."
            )

        inner_n_splits = tuning.get("inner_n_splits")
        if not _is_strict_int(inner_n_splits) or inner_n_splits < 2:
            raise ValueError("config.tuning.inner_n_splits must be an integer >= 2.")

        inner_stride = tuning.get("inner_seed_stride", 100)
        if not _is_strict_int(inner_stride) or inner_stride < 0:
            raise ValueError(
                "config.tuning.inner_seed_stride must be a non-negative integer."
            )

        selection_metric = tuning.get("selection_metric")
        if (
            not isinstance(selection_metric, str)
            or selection_metric not in _ALLOWED_TUNING_METRICS
        ):
            raise ValueError(
                f"Invalid config.tuning.selection_metric {selection_metric!r}; "
                f"expected one of {sorted(_ALLOWED_TUNING_METRICS)}."
            )

        if "tie_breaker_metrics" in tuning:
            tie_breakers = tuning["tie_breaker_metrics"]
            if not isinstance(tie_breakers, list) or not all(
                isinstance(m, str) and m in _ALLOWED_TUNING_METRICS
                for m in tie_breakers
            ):
                raise ValueError(
                    f"config.tuning.tie_breaker_metrics must be a list of metrics "
                    f"from {sorted(_ALLOWED_TUNING_METRICS)}."
                )
            if len(set(tie_breakers)) != len(tie_breakers):
                raise ValueError(
                    "config.tuning.tie_breaker_metrics must not contain duplicates."
                )
            if selection_metric in tie_breakers:
                raise ValueError(
                    "config.tuning.tie_breaker_metrics must not duplicate selection_metric."
                )

        refit_strategy = tuning.get("refit_epoch_strategy")
        if refit_strategy != "median_best_epoch":
            raise ValueError(
                f"Invalid config.tuning.refit_epoch_strategy {refit_strategy!r}; "
                "expected 'median_best_epoch'."
            )

        search_space = tuning.get("search_space")
        if not isinstance(search_space, dict):
            raise ValueError("Missing or invalid 'tuning.search_space' section.")

        agg_strategies = search_space.get("aggregation_strategies")
        if (
            not isinstance(agg_strategies, list)
            or len(agg_strategies) == 0
            or not all(
                isinstance(s, str) and s in _ALLOWED_TUNING_AGGREGATIONS
                for s in agg_strategies
            )
        ):
            raise ValueError(
                f"config.tuning.search_space.aggregation_strategies must be a non-empty "
                f"list of strategies from {sorted(_ALLOWED_TUNING_AGGREGATIONS)}."
            )
        if len(set(agg_strategies)) != len(agg_strategies):
            raise ValueError(
                "config.tuning.search_space.aggregation_strategies must not contain duplicates."
            )

    @staticmethod
    def _validate_early_stopping(es: Any, prefix: str) -> None:
        """Valida un blocco `early_stopping` (monitor, patience, restore_best_weights)."""
        if not isinstance(es, dict):
            raise ValueError(f"Missing or invalid '{prefix}' section.")
        monitor = es.get("monitor")
        if not isinstance(monitor, str) or not monitor:
            raise ValueError(f"{prefix}.monitor must be a non-empty string.")
        patience = es.get("patience")
        if not _is_strict_int(patience) or patience <= 0:
            raise ValueError(f"{prefix}.patience must be a positive integer.")
        if not isinstance(es.get("restore_best_weights"), bool):
            raise ValueError(f"{prefix}.restore_best_weights must be a boolean.")

    @staticmethod
    def _validate_autoencoder(ae: Any, targets: list[str] | None = None) -> None:
        """Valida la sezione opzionale `autoencoder` (architettura, fase 1, fase 2, search space)."""
        if not isinstance(ae, dict):
            raise ValueError("Invalid 'autoencoder' section: expected a mapping.")

        if ae.get("aggregation_strategy") != "tokens":
            raise ValueError(
                f"Invalid config.autoencoder.aggregation_strategy {ae.get('aggregation_strategy')!r}; "
                "expected 'tokens'."
            )

        if "attention_modes" in ae:
            modes = ae["attention_modes"]
            if (
                not isinstance(modes, list)
                or len(modes) == 0
                or not all(isinstance(m, bool) for m in modes)
            ):
                raise ValueError(
                    "config.autoencoder.attention_modes must be a non-empty list of booleans."
                )
            if len(set(modes)) != len(modes):
                raise ValueError(
                    "config.autoencoder.attention_modes must not contain duplicates."
                )

        # Architettura Encoder/Decoder
        arch = ae.get("architecture")
        if not isinstance(arch, dict):
            raise ValueError("Missing or invalid 'autoencoder.architecture' section.")

        d_model = arch.get("d_model")
        if not _is_strict_int(d_model) or d_model <= 0:
            raise ValueError(
                "config.autoencoder.architecture.d_model must be an integer > 0."
            )

        latent_dim = arch.get("latent_dim")
        if not _is_strict_int(latent_dim) or latent_dim <= 0:
            raise ValueError(
                "config.autoencoder.architecture.latent_dim must be an integer > 0."
            )

        if not isinstance(arch.get("attention_on"), bool):
            raise ValueError(
                "config.autoencoder.architecture.attention_on must be a boolean."
            )

        num_heads = arch.get("num_heads")
        if not _is_strict_int(num_heads) or num_heads <= 0:
            raise ValueError(
                "config.autoencoder.architecture.num_heads must be an integer > 0."
            )
        if d_model % num_heads != 0:
            raise ValueError(
                f"config.autoencoder.architecture.d_model ({d_model}) must be divisible by "
                f"num_heads ({num_heads})."
            )

        ff_multiplier = arch.get("ff_multiplier")
        if not _is_strict_int(ff_multiplier) or ff_multiplier <= 0:
            raise ValueError(
                "config.autoencoder.architecture.ff_multiplier must be an integer > 0."
            )

        for drop_key in ("encoder_dropout", "decoder_dropout"):
            drop = arch.get(drop_key)
            if not _is_strict_number(drop) or not (0.0 <= float(drop) < 1.0):
                raise ValueError(
                    f"config.autoencoder.architecture.{drop_key} must be a number in [0, 1)."
                )

        ae_l2 = arch.get("l2")
        if not _is_strict_number(ae_l2) or float(ae_l2) < 0.0:
            raise ValueError(
                "config.autoencoder.architecture.l2 must be a number >= 0."
            )

        latent_act = arch.get("latent_activation")
        if latent_act is not None and (
            not isinstance(latent_act, str) or not latent_act
        ):
            raise ValueError(
                "config.autoencoder.architecture.latent_activation must be None or a non-empty string."
            )

        # Fase 1: pre-training non supervisionato (MSE)
        p1 = ae.get("phase1")
        if not isinstance(p1, dict):
            raise ValueError("Missing or invalid 'autoencoder.phase1' section.")

        if not isinstance(p1.get("include_real_train_unlabeled"), bool):
            raise ValueError(
                "config.autoencoder.phase1.include_real_train_unlabeled must be a boolean."
            )

        val_frac = p1.get("val_fraction")
        if not _is_strict_number(val_frac) or not (0.0 < float(val_frac) < 1.0):
            raise ValueError(
                "config.autoencoder.phase1.val_fraction must be a number strictly in (0, 1)."
            )

        if p1.get("optimizer") not in _ALLOWED_OPTIMIZERS:
            raise ValueError(
                f"config.autoencoder.phase1.optimizer must be one of {sorted(_ALLOWED_OPTIMIZERS)}."
            )

        p1_lr = p1.get("learning_rate")
        if not _is_strict_number(p1_lr) or float(p1_lr) <= 0.0:
            raise ValueError(
                "config.autoencoder.phase1.learning_rate must be a positive number."
            )

        p1_clip = p1.get("clipnorm")
        if p1_clip is not None and (
            not _is_strict_number(p1_clip) or float(p1_clip) <= 0.0
        ):
            raise ValueError(
                "config.autoencoder.phase1.clipnorm must be None or a positive number."
            )

        p1_bs = p1.get("batch_size")
        if not _is_strict_int(p1_bs) or p1_bs <= 0:
            raise ValueError(
                "config.autoencoder.phase1.batch_size must be a positive integer."
            )

        p1_epochs = p1.get("max_epochs")
        if not _is_strict_int(p1_epochs) or p1_epochs <= 0:
            raise ValueError(
                "config.autoencoder.phase1.max_epochs must be a positive integer."
            )

        ConfigLoader._validate_early_stopping(
            p1.get("early_stopping"), prefix="config.autoencoder.phase1.early_stopping"
        )

        # Fase 2: classificazione supervisionata (BCE)
        p2 = ae.get("phase2")
        if not isinstance(p2, dict):
            raise ValueError("Missing or invalid 'autoencoder.phase2' section.")

        if not isinstance(p2.get("freeze_encoder"), bool):
            raise ValueError(
                "config.autoencoder.phase2.freeze_encoder must be a boolean."
            )

        hidden_units = p2.get("hidden_units")
        if not isinstance(hidden_units, list) or not all(
            _is_strict_int(u) and u > 0 for u in hidden_units
        ):
            raise ValueError(
                "config.autoencoder.phase2.hidden_units must be a list of positive integers."
            )

        act = p2.get("activation")
        if not isinstance(act, str) or not act:
            raise ValueError(
                "config.autoencoder.phase2.activation must be a non-empty string."
            )

        p2_drop = p2.get("dropout")
        if not _is_strict_number(p2_drop) or not (0.0 <= float(p2_drop) < 1.0):
            raise ValueError(
                "config.autoencoder.phase2.dropout must be a number in [0, 1)."
            )

        p2_l2 = p2.get("l2")
        if not _is_strict_number(p2_l2) or float(p2_l2) < 0.0:
            raise ValueError("config.autoencoder.phase2.l2 must be a number >= 0.")

        if p2.get("optimizer") not in _ALLOWED_OPTIMIZERS:
            raise ValueError(
                f"config.autoencoder.phase2.optimizer must be one of {sorted(_ALLOWED_OPTIMIZERS)}."
            )

        p2_lr = p2.get("learning_rate")
        if not _is_strict_number(p2_lr) or float(p2_lr) <= 0.0:
            raise ValueError(
                "config.autoencoder.phase2.learning_rate must be a positive number."
            )

        p2_clip = p2.get("clipnorm")
        if p2_clip is not None and (
            not _is_strict_number(p2_clip) or float(p2_clip) <= 0.0
        ):
            raise ValueError(
                "config.autoencoder.phase2.clipnorm must be None or a positive number."
            )

        if "loss_weights" in p2 and p2["loss_weights"] is not None:
            lw = p2["loss_weights"]
            if not isinstance(lw, dict) or len(lw) == 0:
                raise ValueError(
                    "config.autoencoder.phase2.loss_weights must be a non-empty mapping."
                )
            if targets is not None and set(lw) != set(targets):
                raise ValueError(
                    f"config.autoencoder.phase2.loss_weights keys must match experiment.targets "
                    f"{targets}, got {sorted(lw)}."
                )
            if not all(_is_strict_number(w) and float(w) > 0.0 for w in lw.values()):
                raise ValueError(
                    "config.autoencoder.phase2.loss_weights values must be positive numbers."
                )

        p2_bs = p2.get("batch_size")
        if not _is_strict_int(p2_bs) or p2_bs <= 0:
            raise ValueError(
                "config.autoencoder.phase2.batch_size must be a positive integer."
            )

        p2_epochs = p2.get("max_epochs")
        if not _is_strict_int(p2_epochs) or p2_epochs <= 0:
            raise ValueError(
                "config.autoencoder.phase2.max_epochs must be a positive integer."
            )

        ConfigLoader._validate_early_stopping(
            p2.get("early_stopping"), prefix="config.autoencoder.phase2.early_stopping"
        )

        # Griglia di ricerca opzionale per il tuning dell'Autoencoder
        if "search_space" in ae:
            ss = ae["search_space"]
            if not isinstance(ss, dict):
                raise ValueError(
                    "Invalid 'autoencoder.search_space' section: expected a mapping."
                )

            if "latent_dim" in ss:
                ldims = ss["latent_dim"]
                if (
                    not isinstance(ldims, list)
                    or len(ldims) == 0
                    or not all(_is_strict_int(k) and k > 0 for k in ldims)
                ):
                    raise ValueError(
                        "config.autoencoder.search_space.latent_dim must be a non-empty list of positive integers."
                    )
                if len(set(ldims)) != len(ldims):
                    raise ValueError(
                        "config.autoencoder.search_space.latent_dim must not contain duplicates."
                    )

            if "clf_hidden_units" in ss:
                hu_grid = ss["clf_hidden_units"]
                if (
                    not isinstance(hu_grid, list)
                    or len(hu_grid) == 0
                    or not all(
                        isinstance(h, list)
                        and all(_is_strict_int(u) and u > 0 for u in h)
                        for h in hu_grid
                    )
                ):
                    raise ValueError(
                        "config.autoencoder.search_space.clf_hidden_units must be a non-empty list "
                        "of lists of positive integers."
                    )

            if "clf_dropout" in ss:
                drops = ss["clf_dropout"]
                if (
                    not isinstance(drops, list)
                    or len(drops) == 0
                    or not all(
                        _is_strict_number(d) and 0.0 <= float(d) < 1.0 for d in drops
                    )
                ):
                    raise ValueError(
                        "config.autoencoder.search_space.clf_dropout must be a non-empty list of numbers in [0, 1)."
                    )

            if "clf_l2" in ss:
                l2s = ss["clf_l2"]
                if (
                    not isinstance(l2s, list)
                    or len(l2s) == 0
                    or not all(_is_strict_number(v) and float(v) >= 0.0 for v in l2s)
                ):
                    raise ValueError(
                        "config.autoencoder.search_space.clf_l2 must be a non-empty list of numbers >= 0."
                    )

    def get_config(self) -> SimpleNamespace:
        """Restituisce la configurazione validata come SimpleNamespace."""
        return self.config
