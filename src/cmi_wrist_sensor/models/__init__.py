"""Model registry. Pick a model with `model.type` in the experiment config.

Table models (MODELS) implement fit(X, y) and predict(X) with a `classes_` attribute (the
scikit-learn classifier interface) and use the per-sequence feature table.
Sequence models (SEQUENCE_MODELS) take fixed-length windows (`features.name: sequence_window`)
and are trained by their own cross_validate; see models/seq_nn.py.
"""

from __future__ import annotations

from sklearn.ensemble import HistGradientBoostingClassifier

from cmi_wrist_sensor.config import Config

MODELS = {"hgb": HistGradientBoostingClassifier}
SEQUENCE_MODELS = {"seq_cnn_gru"}


def is_sequence_model(cfg: Config) -> bool:
    return cfg["model"]["type"] in SEQUENCE_MODELS


def build_model(cfg: Config):
    spec = cfg["model"]
    if spec["type"] not in MODELS:
        known = sorted(MODELS) + sorted(SEQUENCE_MODELS)
        raise ValueError(f"unknown model {spec['type']!r} (known: {known})")
    params = dict(spec.get("params", {}))
    params.setdefault("random_state", cfg.get("cv", {}).get("seed", 0))
    return MODELS[spec["type"]](**params)
