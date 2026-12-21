"""Model registry. Pick a model with `model.type` in the experiment config.

Every model implements fit(X, y) and predict_proba(X) with a `classes_` attribute
(the scikit-learn classifier interface). Register new models in MODELS.
"""

from __future__ import annotations

from sklearn.ensemble import HistGradientBoostingClassifier

from cmi_wrist_sensor.config import Config

MODELS = {"hgb": HistGradientBoostingClassifier}


def build_model(cfg: Config):
    spec = cfg["model"]
    if spec["type"] not in MODELS:
        raise ValueError(f"unknown model {spec['type']!r} (known: {sorted(MODELS)})")
    params = dict(spec.get("params", {}))
    params.setdefault("random_state", cfg.get("cv", {}).get("seed", 0))
    return MODELS[spec["type"]](**params)
