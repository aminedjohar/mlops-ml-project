from __future__ import annotations

from sklearn.linear_model import LogisticRegression


def build_model(cfg: dict):
    model_cfg = (cfg or {}).get("model", {}) or {}
    name = model_cfg.get("name", "logistic_regression")

    if name != "logistic_regression":
        raise ValueError(f"Model not supported in baseline: {name}")

    return LogisticRegression(
        max_iter=int(model_cfg.get("max_iter", 2000)),
        solver=str(model_cfg.get("solver", "lbfgs")),
        C=float(model_cfg.get("C", 1.0)),
        random_state=model_cfg.get("random_state", None),
    )