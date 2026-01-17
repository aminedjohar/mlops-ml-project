import pandas as pd
from sklearn.datasets import load_iris


def load_dataset(cfg: dict):
    """
    Baseline: Iris (always available).
    Extension: CSV if cfg["data"]["kind"] == "csv".
    Returns: (X, y)
    """
    data_cfg = (cfg or {}).get("data", {}) or {}
    kind = data_cfg.get("kind", "iris")

    if kind == "iris":
        X, y = load_iris(return_X_y=True, as_frame=True)
        return X, y

    if kind == "csv":
        path = data_cfg.get("path")
        target = data_cfg.get("target")
        if not path or not target:
            raise ValueError('For CSV data, config must include data.path and data.target')

        df = pd.read_csv(path)
        if target not in df.columns:
            raise ValueError(f"Target column '{target}' not found in CSV columns: {list(df.columns)}")

        y = df[target]
        X = df.drop(columns=[target])
        return X, y

    raise ValueError(f"Unknown data.kind: {kind!r}")