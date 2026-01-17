import json
from pathlib import Path

import joblib
import yaml
from sklearn.metrics import classification_report

from src.data import load_dataset


def load_cfg(path: str = "config/train.yaml") -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def main() -> None:
    cfg = load_cfg()

    art_dir = Path(cfg.get("artifacts_dir", "artifacts"))
    art_dir.mkdir(parents=True, exist_ok=True)

    model = joblib.load(art_dir / "model.joblib")

    X, y = load_dataset(cfg)
    pred = model.predict(X)

    report = classification_report(y, pred, output_dict=True)

    with open(art_dir / "report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("Evaluate OK: artifacts/report.json")


if __name__ == "__main__":
    main()