# mlops-ml-project

## Installation
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

## Training
export PYTHONPATH=.
python scripts/train.py

## Evaluation
export PYTHONPATH=.
python scripts/evaluate.py

## Artifacts
- artifacts/model.joblib
- artifacts/metrics.json
- artifacts/confusion_matrix.png
- artifacts/report.json
