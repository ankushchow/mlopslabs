"""Train, evaluate, and save the complete preprocessing/model pipeline."""

import json
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.datasets import load_digits
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

LAB_ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = LAB_ROOT / "artifacts"
MODEL_PATH = ARTIFACTS / "digits.joblib"


def train(output_dir: Path = ARTIFACTS) -> dict:
    data = load_digits()
    train_ids, test_ids = train_test_split(
        np.arange(len(data.target)), test_size=0.2,
        random_state=42, stratify=data.target,
    )
    x_train, x_test = data.data[train_ids], data.data[test_ids]
    y_train, y_test = data.target[train_ids], data.target[test_ids]
    model = make_pipeline(
        StandardScaler(), LogisticRegression(C=1.0, max_iter=1000, random_state=42)
    )
    model.fit(x_train, y_train)
    predictions = model.predict(x_test)
    baseline = DummyClassifier(strategy="most_frequent").fit(x_train, y_train)
    metadata = {
        "model_version": "digits-logreg-v1",
        "dataset": "sklearn.datasets.load_digits",
        "algorithm": "StandardScaler + LogisticRegression",
        "sklearn_version": sklearn.__version__,
        "classes": model.classes_.tolist(),
        "feature_count": 64,
        "train_rows": len(train_ids),
        "test_rows": len(test_ids),
        "split_seed": 42,
        "test_accuracy": accuracy_score(y_test, predictions),
        "test_macro_f1": f1_score(y_test, predictions, average="macro"),
        "baseline_accuracy": accuracy_score(y_test, baseline.predict(x_test)),
        "confusion_matrix": confusion_matrix(y_test, predictions).tolist(),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipeline": model, "metadata": metadata}, output_dir / "digits.joblib")
    (output_dir / "metrics.json").write_text(json.dumps(metadata, indent=2) + "\n")
    (output_dir / "split.json").write_text(json.dumps({
        "train_ids": train_ids.tolist(), "test_ids": test_ids.tolist(),
    }, indent=2) + "\n")
    # Examples come only from the held-out partition, in a documented order.
    samples = [{"pixels": row.tolist()} for row in x_test[:3]]
    for name, payload in {
        "sample.json": samples[0],
        "batch.json": {"images": samples},
        "sample_labels.json": {"digits": y_test[:3].tolist()},
    }.items():
        (output_dir / name).write_text(json.dumps(payload, indent=2) + "\n")
    return metadata


if __name__ == "__main__":
    print(json.dumps(train(), indent=2))
