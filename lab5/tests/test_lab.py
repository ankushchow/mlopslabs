import json

import joblib
import numpy as np
import pytest
from fastapi.testclient import TestClient
from sklearn.datasets import load_digits
from sklearn.metrics import accuracy_score, f1_score

from src.main import create_app
from src.train import train


@pytest.fixture(scope="session")
def trained(tmp_path_factory):
    folder = tmp_path_factory.mktemp("digits")
    train(folder)
    return folder


@pytest.fixture(scope="session")
def bundle(trained):
    return joblib.load(trained / "digits.joblib")


@pytest.fixture(scope="session")
def client(trained):
    with TestClient(create_app(trained / "digits.joblib")) as api:
        yield api


@pytest.fixture
def sample(trained):
    return json.loads((trained / "sample.json").read_text())


def test_split_and_preprocessing_are_isolated(trained, bundle):
    data = load_digits()
    split = json.loads((trained / "split.json").read_text())
    train_ids, test_ids = split["train_ids"], split["test_ids"]
    assert len(train_ids) == 1437 and len(test_ids) == 360
    assert not set(train_ids) & set(test_ids)
    assert sorted(train_ids + test_ids) == list(range(1797))
    assert set(data.target[train_ids]) == set(data.target[test_ids]) == set(range(10))
    scaler = bundle["pipeline"].named_steps["standardscaler"]
    np.testing.assert_allclose(scaler.mean_, data.data[train_ids].mean(axis=0))
    assert scaler.n_samples_seen_ == len(train_ids)


def test_saved_metrics_match_held_out_predictions(trained, bundle):
    data = load_digits()
    ids = json.loads((trained / "split.json").read_text())["test_ids"]
    predicted = bundle["pipeline"].predict(data.data[ids])
    metadata = bundle["metadata"]
    assert metadata["test_accuracy"] == accuracy_score(data.target[ids], predicted)
    assert metadata["test_macro_f1"] == f1_score(data.target[ids], predicted, average="macro")
    assert metadata["test_accuracy"] > 0.9
    assert metadata["test_accuracy"] > metadata["baseline_accuracy"]
    assert metadata == json.loads((trained / "metrics.json").read_text())
    assert np.asarray(metadata["confusion_matrix"]).sum() == len(ids)


def test_health_and_metadata(client, bundle):
    assert client.get("/health").json() == {
        "status": "ready", "model_version": "digits-logreg-v1",
    }
    assert client.get("/model").json() == bundle["metadata"]


def test_prediction_matches_saved_pipeline(client, sample, bundle):
    response = client.post("/predict", json=sample)
    assert response.status_code == 200
    result = response.json()
    model = bundle["pipeline"]
    expected = model.predict_proba([sample["pixels"]])[0]
    assert result["digit"] == int(model.predict([sample["pixels"]])[0])
    assert result["probability"] == pytest.approx(max(expected))
    assert result["model_version"] == "digits-logreg-v1"
    assert list(result["probabilities"]) == [str(n) for n in range(10)]
    np.testing.assert_allclose(list(result["probabilities"].values()), expected)
    assert sum(result["probabilities"].values()) == pytest.approx(1.0)


def test_batch_preserves_order_and_matches_single(client, trained):
    payload = json.loads((trained / "batch.json").read_text())
    response = client.post("/predict/batch", json=payload)
    assert response.status_code == 200
    singles = [client.post("/predict", json=image).json() for image in payload["images"]]
    for batch_item, single in zip(response.json()["predictions"], singles):
        assert batch_item["digit"] == single["digit"]
        assert batch_item["probability"] == pytest.approx(single["probability"])
    assert len(response.json()["predictions"]) == 3


@pytest.mark.parametrize("pixels", [
    [], [0] * 63, [0] * 65, [[0] * 8] * 8,
    [-1] + [0] * 63, [17] + [0] * 63,
    ["1"] + [0] * 63, [True] + [0] * 63, [None] + [0] * 63,
])
def test_invalid_pixels_are_rejected(client, pixels):
    response = client.post("/predict", json={"pixels": pixels})
    assert response.status_code == 422
    assert response.json()["detail"]


@pytest.mark.parametrize("value", ["NaN", "Infinity", "-Infinity", "1e309"])
def test_nonfinite_inputs_have_json_safe_errors(client, value):
    content = '{"pixels":[' + value + ',' + ','.join(['0'] * 63) + ']}'
    response = client.post("/predict", content=content, headers={"Content-Type": "application/json"})
    assert response.status_code == 422
    assert response.json()["detail"]


@pytest.mark.parametrize("payload", [{}, {"pixels": [0] * 64, "unexpected": 1}])
def test_missing_or_extra_fields(client, payload):
    assert client.post("/predict", json=payload).status_code == 422


def test_invalid_json(client):
    response = client.post("/predict", content="{", headers={"Content-Type": "application/json"})
    assert response.status_code == 422


@pytest.mark.parametrize("size", [0, 33])
def test_batch_size_limits(client, sample, size):
    assert client.post("/predict/batch", json={"images": [sample] * size}).status_code == 422


def test_largest_batch_is_accepted(client, sample):
    response = client.post("/predict/batch", json={"images": [sample] * 32})
    assert response.status_code == 200
    assert len(response.json()["predictions"]) == 32


def test_invalid_member_rejects_whole_batch(client, sample):
    payload = {"images": [sample, {"pixels": [17] * 64}]}
    assert client.post("/predict/batch", json=payload).status_code == 422


def test_docs_and_openapi(client):
    assert client.get("/docs").status_code == 200
    schema = client.get("/openapi.json").json()
    assert set(schema["paths"]) == {"/health", "/model", "/predict", "/predict/batch"}
    pixels = schema["components"]["schemas"]["DigitInput"]["properties"]["pixels"]
    assert pixels["minItems"] == pixels["maxItems"] == 64


def test_missing_model_stops_startup(tmp_path):
    with pytest.raises(RuntimeError, match="python -m src.train"):
        with TestClient(create_app(tmp_path / "missing.joblib")):
            pass


def test_model_is_loaded_once(trained, monkeypatch, sample):
    real_load = joblib.load
    calls = []

    def counted(path):
        calls.append(path)
        return real_load(path)

    monkeypatch.setattr("src.main.joblib.load", counted)
    with TestClient(create_app(trained / "digits.joblib")) as api:
        for _ in range(3):
            assert api.post("/predict", json=sample).status_code == 200
    assert len(calls) == 1
