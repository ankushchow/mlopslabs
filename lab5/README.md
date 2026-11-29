# MLOps Lab 5 — FastAPI digit recognition

This submission adapts [Ramin Mohammadi's FastAPI lab](https://github.com/raminmohammadi/MLOps/tree/main/Labs/API_Labs/FastAPI_Labs). It retains the **load data → train → save → serve → predict** workflow. Everything needed is in this folder; no earlier lab, model, or tracking service is required.

## Changes from the starter

- **Data:** Replaced Iris measurements with 8×8 handwritten digit images, classifying digits 0–9.
- **Model:** Replaced the decision tree with a `StandardScaler` and `LogisticRegression` pipeline. Save preprocessing with the classifier so training and serving use the same transformation.
- **Evaluation:** Added a stratified held-out split, accuracy, macro F1, a confusion matrix, and a majority-class baseline.
- **API:** Added single and batch predictions, per-class probabilities, model metadata, and readiness. Load the model once at startup.
- **Validation:** Require exactly 64 numeric pixels in the range 0–16. Reject missing/extra fields, strings, booleans, nonfinite values, and batches outside 1–32 images.
- **Verification:** Added API tests, a real HTTP smoke check, and an independent GitHub Actions workflow.

## Dataset and model

[Scikit-learn's Digits dataset](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html) contains **1,797 images**, each with 64 pixel intensities and a label from 0 to 9. It is bundled with scikit-learn, so training needs no data download. This is the small Digits dataset, not MNIST.

A stratified split with seed 42 produces **1,437 training / 360 test images**. Only training data fits the scaler and classifier. Logistic regression uses `C=1.0` and `max_iter=1000`; there is no hyperparameter search or refit on test data. Macro F1 averages the ten class F1 scores equally.

Inputs are already-prepared grayscale images flattened **row by row**, with 0 dark and 16 bright. Photo uploads and arbitrary image resizing are outside this lab's scope. Model probabilities are uncalibrated and do not guarantee correctness on unfamiliar images.

## Setup

Use **Python 3.11**; local validation used 3.11.14. From the repository root:

```sh
cd lab5
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
```

On Windows, use `py -3.11 -m venv .venv` and `.\.venv\Scripts\Activate.ps1`. In PyCharm, select `lab5/.venv` as the interpreter and `lab5` as the working directory. All commands below run from `lab5` with that environment active.

## Train and serve

```sh
python -m src.train
python -m uvicorn src.main:app --host 127.0.0.1 --port 8000
```

Training creates `artifacts/digits.joblib`, `metrics.json`, `split.json`, and three example JSON files. Re-running training replaces these generated files; restart the server to load a retrained model. Generated artifacts are excluded from Git. Load only the joblib file created by this lab.

Open [Swagger UI](http://127.0.0.1:8000/docs), expand an endpoint, and select **Try it out**. Paste `artifacts/sample.json` for `/predict` or `artifacts/batch.json` for `/predict/batch`. Expected labels for these held-out examples are in `artifacts/sample_labels.json`.

| Endpoint | Purpose |
|---|---|
| `GET /health` | Confirm startup completed and the model is loaded |
| `GET /model` | Show model version, dataset, split sizes, and evaluation metrics |
| `POST /predict` | Classify one image: `{"pixels": [64 values]}` |
| `POST /predict/batch` | Classify 1–32 images: `{"images": [{"pixels": [64 values]}]}` |

Each prediction returns `digit`, the winning `probability`, probabilities for all ten classes, and `model_version`. Batch results preserve input order. Invalid input returns **HTTP 422**; one invalid image rejects the whole batch.

In a second terminal, from `lab5`:

```sh
curl http://127.0.0.1:8000/health
curl -X POST http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' --data-binary @artifacts/sample.json
curl -X POST http://127.0.0.1:8000/predict/batch \
  -H 'Content-Type: application/json' --data-binary @artifacts/batch.json
curl -i -X POST http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' -d '{"pixels": [1, 2]}'
```

The last request demonstrates a 422 response. On Windows PowerShell, use `curl.exe`. Stop the server with Ctrl+C.

## Tests and automation

```sh
python -m pytest -q --junitxml=test-results.xml
python -m src.smoke
```

The **28 tests** cover split isolation, training-only scaling, saved metrics, prediction/probability consistency, batch order and limits, invalid inputs, startup loading, and documentation. Tests train their own temporary model. The smoke check requires `python -m src.train` first; it starts and stops its own Uvicorn process on an available local port and checks actual HTTP responses against the saved model.

[The workflow](../.github/workflows/lab5.yml) installs dependencies, runs tests, trains, and performs the HTTP check on Lab 5 pushes/pull requests or a manual run. It uploads test and evaluation reports. Hosted execution remains unverified until the workflow is pushed and runs.

## Results

Local validation with the pinned dependencies:

- Test accuracy: **97.22%** (350/360).
- Macro F1: **0.9719**; majority-class baseline accuracy: **10.00%**.
- **28 tests passed**, and the real HTTP smoke check passed.

These describe this fixed held-out split, not general OCR performance. Run training to reproduce the metrics and confusion matrix in `artifacts/metrics.json`.

## Common issues

- **Not Found at `/`:** open `http://127.0.0.1:8000/docs`; the API has no homepage.
- **Model missing:** run `python -m src.train` before starting Uvicorn or the smoke check.
- **`No module named src`:** run commands from `lab5` with the correct environment activated.
- **HTTP 422:** use 64 numeric values between 0 and 16; check the error's `loc` field.
- **Port 8000 in use:** choose `--port 8001` and update the request URL.
