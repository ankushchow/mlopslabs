"""Load one local model at startup and serve validated prediction requests."""

from contextlib import asynccontextmanager
from pathlib import Path

import joblib
from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from .schemas import BatchInput, BatchPrediction, DigitInput, Prediction
from .train import MODEL_PATH


def create_app(model_path: Path = MODEL_PATH) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if not model_path.is_file():
            raise RuntimeError("Model missing. From lab5, run: python -m src.train")
        # Only load the artifact produced by this lab's own training command.
        bundle = joblib.load(model_path)
        app.state.pipeline = bundle["pipeline"]
        app.state.metadata = bundle["metadata"]
        yield

    app = FastAPI(
        title="Handwritten Digit API", version="1.0.0", lifespan=lifespan,
        description="Classify 8×8 grayscale digits. Probabilities are not calibrated confidence guarantees.",
    )

    @app.exception_handler(RequestValidationError)
    async def invalid_request(_request, exc):
        # Excluding raw input also keeps NaN/Infinity validation errors JSON-safe.
        errors = [{key: error[key] for key in ("loc", "msg", "type")}
                  for error in exc.errors()]
        return JSONResponse(status_code=422, content={"detail": errors})

    def predict(images: list[DigitInput]) -> list[Prediction]:
        pipeline = app.state.pipeline
        probabilities = pipeline.predict_proba([image.pixels for image in images])
        results = []
        for row in probabilities:
            winner = int(row.argmax())
            results.append(Prediction(
                digit=int(pipeline.classes_[winner]),
                probability=float(row[winner]),
                probabilities={str(int(label)): float(value)
                               for label, value in zip(pipeline.classes_, row)},
                model_version=app.state.metadata["model_version"],
            ))
        return results

    @app.get("/health")
    def health():
        return {"status": "ready", "model_version": app.state.metadata["model_version"]}

    @app.get("/model")
    def model_info():
        return app.state.metadata

    @app.post("/predict", response_model=Prediction)
    def predict_one(payload: DigitInput):
        return predict([payload])[0]

    @app.post("/predict/batch", response_model=BatchPrediction)
    def predict_batch(payload: BatchInput):
        return BatchPrediction(predictions=predict(payload.images))

    return app


app = create_app()
