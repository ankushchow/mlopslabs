"""Start a temporary Uvicorn server and verify real HTTP requests."""

import json
import socket
import subprocess
import sys
import tempfile
import time

import httpx
import joblib
import numpy as np

from .train import ARTIFACTS, LAB_ROOT, MODEL_PATH


def main():
    if not MODEL_PATH.exists():
        raise SystemExit("Run python -m src.train first.")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    with tempfile.TemporaryFile(mode="w+") as logs:
        process = subprocess.Popen([
            sys.executable, "-m", "uvicorn", "src.main:app",
            "--host", "127.0.0.1", "--port", str(port),
        ], cwd=LAB_ROOT, stdout=logs, stderr=subprocess.STDOUT)
        try:
            with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=5, trust_env=False) as client:
                for _ in range(100):
                    if process.poll() is not None:
                        raise RuntimeError("Uvicorn exited before becoming ready")
                    try:
                        if client.get("/health").status_code == 200:
                            break
                    except httpx.TransportError:
                        pass
                    time.sleep(0.1)
                else:
                    raise RuntimeError("Uvicorn did not become ready")
                sample = json.loads((ARTIFACTS / "sample.json").read_text())
                batch = json.loads((ARTIFACTS / "batch.json").read_text())
                model = joblib.load(MODEL_PATH)["pipeline"]
                response = client.post("/predict", json=sample)
                response.raise_for_status()
                single = response.json()
                assert single["digit"] == int(model.predict([sample["pixels"]])[0])
                np.testing.assert_allclose(
                    list(single["probabilities"].values()),
                    model.predict_proba([sample["pixels"]])[0],
                )
                response = client.post("/predict/batch", json=batch)
                response.raise_for_status()
                predictions = response.json()["predictions"]
                expected = model.predict([image["pixels"] for image in batch["images"]])
                assert [row["digit"] for row in predictions] == expected.tolist()
                assert client.post("/predict", json={"pixels": [17] * 64}).status_code == 422
                assert client.post("/predict/batch", json={"images": []}).status_code == 422
                assert client.get("/docs").status_code == 200
                assert client.get("/model").json()["feature_count"] == 64
                print("PASS: real HTTP health, metadata, single/batch parity, invalid inputs, and docs")
        except Exception:
            logs.seek(0)
            print(logs.read(), file=sys.stderr)
            raise
        finally:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


if __name__ == "__main__":
    main()
