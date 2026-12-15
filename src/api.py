from typing import List
import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

app = FastAPI(title="MLOps Model Prediction API", version="1.0.0")

MODEL_CANDIDATES = [
    "models/model.joblib",
    "models/logreg_c_1_0.joblib",
]

artifact = None
for path in MODEL_CANDIDATES:
    try:
        artifact = joblib.load(path)
        print(f"Loaded model artifact from {path}")
        break
    except FileNotFoundError:
        continue

if artifact is None:
    raise RuntimeError("No trained model file found in models/. Run training first.")

# Support either {"model": clf, "scaler": scaler} or a raw estimator
if isinstance(artifact, dict):
    model = artifact.get("model")
    scaler = artifact.get("scaler")
else:
    model = artifact
    scaler = None


class PredictionRequest(BaseModel):
    features: List[float]


@app.get("/")
def health_check():
    return {"status": "ok", "message": "Prediction API is running"}


@app.post("/predict")
def predict(request: PredictionRequest):
    if not request.features:
        raise HTTPException(status_code=400, detail="features list cannot be empty")

    arr = np.array(request.features, dtype=float).reshape(1, -1)
    if scaler is not None:
        arr = scaler.transform(arr)

    pred = model.predict(arr)[0]
    response = {"prediction": int(pred) if hasattr(pred, "item") else pred}

    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(arr)[0]
        response["probabilities"] = [float(p) for p in probs]

    return response
