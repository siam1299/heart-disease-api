from pathlib import Path
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException

from app.schemas import HeartFeatures, PredictionResponse

FEATURES = [
    "age", "sex", "cp", "trestbps", "chol", "fbs",
    "restecg", "thalach", "exang", "oldpeak", "slope", "ca", "thal"
]

MODEL_PATH = Path("model/heart_model.joblib")

app = FastAPI(title="Heart Disease Prediction API", version="1.0.0")

model = None


@app.on_event("startup")
def load_model():
    global model
    if not MODEL_PATH.exists():
        raise RuntimeError(f"Model file not found at {MODEL_PATH}")
    model = joblib.load(MODEL_PATH)


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": model is not None}


@app.get("/info")
def info():
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    clf = model.named_steps.get("clf", model)
    return {
        "model_type": type(clf).__name__,
        "features": FEATURES,
        "num_features": len(FEATURES)
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(payload: HeartFeatures):
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    df = pd.DataFrame([payload.model_dump()])[FEATURES]
    prob = float(model.predict_proba(df)[0, 1])
    return PredictionResponse(
        heart_disease=bool(prob >= 0.5),
        probability=round(prob, 4)
    )