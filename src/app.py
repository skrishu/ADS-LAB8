# src/app.py
import time
import logging
from logging.handlers import RotatingFileHandler
import joblib
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel
from prometheus_client import Counter, Histogram, generate_latest, CONTENT_TYPE_LATEST

model = joblib.load("src/model.joblib")

# --- metrics ---
REQUESTS = Counter("api_requests_total", "Total API requests", ["endpoint", "method"])
PREDICTIONS = Counter("api_predictions_total", "Total predictions made")
ERRORS = Counter("api_errors_total", "Total errors")
LATENCY = Histogram("api_prediction_latency_seconds", "Prediction latency in seconds")

# --- logging ---
logger = logging.getLogger("ml_api")
logger.setLevel(logging.INFO)
handler = RotatingFileHandler("logs/api.log", maxBytes=5_000_000, backupCount=2)
formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
handler.setFormatter(formatter)
logger.addHandler(handler)

app = FastAPI(title="ML Model API")

class PredictRequest(BaseModel):
    # dynamically allow any mapping; for strict typing list fields explicitly
    # But keep simple for lab: expect a dict of feature_name: value
    features: dict

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict")
async def predict(req: PredictRequest, request: Request):
    REQUESTS.labels(endpoint="/predict", method="POST").inc()
    start = time.time()
    try:
        features = req.features  # dict
        # Model expects DataFrame-like input, create one-row DF
        import pandas as pd
        X = pd.DataFrame([features])
        with LATENCY.time():
            preds = model.predict(X)
            proba = None
            if hasattr(model, "predict_proba"):
                proba = model.predict_proba(X).tolist()
        PREDICTIONS.inc()
        latency = time.time() - start
        logger.info(f"predict request ip={request.client.host} features={features} pred={preds.tolist()} latency={latency:.4f}")
        return {"prediction": preds.tolist(), "proba": proba, "latency": latency}
    except Exception as e:
        ERRORS.inc()
        logger.exception("Prediction error")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/metrics")
def metrics():
    # prometheus_client exposes generate_latest
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
