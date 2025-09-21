# api/predict.py
# This file will be the serverless function endpoint at /api/predict

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import numpy as np
import os

app = FastAPI()

# Load model and expected columns once on cold-start
MODEL_PATH = os.path.join(os.getcwd(), "model.joblib")
COLS_PATH = os.path.join(os.getcwd(), "model_columns.joblib")

try:
    model = joblib.load(MODEL_PATH)
    model_columns = joblib.load(COLS_PATH)
except Exception as e:
    # When deployed to serverless, ensure model files exist in repo root (see deploy steps)
    model = None
    model_columns = None
    load_error = str(e)

class HouseFeatures(BaseModel):
    sq_ft: float
    bedrooms: int
    age: int

@app.get("/")
def root():
    return {"status": "ok", "note": "POST to /api/predict with JSON {sq_ft, bedrooms, age}"}

@app.post("/predict")
def predict(payload: HouseFeatures):
    global model, model_columns
    if model is None:
        raise HTTPException(status_code=500, detail=f"Model not loaded: {load_error}")

    # ensure order
    x = np.array([[payload.sq_ft, payload.bedrooms, payload.age]])
    try:
        pred = model.predict(x)[0]
        return {"prediction": float(pred)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
