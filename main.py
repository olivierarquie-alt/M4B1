from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import joblib

app = FastAPI(title="Boston Housing API")

MODEL_PATH = "best_boston_model.joblib"
model = None

class HousingFeatures(BaseModel):
    crim: float
    zn: float
    indus: float
    chas: int
    nox: float
    rm: float
    age: float
    dis: float
    rad: float
    tax: float
    ptratio: float
    b: float
    lstat: float

@app.on_event("startup")
def load_model():
    global model
    model = joblib.load(MODEL_PATH)

@app.get("/")
def root():
    return {"message": "API Boston Housing opérationnelle"}

@app.post("/predict")
def predict(features: HousingFeatures):
    X = pd.DataFrame([features.model_dump()])
    pred = model.predict(X)[0]
    return {"predicted_medv": float(pred)}
