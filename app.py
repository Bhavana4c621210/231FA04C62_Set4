
from fastapi import FastAPI
import pandas as pd
import joblib

app = FastAPI(title="Air Quality Prediction API")

model = joblib.load("models/best_model.pkl")

@app.get("/")
def home():
    return {"message": "Air Quality API is Running"}

@app.get("/features")
def features():
    return {"features": model.feature_names_in_.tolist()}

@app.post("/predict")
def predict(data: dict):
    columns = model.feature_names_in_.tolist()

    if any(col not in data for col in columns):
        return {"required_features": columns}

    df = pd.DataFrame([data], columns=columns)

    prediction = model.predict(df)[0]

    return {"air_quality": str(prediction)}
