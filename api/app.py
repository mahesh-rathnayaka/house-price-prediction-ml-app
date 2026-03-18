from fastapi import FastAPI
import joblib
import numpy as np
import os

app = FastAPI()

BASE_DIR = os.path.dirname(os.path.dirname(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "model.pkl")

model = joblib.load(MODEL_PATH)


@app.get("/")
def home():
    return {"message": "House Price Prediction API"}


@app.post("/predict")
def predict(data: dict):

    features = np.array(list(data.values())).reshape(1, -1)

    prediction = model.predict(features)

    return {"predicted_price": float(prediction[0])}