import pandas as pd
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
import numpy as np

from pipeline import create_pipeline

DATA_PATH = "../data/housing.csv"
MODEL_PATH = "../models/model.pkl"


def train():

    df = pd.read_csv(DATA_PATH)

    X = df.drop("median_house_value", axis=1)
    y = df["median_house_value"]

    X = X.select_dtypes(include=["float64", "int64"])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    pipeline = create_pipeline()

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)

    rmse = np.sqrt(mean_squared_error(y_test, predictions))

    print("RMSE:", rmse)

    os.makedirs("../models", exist_ok=True)

    joblib.dump(pipeline, MODEL_PATH)


if __name__ == "__main__":
    train()