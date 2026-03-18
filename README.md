# House Price Prediction ML App

This project trains a machine learning pipeline to predict California house prices from tabular data and serves predictions through a FastAPI app.

## Project Structure

```text
house-price-ml-app/
|-- api/
|   `-- app.py
|-- data/
|   `-- housing.csv
|-- models/
|   `-- model.pkl
|-- src/
|   |-- pipeline.py
|   `-- train.py
|-- requirements.txt
`-- README.md
```

## How It Works

### Training pipeline

The pipeline defined in [src/pipeline.py](src/pipeline.py) contains:

- `SimpleImputer(strategy="median")`
- `StandardScaler()`
- `RandomForestRegressor(n_estimators=100)`

### Model training

The training script in [src/train.py](src/train.py):

1. Loads `data/housing.csv`
2. Splits features and target (`median_house_value`)
3. Keeps numeric columns only
4. Performs an 80/20 train-test split
5. Trains the full sklearn pipeline
6. Prints RMSE
7. Saves the trained pipeline to `models/model.pkl`

### API serving

The API in [api/app.py](api/app.py):

- Loads `models/model.pkl` on startup
- Exposes `GET /` for a basic message
- Exposes `POST /predict` for inference

## Requirements

- Python 3.9+
- pip

Install dependencies:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Run Training

The training script uses relative paths, so run it from the `src` directory:

```powershell
Push-Location src
python train.py
Pop-Location
```

Expected output:

```text
RMSE: <value>
```

## Run the API

Start the API from the repository root:

```powershell
uvicorn api.app:app --reload
```

Open:

- `http://127.0.0.1:8000/`
- `http://127.0.0.1:8000/docs`

## Example API Request

`POST /predict` currently accepts a raw JSON object with feature values.

```bash
curl -X POST "http://127.0.0.1:8000/predict" \
  -H "Content-Type: application/json" \
  -d "{\"longitude\": -122.23, \"latitude\": 37.88, \"housing_median_age\": 41.0, \"total_rooms\": 880.0, \"total_bedrooms\": 129.0, \"population\": 322.0, \"households\": 126.0, \"median_income\": 8.3252}"
```

Example response:

```json
{
  "predicted_price": 123456.78
}
```

## Dependencies

- `pandas`
- `numpy`
- `scikit-learn`
- `fastapi`
- `uvicorn`
- `joblib`

## Current Limitations

- `POST /predict` uses an untyped `dict` body instead of a Pydantic request model.
- The endpoint converts `data.values()` directly to a feature array, so payload key order must match the training feature order.
- Only numeric columns are used during training (categorical columns are dropped).
- The training script is path-sensitive and should be run from the `src` folder.

## Suggested Improvements

1. Add a Pydantic schema for request validation.
2. Enforce feature ordering by explicit field selection.
3. Add tests for training and API prediction behavior.
4. Add model/version metadata to the saved artifact.

## License

No license file is currently included in this repository.
