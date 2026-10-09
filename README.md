# Crop Prediction

This project is a crop recommendation web app that predicts the best crop based on soil properties and seasonal climate conditions. It combines a machine learning model with a lightweight frontend and an API backend, and is designed to run as a Vercel deployment.

## What this project does

The app lets a user enter values such as:

- Soil color
- Soil nutrients: Nitrogen (N), Phosphorus (P), Potassium (K), Sulfur (S), Zinc (Zn), pH
- Seasonal humidity, temperature, precipitation, and wind-related climate parameters

Then the model predicts the most suitable crop for those conditions.

The repository contains:

- A trained Random Forest classifier stored as a pickle file
- A Python FastAPI backend that exposes prediction endpoints
- A static HTML/JavaScript frontend for interacting with the model
- A training script that fetches data and retrains the model if needed

## High-level architecture

### 1. Model training pipeline
The training logic lives in `train_save_model.py`.

It:

- Reads crop dataset data from a Google Sheets CSV URL
- Encodes non-numeric soil categories with `LabelEncoder`
- Splits data into features (`X`) and target label (`y`)
- Scales features using `StandardScaler`
- Trains a `RandomForestClassifier` with 200 trees
- Saves the trained model and preprocessing objects into `model/crop_model.pkl`

This means the app can reuse a pre-trained model instead of retraining every time someone accesses the site.

### 2. API backend
The backend is in `api/index.py`.

It provides:

- `GET /api/health` — health/status check
- `GET /api/features` — returns all feature ranges, soil categories, and labels for the frontend
- `POST /api/predict` — accepts soil color and numerical values and returns the predicted crop and probability breakdown

The app loads the saved model from `model/crop_model.pkl` if it exists. If not, it attempts to train a model on the fly from the Google Sheets source.

### 3. Frontend
The frontend is a single-file app in `public/index.html`.

It:

- Fetches model metadata from `/api/features`
- Builds sliders and dropdowns for each input field
- Sets default values based on the dataset mean
- Sends a prediction request to `/api/predict`
- Displays the recommended crop and confidence along with all class probabilities

The UI is designed as a clean agricultural dashboard with styled cards, slider inputs, and result panels.

## Project structure

```text
crop-prediction/
├── api/
│   └── index.py              # FastAPI app and prediction logic
├── model/
│   └── crop_model.pkl        # Serialized trained model (generated)
├── public/
│   └── index.html            # Frontend UI
├── requirements.txt          # Python dependencies
├── train_save_model.py      # Training script
├── vercel.json               # Deployment config for Vercel
└── README.md                # Project documentation
```

## Main technical details

### Data preprocessing
The model converts crop labels to numeric classes using `LabelEncoder`.

Soil color is encoded in the same way because it is categorical text (for example: Red, Black, Clay, etc.).

The features are then standardized to improve model performance before Random Forest training.

### Model used
This project uses a `RandomForestClassifier`, which is a common choice for tabular agricultural data because it handles non-linear relationships and feature interactions well.

### Prediction response
The prediction endpoint returns:

```json
{
  "crop": "Wheat",
  "confidence": 76.35,
  "probabilities": [
    { "crop": "Wheat", "prob": 76.35 },
    { "crop": "Rice", "prob": 12.2 },
    { "crop": "Maize", "prob": 7.5 }
  ]
}
```

## How the model is trained

The script `train_save_model.py` does the following:

1. Loads the dataset from Google Sheets or a local CSV
2. Encodes soil color
3. Defines the target variable as `label`
4. Logs training details and prints accuracy
5. Saves the entire trained object to `model/crop_model.pkl`

This serialized bundle contains:

- trained Random Forest model
- scaler for input standardization
- soil encoder
- label encoder
- feature statistics (min, max, mean)

## Dependency setup

The project dependencies are listed in `requirements.txt` and include packages such as:

- FastAPI
- pandas
- numpy
- scikit-learn
- uvicorn

## Local setup and usage

### 1. Create a virtual environment

```bash
python -m venv .venv
source .venv/bin/activate   # Linux/macOS
# or
.venv\Scripts\activate     # Windows
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Train the model

```bash
python train_save_model.py
```

This creates `model/crop_model.pkl`.

### 4. Run the API locally

```bash
uvicorn api.index:app --reload
```

Then open the frontend in a browser or use the Vercel deployment URL.

## Deployment

The repository is set up for deployment to Vercel:

- `vercel.json` configures the app
- `api/index.py` is treated as the serverless backend
- static files from `public/` serve the frontend

The app is designed so the model can be pre-trained and committed to the repository before deployment.

## Summary

This project is a complete machine learning web app for agricultural crop recommendation. It takes environmental and soil input data, predicts an appropriate crop using a Random Forest, and exposes the model through a simple web interface. It combines data science, backend API development, and frontend UI building into one deployable application.

## Notes

- The model is trained on a Google Sheets dataset configured by the `SHEET_ID` in the scripts.
- If the pickled model is missing, the API can attempt to train it automatically.
- The frontend is intentionally self-contained and fetches all required metadata from the API, making the app easy to maintain and extend.

