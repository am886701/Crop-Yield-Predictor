# Crop Yield Predictor Pro

Crop Yield Predictor Pro is a Streamlit web app that helps users estimate crop yield from historical agricultural data. It combines a machine learning model with a simple authentication layer, prediction history tracking, and interactive charts for exploring the dataset.

## Features

- User sign up and login with hashed passwords stored in SQLite
- Crop yield prediction by country/region, crop type, year, rainfall, pesticide usage, and temperature
- Prediction history saved per user
- Interactive data exploration with Plotly visualizations
- Automatic model training if a trained model file is not available

## Tech Stack

- Python
- Streamlit
- scikit-learn
- pandas
- Plotly
- SQLite

## Project Structure

```text
app.py          Main Streamlit application
auth.py         Authentication helpers
database.py     SQLite database setup and persistence helpers
model.py        Model training, loading, and inference
utils.py        Data preprocessing utilities
data/           Dataset used for training and insights
```

## Requirements

- Python 3.11 or newer
- pip

## Local Setup

```powershell
cd E:\projects\CropYieldPredictorPro\CropYieldPredictorPro
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install matplotlib numpy pandas plotly scikit-learn seaborn streamlit
```

## Run the App

```powershell
cd E:\projects\CropYieldPredictorPro\CropYieldPredictorPro
.\.venv\Scripts\Activate.ps1
streamlit run app.py
```

After startup, open `http://localhost:8501` in your browser.

## How It Works

1. The app initializes the SQLite database.
2. A trained model is loaded from `model.pkl`.
3. If the model file is missing or unreadable, the app retrains it from `data/yield_df.csv`.
4. Authenticated users can submit prediction inputs and store prediction history.
5. The app also exposes dataset insights with filterable visualizations.

## Data and Model Files

- `data/yield_df.csv` is the training and exploration dataset.
- `model.pkl` stores the trained regression model and preprocessing pipeline.
- `data.db` stores user accounts and prediction history.

If `model.pkl` becomes incompatible with the installed `scikit-learn` version, delete it and restart the app to retrain the model.

## Notes

- This project currently uses SQLite for local persistence.
- The prediction is based on historical patterns and should be treated as an estimate, not a guarantee.

## License

No license file is currently included in this repository.
