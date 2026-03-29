import os
import pickle

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def train_model():
    """Train a machine learning model on the crop yield dataset."""
    df = pd.read_csv('data/yield_df.csv')

    if 'Unnamed: 0' in df.columns:
        df.drop('Unnamed: 0', axis=1, inplace=True)

    df.drop_duplicates(inplace=True)

    X = df.drop('hg/ha_yield', axis=1)
    y = df['hg/ha_yield']

    categorical_features = ['Area', 'Item']
    numerical_features = ['Year', 'average_rain_fall_mm_per_year', 'pesticides_tonnes', 'avg_temp']

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numerical_features),
            ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features),
        ]
    )

    model = RandomForestRegressor(n_estimators=100, random_state=42)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)

    model.fit(X_train_processed, y_train)

    y_pred = model.predict(X_test_processed)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)

    print(f"Model RMSE: {rmse}")
    print(f"Model R2: {r2}")

    with open('model.pkl', 'wb') as f:
        pickle.dump((model, preprocessor), f)

    return model, preprocessor


def load_model():
    """Load the trained model or train it if it doesn't exist."""
    if not os.path.exists('model.pkl'):
        return train_model()

    try:
        with open('model.pkl', 'rb') as f:
            model, preprocessor = pickle.load(f)
    except (OSError, pickle.PickleError, ValueError, TypeError, AttributeError):
        return train_model()

    return model, preprocessor


def predict_yield(input_df, model, preprocessor):
    """Make a prediction using the trained model."""
    processed_data = preprocessor.transform(input_df)
    prediction = model.predict(processed_data)
    return prediction[0]
