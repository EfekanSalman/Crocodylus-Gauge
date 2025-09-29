import joblib
import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from typing import Dict, Any

# Import modular components and config
from src.crocodilus_gauge.config import (
    IRRELEVANT_COLUMNS, NUMERIC_FEATURES, CATEGORICAL_FEATURES,
    LENGTH_COL, LENGTH_CUBED_COL, MODEL_PATH, TARGET_COLUMN
)
from src.crocodilus_gauge.data_processing import load_data, clean_and_split_data
from src.crocodilus_gauge.feature_engineering import InitialDataCleaner, LengthCubedTransformer

import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')


def create_full_pipeline() -> Pipeline:
    """
    Creates the complete Machine Learning pipeline using sklearn.

    The pipeline includes:
    1. InitialDataCleaner: Drops non-predictive/irrelevant columns.
    2. LengthCubedTransformer: Creates the Length^3 feature.
    3. ColumnTransformer: Handles imputation, scaling, and encoding for feature groups.
        - Numerical: Impute missing values with median, then scale.
        - Categorical: Impute missing values with a constant ('missing'), then one-hot encode.
    4. RandomForestRegressor: The final prediction model.

    Returns:
        Pipeline: The complete sklearn machine learning pipeline object.
    """

    # --- 1. Custom Preprocessing Steps ---

    # 1.1. Drop irrelevant columns (e.g., Observer Name, Notes, ID)
    cleaner_step = ('initial_cleaner', InitialDataCleaner(irrelevant_columns=IRRELEVANT_COLUMNS))

    # 1.2. Create the biologically informed Length^3 feature
    feature_engineering_step = ('length_cubed', LengthCubedTransformer())

    # --- 2. Standard Feature Processing (within ColumnTransformer) ---

    # Imputer for numerical features (Length, Weight, etc.)
    numerical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    # Imputer and encoder for categorical features (Genus, Sex, Habitat)
    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])

    # Combine all standard transformers
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numerical_transformer, [col for col in NUMERIC_FEATURES if col != TARGET_COLUMN]),
            ('cat', categorical_transformer, CATEGORICAL_FEATURES)
        ],
        remainder='passthrough',  # Keep any unlisted columns (should be none after initial cleaner)
        verbose_feature_names_out=False
    )
    preprocessor.set_output(transform="pandas")  # Ensure output is a DataFrame for inspection

    # --- 3. Full Pipeline Assembly ---

    # The full pipeline structure including custom transformers, preprocessor, and model
    full_pipeline = Pipeline(steps=[
        cleaner_step,
        feature_engineering_step,
        ('preprocessor', preprocessor),
        ('regressor', RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1))
    ])

    logging.info("Full ML Pipeline created successfully.")
    return full_pipeline


def train_and_evaluate_model(pipeline: Pipeline) -> Dict[str, Any]:
    """
    Loads data, trains the pipeline, evaluates its performance, and saves the model.

    Args:
        pipeline (Pipeline): The complete sklearn pipeline to train.

    Returns:
        Dict[str, Any]: Dictionary containing evaluation metrics.
    """
    # 1. Load and Split Data
    raw_df = load_data()
    X_train, X_test, y_train, y_test = clean_and_split_data(raw_df)

    if X_train.empty:
        logging.error("Training data is empty. Cannot proceed with training.")
        return {"status": "Training Failed"}

    # 2. Train the Model
    logging.info("Starting model training...")
    try:
        pipeline.fit(X_train, y_train)
        logging.info("Model training completed successfully.")
    except Exception as e:
        logging.error(f"An error occurred during training: {e}")
        return {"status": "Training Failed"}

    # 3. Evaluate on Test Set
    y_pred = pipeline.predict(X_test)

    # Calculate metrics
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)

    metrics = {
        "rmse": rmse,
        "r2_score": r2,
        "train_samples": X_train.shape[0],
        "test_samples": X_test.shape[0]
    }

    logging.info(f"Model Evaluation Metrics (Test Set): RMSE={rmse:.2f}, R2 Score={r2:.2f}")

    # 4. Save the Model
    joblib.dump(pipeline, MODEL_PATH)
    logging.info(f"Trained model saved to {MODEL_PATH}")

    return metrics


if __name__ == '__main__':
    # Ensure the 'models' directory exists before saving the model
    import os

    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)

    # Run the main training flow
    ml_pipeline = create_full_pipeline()
    results = train_and_evaluate_model(ml_pipeline)
    print("\n--- Training Summary ---")
    print(pd.Series(results))
