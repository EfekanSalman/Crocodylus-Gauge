import joblib
import pandas as pd
import numpy as np
import os
import logging
from src.crocodilus_gauge.config import MODEL_PATH, LENGTH_COL, TARGET_COLUMN

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')


def load_model(model_path: str):
    """
    Loads the trained machine learning pipeline from a .joblib file.

    Args:
        model_path (str): The full path to the saved model file.

    Returns:
        Pipeline: The loaded scikit-learn Pipeline object.

    Raises:
        FileNotFoundError: If the model file cannot be found.
    """
    if not os.path.exists(model_path):
        logging.error(f"Model file not found at: {model_path}")
        raise FileNotFoundError(f"Ensure the model is trained and saved at: {model_path}")

    logging.info(f"Loading model from {model_path}...")
    try:
        pipeline = joblib.load(model_path)
        logging.info("Model loaded successfully.")
        return pipeline
    except Exception as e:
        logging.error(f"Error loading the model: {e}")
        raise


def create_new_crocodile_data(length: float, genus: str = 'Crocodylus'):
    """
    Creates a standardized DataFrame for a new crocodile observation.

    The prediction pipeline expects input features to be in the original DataFrame format
    and contain all columns seen during training (even if they are later dropped).

    Args:
        length (float): Observed length of the crocodile in meters (m).
        genus (str): The genus of the crocodile (default: 'Crocodylus').

    Returns:
        pd.DataFrame: A single-row DataFrame ready for prediction.
    """
    logging.info(f"Creating data point for a {genus} with length {length}m.")

    # Add all columns, except TARGET_COL, in line with the raw structure of the training data.
    # Irrelevant ones (ID, Name, Notes) will be dropped by the cleaner.
    # This is CRITICAL for the InitialDataCleaner in the pipeline to work properly.
    data = {
        'Observation_ID': [9999],
        'Common_Name': ['Unknown Croc'],
        'Scientific_Name': ['Unknown Species'],
        'Family': ['Crocodylidae'],
        'Genus': [genus],
        LENGTH_COL: [length],
        TARGET_COLUMN: [np.nan],
        'Age_Class': ['Adult'],  # Default values added
        'Sex': ['Male'],  # Default values added
        'Date_of_Observation': ['01-01-2025'],
        'Country_Region': ['Unknown'],  # Default values added
        'Habitat_Type': ['River'],  # Default values added
        'Conservation_Status': ['Least Concern'],  # Default values added
        'Observer_Name': ['API User'],
        'Notes': ['New observation']
    }

    # Standardize column names (as done in data_processing.py)
    df = pd.DataFrame(data)
    df.columns = df.columns.str.replace('[^A-Za-z0-9_]+', '_', regex=True).str.strip('_')
    df.columns = df.columns.str.replace('__+', '_', regex=True)

    return df


def predict_weight(pipeline, new_data: pd.DataFrame):
    """
    Uses the trained pipeline to predict the weight of the new crocodile observation.

    Args:
        pipeline (Pipeline): The loaded scikit-learn Pipeline.
        new_data (pd.DataFrame): DataFrame containing the new observation.

    Returns:
        float: The predicted weight in kilograms (kg).
    """
    # The pipeline automatically runs the InitialDataCleaner, LengthCubedTransformer,
    # Imputer, and Scaler before applying the Random Forest model.
    predicted_weight = pipeline.predict(new_data)

    if predicted_weight.size > 0:
        return predicted_weight[0]
    return np.nan


if __name__ == '__main__':
    try:
        # --- 1. Load the Model ---
        model_pipeline = load_model(MODEL_PATH)

        # --- 2. Define New Data ---
        # Example 1: Predicted weight of a newly observed large crocodile
        test_length_1 = 5.5  # meters
        test_genus_1 = 'Crocodylus'

        # Example 2: Predicted weight of a smaller, different crocodile species
        test_length_2 = 1.2  # meters
        test_genus_2 = 'Gavialis'

        # --- 3. Make Predictions ---

        # Prediction 1
        new_croc_data_1 = create_new_crocodile_data(test_length_1, test_genus_1)
        pred_weight_1 = predict_weight(model_pipeline, new_croc_data_1)

        print("\n" + "=" * 50)
        print(f"Prediction 1: {test_genus_1} Crocodile")
        print(f"Input Length: {test_length_1} meters")
        print(f"Predicted Weight: {pred_weight_1:.2f} kg")
        print("=" * 50)

        # Prediction 2
        new_croc_data_2 = create_new_crocodile_data(test_length_2, test_genus_2)
        pred_weight_2 = predict_weight(model_pipeline, new_croc_data_2)

        print("\n" + "=" * 50)
        print(f"Prediction 2: {test_genus_2} Crocodile")
        print(f"Input Length: {test_length_2} meters")
        print(f"Predicted Weight: {pred_weight_2:.2f} kg")
        print("=" * 50)

    except FileNotFoundError as e:
        logging.error(
            f"Prediction failed. Ensure you have run 'model_pipeline.py' first to save the model. Details: {e}")
    except Exception as e:
        logging.error(f"An unexpected error occurred during prediction: {e}")
