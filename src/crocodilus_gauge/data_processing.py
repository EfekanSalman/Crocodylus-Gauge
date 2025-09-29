import pandas as pd
from sklearn.model_selection import train_test_split
from src.crocodilus_gauge.config import DATA_PATH, TARGET_COLUMN, TEST_SIZE, RANDOM_STATE
import logging
from typing import Tuple

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')


def load_data(file_path: str = DATA_PATH) -> pd.DataFrame:
    """
    Loads the crocodile dataset from a CSV file and performs column name standardization.

    The function performs basic cleaning on column headers by replacing spaces
    and special characters with underscores for easier access in Python code.

    Args:
        file_path (str): The path to the CSV file to load.

    Returns:
        pd.DataFrame: DataFrame with standardized column names. Returns an empty
                      DataFrame if the file is not found.
    """
    try:
        df = pd.read_csv(file_path, low_memory=False)

        # Standardize column names: replace non-alphanumeric characters
        # (excluding underscore) with underscore, then strip leading/trailing underscores.
        df.columns = df.columns.str.replace('[^A-Za-z0-9_]+', '_', regex=True).str.strip('_')

        # Simple cleanup for common patterns if they persist (like double underscores)
        df.columns = df.columns.str.replace('__+', '_', regex=True)

        logging.info(f"Data successfully loaded and column names standardized. Shape: {df.shape}")

        return df
    except FileNotFoundError:
        logging.error(f"Error: Dataset not found at {file_path}. Please ensure the file exists.")
        return pd.DataFrame()


def clean_and_split_data(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Cleans the data by removing rows with missing target values,
    separates features (X) from the target (y), and splits the data into
    training and testing sets.

    Args:
        df (pd.DataFrame): The loaded DataFrame.

    Returns:
        tuple: A tuple containing (X_train, X_test, y_train, y_test) DataFrames/Series.
    """
    if df.empty:
        logging.warning("Input DataFrame is empty. Returning empty sets.")
        return pd.DataFrame(), pd.DataFrame(), pd.Series(dtype='float64'), pd.Series(dtype='float64')

    # Remove rows where the target variable (weight) is missing, as these cannot be used for training
    initial_rows = df.shape[0]
    df_cleaned = df.dropna(subset=[TARGET_COLUMN]).copy()
    rows_dropped = initial_rows - df_cleaned.shape[0]

    if rows_dropped > 0:
        logging.info(f"Dropped {rows_dropped} rows due to missing target '{TARGET_COLUMN}'.")

    if df_cleaned.empty:
        logging.error("DataFrame is empty after dropping missing target values.")
        return pd.DataFrame(), pd.DataFrame(), pd.Series(dtype='float64'), pd.Series(dtype='float64')

    # Separate features and target
    X = df_cleaned.drop(columns=[TARGET_COLUMN])
    y = df_cleaned[TARGET_COLUMN]

    # Split into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )

    logging.info(f"Data split successful. Train size: {X_train.shape[0]}, Test size: {X_test.shape[0]}.")

    return X_train, X_test, y_train, y_test
