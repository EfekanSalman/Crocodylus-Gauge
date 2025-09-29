import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

from src.crocodilus_gauge.config import LENGTH_COL, LENGTH_CUBED_COL, TARGET_COLUMN
import logging
from typing import List

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

class InitialDataCleaner(BaseEstimator, TransformerMixin):
    """
    Custom transformer to perform initial data cleaning of the dataset by dropping
    irrelevant columns defined in the project configuration.

    This transformer is placed early in the pipeline to reduce data dimensionality
    """

    def __init__(self, irrelevant_columns: List[str]):
        """
        Initializes the cleaner.

        Args:
            irrelevant_columns (List[str]): A list of column names to be ignored and dropped from the feature set.
        """
        self.irrelevant_columns = irrelevant_columns

    def fit(self, X: pd.DataFrame, y:None):
        """
        Fit method. No learning (no parameters to be fitted) is required for simple column dropping.

        Args:
            X (pd.DataFrame): Input data(features)
            y (pd.Series, optional): Target variable. Defaults to None.

        Returns:
            self: Returns the instance itself.
        """
        logging.debug('Initial data cleaning completed.')
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Applies the cleaning transformation by dropping the specified columns.

        Args:
            X (pd.DataFrame): Data to transform.

        Returns:
            pd.DataFrame: Transformed data with irrelevant columns removed.
        """
        df = X.copy()

        # Identify columns present in the DataFrame to drop
        cols_to_drop = [col for col in self.irrelevant_columns if col in df.columns]

        df_cleaned = df.drop(columns=cols_to_drop, errors='ignore')

        logging.debug(f"Initial cleaning performed. Dropped columns: {cols_to_drop}")
        return df_cleaned


class LengthCubedTransformer(BaseEstimator, TransformerMixin):
    """
    Custom transformer to implement the crucial biological feature engineering:
    A crocodile's weight is proportional to the cube of its length.

    This transformer creates the 'Observed_Length_m_Cubed' feature.
    """

    def __init__(self, length_col: str = LENGTH_COL, cubed_col: str = LENGTH_CUBED_COL):
        """
        Initializes the transformer with column names.

        Args:
            length_col (str): The name of the input length column.
            cubed_col (str): The name of the new cubed feature column.
        """
        self.length_col = length_col
        self.cubed_col = cubed_col

    def fit(self, X: pd.DataFrame, y:None):
        """
        Fit method. No learning is required for this transformation.

        Args:
            X (pd.DataFrame): Input data (features).
            y (pd.Series, optional): Target variable. Defaults to None.

        Returns:
            self: Returns the instance itself.
        """
        logging.debug('Length Cubed Transformer fitting completed.')
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Creates the Length Cubed feature (X^3).

        Args:
            X (pd.DataFrame): Data to transform.

        Returns:
            pd.DataFrame: Transformed data including the new cubed feature.
        """
        df = X.copy()

        if self.length_col in df.columns:
            # Ensure only positive values are used for cubic calculation
            # (though length should generally be positive, this protects against noise)
            df[self.length_col] = df[self.length_col].apply(lambda x: x if pd.isna(x) or x > 0 else np.nan)

            # Apply the cubic transformation
            df[self.cubed_col] = df[self.length_col] ** 3

            logging.debug(f"Created new feature: {self.cubed_col}")
        else:
            logging.warning(f"Length column '{self.length_col}' not found. Skipping cubed feature creation.")

        return df