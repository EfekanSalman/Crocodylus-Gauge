import unittest
import pandas as pd
import numpy as np
from src.crocodilus_gauge.feature_engineering import InitialDataCleaner, LengthCubedTransformer
from src.crocodilus_gauge.config import IRRELEVANT_COLUMNS, LENGTH_COL, LENGTH_CUBED_COL

# --- Setup Test Data ---
# Create a sample DataFrame that mimics the structure of the actual crocodile dataset
# for testing purposes.
SAMPLE_DATA = {
    'Observation_ID': [101, 102, 103, 104, 105],
    'Common_Name': ['Saltwater Croc', 'Nile Croc', 'Gharial', 'Saltwater Croc', 'American Croc'],
    'Observed_Length_m': [4.0, 2.5, np.nan, 5.0, 3.2],
    'Observed_Weight (kg)': [500, 150, 60, 1200, 300],
    'Genus': ['Crocodylus', 'Crocodylus', 'Gavialis', 'Crocodylus', 'Crocodylus'],
    'Notes': ['A very large specimen.', 'Observed near river bank.', 'None', 'Aggressive', 'Juvenile']
}
SAMPLE_DF = pd.DataFrame(SAMPLE_DATA)
# Standardize the column names manually to match the processing expected by the cleaner
SAMPLE_DF.columns = SAMPLE_DF.columns.str.replace('[^A-Za-z0-9_]+', '_', regex=True).str.strip('_')
SAMPLE_DF.columns = SAMPLE_DF.columns.str.replace('__+', '_', regex=True)


class TestInitialDataCleaner(unittest.TestCase):
    """
    Tests the InitialDataCleaner transformer for correct column dropping.
    """

    def test_irrelevant_columns_are_dropped(self):
        """
        Verify that the InitialDataCleaner successfully removes all columns
        defined as IRRELEVANT_COLUMNS in the config.
        """
        cleaner = InitialDataCleaner()
        cleaned_df = cleaner.fit_transform(SAMPLE_DF.copy())

        # Check if the dropped columns are not in the resulting DataFrame
        for col in IRRELEVANT_COLUMNS:
            # We check if the column was actually in the original data before asserting it's gone
            if col in SAMPLE_DF.columns:
                self.assertNotIn(col, cleaned_df.columns,
                                 f"Column '{col}' was expected to be dropped but is still present.")

        # Define the expected remaining columns based on the config and sample data
        expected_remaining_cols = [
            col for col in SAMPLE_DF.columns
            if col not in IRRELEVANT_COLUMNS and col != 'Observed_Weight_kg'  # Target column is kept
        ]

        # Check if the number of remaining columns is correct
        # Note: The target column 'Observed_Weight_kg' should be kept here.
        # Check against the total columns remaining
        # Sample DF has 6 columns, 2 are irrelevant: (6 - 2) = 4 remaining
        # Irrelevant columns in SAMPLE_DF: 'Observation_ID', 'Common_Name', 'Notes' (3 columns)
        # Remaining: Observed_Length_m, Observed_Weight_kg, Genus
        # Expected: 3 columns.
        expected_count = len(['Observed_Length_m', 'Observed_Weight_kg', 'Genus'])
        self.assertEqual(len(cleaned_df.columns), expected_count,
                         "The number of columns after cleaning is incorrect.")

        # Check that the necessary columns (Length, Weight, Genus) are preserved
        self.assertIn(LENGTH_COL, cleaned_df.columns)
        self.assertIn('Observed_Weight_kg', cleaned_df.columns)
        self.assertIn('Genus', cleaned_df.columns)

    def test_cleaner_preserves_row_count(self):
        """
        Verify that the cleaner only modifies columns and does not drop any rows.
        """
        cleaner = InitialDataCleaner()
        cleaned_df = cleaner.fit_transform(SAMPLE_DF.copy())

        self.assertEqual(len(SAMPLE_DF), len(cleaned_df),
                         "InitialDataCleaner modified the number of rows.")


class TestLengthCubedTransformer(unittest.TestCase):
    """
    Tests the LengthCubedTransformer for correct feature creation and naming.
    """

    def test_new_feature_is_created(self):
        """
        Verify that the transformer successfully creates the cubed length feature.
        """
        transformer = LengthCubedTransformer()
        transformed_df = transformer.fit_transform(SAMPLE_DF.copy(), y=None)

        # Check if the new column exists
        self.assertIn(LENGTH_CUBED_COL, transformed_df.columns,
                      f"Expected column '{LENGTH_CUBED_COL}' was not created.")

    def test_cubed_calculation_is_accurate(self):
        """
        Verify that the calculation for the new feature (length cubed) is mathematically correct.
        """
        transformer = LengthCubedTransformer()
        transformed_df = transformer.fit_transform(SAMPLE_DF.copy(), y=None)

        # Test values against known results (length^3)
        original_lengths = transformed_df[LENGTH_COL].iloc[[0, 1, 3]].values  # Use non-NaN values
        cubed_values = transformed_df[LENGTH_CUBED_COL].iloc[[0, 1, 3]].values

        # Expected values: 4.0^3=64, 2.5^3=15.625, 5.0^3=125
        expected_cubed = original_lengths ** 3

        # Use np.testing.assert_array_almost_equal for float comparison robustness
        np.testing.assert_array_almost_equal(cubed_values, expected_cubed, decimal=4,
                                             err_msg="The cubed length calculation is incorrect.")

    def test_nan_values_are_preserved(self):
        """
        Verify that NaN values in the original length column result in NaN in the cubed column,
        as imputation should happen later in the standard sklearn pipeline.
        """
        transformer = LengthCubedTransformer()
        transformed_df = transformer.fit_transform(SAMPLE_DF.copy(), y=None)

        # The third row (index 2) had an NaN value for length in SAMPLE_DATA
        self.assertTrue(pd.isna(transformed_df[LENGTH_CUBED_COL].iloc[2]),
                        "NaN value in length was not preserved as NaN in the cubed feature.")


if __name__ == '__main__':
    unittest.main(argv=['first-arg-is-ignored'], exit=False)
