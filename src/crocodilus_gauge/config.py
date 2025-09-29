from pathlib import Path
from typing import List

# --- DIRECTORY CONFIGURATION (Using pathlib for robustness) ---
# Resolve the project root dynamically, regardless of where the script is run from.
# Path(__file__).resolve() is the current file (config.py).
# .parents[2] goes up 3 levels: (1) crocodilus_gauge/ (2) src/ (3) Crocodilus-Gauge/ (Project Root)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
MODELS_DIR = PROJECT_ROOT / "models"

# Ensure directories exist (good practice)
MODELS_DIR.mkdir(parents=True, exist_ok=True)
RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)

# --- FILE PATHS ---
DATA_PATH = RAW_DATA_DIR / "crocodile_dataset.csv"
MODEL_PATH = MODELS_DIR / "crocodile_weight_predictor.joblib"

# --- FEATURE AND TARGET CONFIGURATION ---
TARGET_COLUMN: str = "Observed_Weight_kg"
LENGTH_COL: str = "Observed_Length_m"
LENGTH_CUBED_COL: str = "Observed_Length_m_Cubed" # Feature Engineering output

# Columns to be treated as categorical features
CATEGORICAL_FEATURES: List[str] = [
    "Genus",
    "Age_Class",
    "Sex",
    "Country_Region",
    "Habitat_Type",
    "Conservation_Status"
]

# Columns to be treated as numerical features (including the target)
NUMERIC_FEATURES: List[str] = [
    LENGTH_COL,
    TARGET_COLUMN
]

# Columns that should be dropped by the InitialDataCleaner
IRRELEVANT_COLUMNS: List[str] = [
    "Observation_ID",
    "Common_Name",
    "Scientific_Name",
    "Family", # Genus is sufficient
    "Date_of_Observation",
    "Observer_Name",
    "Notes"
]

# --- TRAINING CONFIGURATION ---
TEST_SIZE: float = 0.2
RANDOM_STATE: int = 42
