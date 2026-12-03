"""Project-wide constants: data locations, column groups and reproducibility settings."""

GITHUB_USER = "dougieboat"
REPO_NAME = "Auto-Insurance-Claim-Predictor-Claude"
RAW_BASE_URL = f"https://raw.githubusercontent.com/{GITHUB_USER}/{REPO_NAME}/main/data"

TRAIN_URL = f"{RAW_BASE_URL}/Train.csv"
TEST_URL = f"{RAW_BASE_URL}/Test.csv"
STATES_URL = f"{RAW_BASE_URL}/NigerianStateNames.csv"
DEFINITIONS_URL = f"{RAW_BASE_URL}/VariableDefinitions.csv"

TARGET = "target"
RANDOM_STATE = 42
TEST_SIZE = 0.20

# Columns produced by the cleaning step and consumed by the model.
# Policy_Start_Quarter is engineered but left out of the model: it repeats the
# information in Policy_Start_Month (very high VIF, see notebook Section 8).
NUMERIC_FEATURES = ["No_Pol", "Policy_Duration_Days", "Policy_Start_Month"]
AGE_FEATURES = ["Age", "Gender"]  # Gender is needed to impute Age per segment
CATEGORICAL_FEATURES = [
    "Gender",
    "Car_Category",
    "Subject_Car_Colour",
    "Subject_Car_Make",
    "LGA_Name",
    "State",
    "ProductName",
]

# Raw input columns a scoring file must contain (Test.csv layout).
RAW_COLUMNS = [
    "ID",
    "Policy Start Date",
    "Policy End Date",
    "Gender",
    "Age",
    "First Transaction Date",
    "No_Pol",
    "Car_Category",
    "Subject_Car_Colour",
    "Subject_Car_Make",
    "LGA_Name",
    "State",
    "ProductName",
]

MODEL_PATH = "model/claim_model.joblib"
METADATA_PATH = "model/model_metadata.json"
