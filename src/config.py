"""Project-wide constants: data locations, column groups and reproducibility settings."""

GITHUB_USER = "dougieboat"
REPO_NAME = "Moto-Insurance-Claim-Predictor"
RAW_BASE_URL = f"https://raw.githubusercontent.com/{GITHUB_USER}/{REPO_NAME}/main/data"
APP_URL = "https://moto-insurance-claim-predictor.streamlit.app"
REPO_URL = f"https://github.com/{GITHUB_USER}/{REPO_NAME}"

TRAIN_URL = f"{RAW_BASE_URL}/Train.csv"
TEST_URL = f"{RAW_BASE_URL}/Test.csv"
STATES_URL = f"{RAW_BASE_URL}/NigerianStateNames.csv"
DEFINITIONS_URL = f"{RAW_BASE_URL}/VariableDefinitions.csv"

TARGET = "target"
RANDOM_STATE = 42
TEST_SIZE = 0.20
N_FOLDS = 5

# Columns produced by the cleaning step and consumed by the model.
# Policy_Start_Quarter is engineered but never used: it repeats Policy_Start_Month
# (very high VIF, see Multicollinearity in the notebook). Whether Policy_Start_Month itself
# is used is decided by the notebook's out-of-time check and stored in the metadata.
BASE_NUMERIC_FEATURES = ["No_Pol", "Policy_Duration_Days"]
MONTH_FEATURE = "Policy_Start_Month"
AGE_FEATURES = ["Age", "Gender"]  # Gender is needed to impute Age per segment
CATEGORICAL_FEATURES = [
    "Gender",
    "Age_Status",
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
# Columns the model cannot work without (the rest may be blank).
REQUIRED_COLUMNS = ["Policy Start Date", "Policy End Date", "ProductName"]

MODEL_PATH = "model/claim_model.joblib"
METADATA_PATH = "model/model_metadata.json"
