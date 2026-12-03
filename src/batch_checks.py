"""Checks applied to an uploaded batch file before it is scored (used by the Streamlit app)."""

import pandas as pd

from src.config import RAW_COLUMNS, REQUIRED_COLUMNS, TARGET

MAX_ROWS = 50_000


def check_batch(frame):
    """Return (problems, warnings). Any problem stops scoring; warnings are shown but scoring continues."""
    problems, warnings = [], []
    missing = [c for c in REQUIRED_COLUMNS if c not in frame.columns]
    if missing:
        problems.append(f"The file is missing required columns: {', '.join(missing)}.")
    if len(frame) == 0:
        problems.append("The file has no rows.")
    if len(frame) > MAX_ROWS:
        problems.append(f"The file has {len(frame):,} rows; the limit is {MAX_ROWS:,}.")
    if problems:
        return problems, warnings

    if TARGET in frame.columns:
        warnings.append(f"The file has a `{TARGET}` column. It was ignored: estimates use policy details only.")
    start = pd.to_datetime(frame["Policy Start Date"], errors="coerce")
    end = pd.to_datetime(frame["Policy End Date"], errors="coerce")
    bad_dates = int((start.isna() | end.isna()).sum())
    if bad_dates:
        warnings.append(f"{bad_dates:,} rows have a missing or unreadable date; their policy term was estimated.")
    backwards = int((end < start).sum())
    if backwards:
        warnings.append(f"{backwards:,} rows end before they start; their policy term was estimated.")
    absent = [c for c in RAW_COLUMNS if c not in frame.columns and c != "ID"]
    if absent:
        warnings.append(f"Columns not in the file were treated as not recorded: {', '.join(absent)}.")
    return problems, warnings
