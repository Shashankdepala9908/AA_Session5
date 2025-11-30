"""
data_load.py

Module for loading the WalmartCleaned dataset.
Assumes a single CSV file with at least the following columns:

- Store (int)
- Dept (int)
- Date (str / datetime)
- Weekly_Sales (float)
- IsHoliday (bool or int)
- Temperature, Fuel_Price, CPI, Unemployment (optional numeric)
- Type, Size, and any MarkDown* columns (optional)

Adjust column names if your CSV differs.
"""

from pathlib import Path
from typing import Union

import pandas as pd


def load_walmart_data(csv_path: Union[str, Path]) -> pd.DataFrame:
    """
    Load the WalmartCleaned CSV, parse dates, and sort chronologically.

    Parameters
    ----------
    csv_path : str or Path
        Path to the WalmartCleaned CSV file.

    Returns
    -------
    df : pd.DataFrame
        Cleaned DataFrame sorted by Date.
    """
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV not found at: {csv_path}")

    df = pd.read_csv(csv_path)

    # Standardize column names (strip spaces; keep original case)
    df.columns = [c.strip() for c in df.columns]

    # Parse date column (adjust if dataset uses a different name)
    date_col_candidates = ["Date", "date", "Week", "week"]
    date_col = None
    for c in date_col_candidates:
        if c in df.columns:
            date_col = c
            break
    if date_col is None:
        raise ValueError("Could not find a date column (expected one of: Date, date, Week, week).")

    df[date_col] = pd.to_datetime(df[date_col])
    df = df.sort_values(by=[date_col])

    # Ensure target column exists
    target_col_candidates = ["Weekly_Sales", "weekly_sales", "Sales", "sales"]
    target_col = None
    for c in target_col_candidates:
        if c in df.columns:
            target_col = c
            break
    if target_col is None:
        raise ValueError("Could not find a sales target column (expected Weekly_Sales / Sales).")

    # Rename to standard names used in the rest of the code
    if date_col != "Date":
        df = df.rename(columns={date_col: "Date"})
    if target_col != "Weekly_Sales":
        df = df.rename(columns={target_col: "Weekly_Sales"})

    return df
