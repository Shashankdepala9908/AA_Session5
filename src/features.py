"""
features.py

Feature engineering utilities for the WalmartCleaned dataset:
- Calendar features
- Lagged sales features
- Rolling-window statistics

We build a *global* model across all Store+Dept combinations (Option A).
"""

from typing import List, Tuple

import numpy as np
import pandas as pd


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add basic calendar / time-related features based on the Date column.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain a 'Date' column of dtype datetime64.

    Returns
    -------
    df : pd.DataFrame
        DataFrame with extra calendar columns.
    """
    if "Date" not in df.columns:
        raise ValueError("DataFrame must contain a 'Date' column.")

    df = df.copy()
    df["year"] = df["Date"].dt.year
    df["month"] = df["Date"].dt.month
    df["weekofyear"] = df["Date"].dt.isocalendar().week.astype(int)
    # For weekly data, "dayofweek" may be constant, but it's okay.
    df["dayofweek"] = df["Date"].dt.dayofweek
    df["is_weekend"] = (df["dayofweek"] >= 5).astype(int)

    return df


def add_lag_and_rolling_features(
    df: pd.DataFrame,
    group_cols: List[str],
    target_col: str = "Weekly_Sales",
    lags: List[int] = None,
    rolling_windows: List[int] = None,
) -> pd.DataFrame:
    """
    Add lagged and rolling-window features for the target column.

    Features are computed *within* each group defined by group_cols to
    avoid mixing information across different Store / Dept.

    All features use only past information (no future leakage) by
    first shifting then applying rolling operations.
    """
    if lags is None:
        lags = [1, 4]  # 1 week, 4 weeks
    if rolling_windows is None:
        rolling_windows = [4, 12]  # 4-week and 12-week windows

    df = df.copy()
    df = df.sort_values(by=group_cols + ["Date"])

    grouped = df.groupby(group_cols, group_keys=False)

    # Lag features
    for lag in lags:
        lag_col = f"{target_col}_lag_{lag}"
        df[lag_col] = grouped[target_col].shift(lag)

    # Rolling statistics (mean & std) using only past values:
    for win in rolling_windows:
        mean_col = f"{target_col}_roll_mean_{win}"
        std_col = f"{target_col}_roll_std_{win}"

        # shift by 1 to ensure we only use strictly past observations
        shifted = grouped[target_col].shift(1)
        df[mean_col] = shifted.rolling(window=win).mean()
        df[std_col] = shifted.rolling(window=win).std()

    return df


def prepare_features_and_target(
    df: pd.DataFrame,
    target_col: str = "Weekly_Sales",
) -> Tuple[pd.DataFrame, pd.Series, list, list, pd.DataFrame]:
    """
    Perform full feature engineering and return X (features) and y (target).

    Steps
    -----
    - Add calendar features
    - Add lag and rolling features grouped by Store+Dept
    - Drop rows with NaN in any lag/rolling (the first few weeks of each series)
    - Define numeric and categorical feature sets (for downstream preprocessing)

    Returns
    -------
    X : pd.DataFrame
        Feature matrix (no target column).
    y : pd.Series
        Target values aligned with X.
    numeric_features : list of str
        Names of numeric feature columns.
    cat_features : list of str
        Names of categorical feature columns.
    df : pd.DataFrame
        Original df aligned with X,y (including Date and Store/Dept).
    """
    df = df.copy()

    # Basic calendar features
    df = add_calendar_features(df)

    # Group by Store+Dept if present (global model, but grouped features)
    group_cols = []
    if "Store" in df.columns:
        group_cols.append("Store")
    if "Dept" in df.columns:
        group_cols.append("Dept")

    # If Store/Dept not present, fallback to a single series
    if not group_cols:
        group_cols = ["DummyGroup"]
        df["DummyGroup"] = 0

    df = add_lag_and_rolling_features(df, group_cols=group_cols, target_col=target_col)

    # Drop rows with missing lag/rolling values (cannot be used for supervised learning)
    lag_roll_cols = [
        c for c in df.columns
        if c.startswith(target_col + "_lag_") or c.startswith(target_col + "_roll_")
    ]
    df = df.dropna(subset=lag_roll_cols)

    # Categorical features
    cat_features = []
    for c in ["Store", "Dept", "Type", "IsHoliday"]:
        if c in df.columns:
            cat_features.append(c)

    # Numeric features (excluding target and Date and categoricals)
    exclude_cols = {"Date", target_col}
    exclude_cols.update(cat_features)
    numeric_features = [
        c for c in df.columns
        if c not in exclude_cols
    ]

    feature_cols = numeric_features + cat_features

    X = df[feature_cols].copy()
    y = df[target_col].copy()

    return X, y, numeric_features, cat_features, df
