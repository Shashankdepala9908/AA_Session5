"""
main.py

End-to-end script to:

1) Load WalmartCleaned dataset
2) Engineer features (calendar, lag, rolling)
3) Time-aware train/val/test split
4) Train baselines (naïve last-week, linear regression)
5) Tune and train MLPRegressor (global model)
6) Evaluate on held-out test set and save plots

Run from the repo root, e.g.:

    python -m src.main

Make sure your CSV is located at: data/raw/walmart_cleaned.csv
(or update CSV_PATH below).
"""

from pathlib import Path

import numpy as np
import pandas as pd

from .data_load import load_walmart_data
from .evaluate import (
    plot_predictions_over_time,
    plot_residuals,
    regression_metrics,
)
from .features import prepare_features_and_target
from .model_mlp import (
    build_preprocessor,
    compute_naive_last_week_baseline,
    linear_regression_baseline,
    tune_mlp_regressor,
)


# Adjust this to match your actual file name
CSV_PATH = Path("data/raw/walmart_cleaned.csv")


def time_based_split(
    df: pd.DataFrame,
    train_frac: float = 0.7,
    val_frac: float = 0.15,
) -> pd.Series:
    """
    Given a DataFrame sorted by Date, return a split label Series with
    values in {"train", "val", "test"} using chronological order.
    """
    df = df.sort_values("Date").reset_index(drop=True)
    n = len(df)
    train_end = int(n * train_frac)
    val_end = int(n * (train_frac + val_frac))

    split = pd.Series(index=df.index, dtype="object")
    split.iloc[:train_end] = "train"
    split.iloc[train_end:val_end] = "val"
    split.iloc[val_end:] = "test"

    return split


def main():
    # 1) Load data
    print(f"Loading data from {CSV_PATH} ...")
    raw_df = load_walmart_data(CSV_PATH)
    print(f"Loaded {len(raw_df)} rows.")

    # 2) Feature engineering
    X, y, numeric_features, cat_features, full_df = prepare_features_and_target(raw_df)
    # full_df aligns with X,y and still contains Date + Store/Dept etc.
    full_df = full_df.reset_index(drop=True)
    X = X.reset_index(drop=True)
    y = y.reset_index(drop=True)

    print(f"Feature matrix shape: {X.shape}")
    print("Numeric features:", numeric_features)
    print("Categorical features:", cat_features)

    # Ensure Date column exists and is aligned
    if "Date" not in full_df.columns:
        raise ValueError("Expected 'Date' column in full_df after feature engineering.")
    full_df = full_df.sort_values("Date").reset_index(drop=True)
    X = X.loc[full_df.index]
    y = y.loc[full_df.index]

    # 3) Time-based train/val/test split
    split_labels = time_based_split(full_df, train_frac=0.7, val_frac=0.15)

    train_idx = split_labels[split_labels == "train"].index
    val_idx = split_labels[split_labels == "val"].index
    test_idx = split_labels[split_labels == "test"].index

    X_train, y_train = X.loc[train_idx], y.loc[train_idx]
    X_val, y_val = X.loc[val_idx], y.loc[val_idx]
    X_test, y_test = X.loc[test_idx], y.loc[test_idx]

    dates_train = full_df.loc[train_idx, "Date"]
    dates_val = full_df.loc[val_idx, "Date"]
    dates_test = full_df.loc[test_idx, "Date"]

    print(f"Train size: {len(train_idx)}, Val size: {len(val_idx)}, Test size: {len(test_idx)}")

    # 4) Baselines

    # 4a) Naïve last-week baseline
    naive_series = compute_naive_last_week_baseline(full_df, target_col="Weekly_Sales")
    naive_test = naive_series.loc[test_idx]
    # Drop any NaNs at the beginning of series
    valid_mask = ~naive_test.isna()
    naive_metrics = regression_metrics(y_test[valid_mask].values, naive_test[valid_mask].values)
    print("\nNaïve last-week baseline metrics (test):")
    for k, v in naive_metrics.items():
        print(f"{k}: {v:.3f}")

    # 4b) Linear regression baseline (train on train, evaluate on test)
    lr_pred_test = linear_regression_baseline(X_train, y_train, X_test)
    lr_metrics = regression_metrics(y_test.values, lr_pred_test)
    print("\nLinear regression baseline metrics (test):")
    for k, v in lr_metrics.items():
        print(f"{k}: {v:.3f}")

    # 5) MLPRegressor model with hyperparameter tuning

    # Preprocessor built only using training feature definitions
    preprocessor = build_preprocessor(numeric_features=numeric_features, cat_features=cat_features)

    print("\nTuning MLPRegressor with TimeSeriesSplit on training set...")
    best_model, cv_results = tune_mlp_regressor(X_train, y_train, preprocessor=preprocessor)

    # Optionally, refit best model on train+val to use more data
    X_trainval = pd.concat([X_train, X_val], axis=0)
    y_trainval = pd.concat([y_train, y_val], axis=0)
    print("\nRefitting best model on train+val...")
    best_model.fit(X_trainval, y_trainval)

    # 6) Final evaluation on test set
    y_pred_test = best_model.predict(X_test)
    mlp_metrics = regression_metrics(y_test.values, y_pred_test)
    print("\nMLPRegressor final metrics (test):")
    for k, v in mlp_metrics.items():
        print(f"{k}: {v:.3f}")

    # 7) Save plots
    figures_dir = Path("figures")
    figures_dir.mkdir(exist_ok=True)

    plot_predictions_over_time(
        dates=dates_test,
        y_true=y_test.values,
        y_pred=y_pred_test,
        title="MLPRegressor: Predicted vs Actual Weekly Sales (Test)",
        save_path=figures_dir / "mlp_pred_vs_actual_test.png",
    )

    plot_residuals(
        y_true=y_test.values,
        y_pred=y_pred_test,
        title="MLPRegressor Residuals (Test)",
        save_path=figures_dir / "mlp_residuals_test.png",
    )

    print("\nFigures saved to 'figures/' directory.")
    print("Done.")


if __name__ == "__main__":
    main()
