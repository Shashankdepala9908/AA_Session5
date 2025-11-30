"""
model_mlp.py

Defines preprocessing, baseline models, and the MLPRegressor + hyperparameter tuning
for a global Walmart sales forecasting model.
"""

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def build_preprocessor(
    numeric_features: List[str],
    cat_features: List[str],
) -> ColumnTransformer:
    """
    Build a ColumnTransformer that:
    - imputes + scales numeric features
    - imputes + one-hot encodes categorical features
    """
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, cat_features),
        ],
        remainder="drop",
    )

    return preprocessor


def compute_naive_last_week_baseline(
    df_with_dates: pd.DataFrame,
    target_col: str = "Weekly_Sales",
) -> pd.Series:
    """
    Naïve baseline: predict each week's sales as the previous week's sales
    for the same Store+Dept (if available). If Store/Dept are missing,
    uses global previous value.

    Assumes df_with_dates is sorted by Date.

    Returns a pd.Series of naive predictions aligned with df_with_dates[target_col].
    """
    df = df_with_dates.copy().sort_values("Date")

    if {"Store", "Dept"}.issubset(df.columns):
        df["naive_pred"] = (
            df.groupby(["Store", "Dept"], group_keys=False)[target_col]
            .shift(1)
        )
    else:
        df["naive_pred"] = df[target_col].shift(1)

    return df["naive_pred"]


def linear_regression_baseline(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
) -> np.ndarray:
    """
    Simple linear regression baseline on engineered features.
    """
    lr = LinearRegression()
    lr.fit(X_train, y_train)
    y_pred = lr.predict(X_test)
    return y_pred


def tune_mlp_regressor(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    preprocessor: ColumnTransformer,
    random_state: int = 42,
) -> Tuple[Pipeline, Dict]:
    """
    Hyperparameter tuning for MLPRegressor using TimeSeriesSplit.

    Returns
    -------
    best_model : Pipeline
        Pipeline(preprocessor -> MLPRegressor) fitted on X_train / y_train.
    cv_results : dict
        GridSearchCV cv_results_ dictionary (for reporting).
    """
    mlp = MLPRegressor(
        hidden_layer_sizes=(64, 32),
        activation="relu",
        solver="adam",
        alpha=1e-4,
        learning_rate_init=1e-3,
        max_iter=200,
        random_state=random_state,
        early_stopping=False,
    )

    pipe = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", mlp),
        ]
    )

    param_grid = {
        "regressor__hidden_layer_sizes": [(64,), (64, 32), (128, 64)],
        "regressor__alpha": [1e-4, 1e-3, 1e-2],
        "regressor__learning_rate_init": [1e-3, 5e-4],
        "regressor__max_iter": [200, 300],
    }

    tscv = TimeSeriesSplit(n_splits=3)

    grid_search = GridSearchCV(
        estimator=pipe,
        param_grid=param_grid,
        cv=tscv,
        scoring="neg_mean_absolute_error",
        n_jobs=-1,
        verbose=2,
    )

    grid_search.fit(X_train, y_train)

    best_model = grid_search.best_estimator_
    cv_results = grid_search.cv_results_
    print("Best MLP params:", grid_search.best_params_)
    print("Best CV MAE:", -grid_search.best_score_)

    return best_model, cv_results
