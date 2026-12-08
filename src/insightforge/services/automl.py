"""Train a scikit-learn baseline on a tabular DataFrame."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

MIN_TRAIN_ROWS = 4
CLASSIFICATION_CARDINALITY = 10


class TrainingError(ValueError):
    """Raised when a dataset cannot be used to train a baseline model."""


def infer_task_type(y: pd.Series) -> str:
    """Classify a target as classification or regression.

    A numeric column with more than ten distinct values is treated as regression;
    every other target is classification.
    """
    if y.dtype.kind in "ifu" and y.nunique(dropna=True) > CLASSIFICATION_CARDINALITY:
        return "regression"
    return "classification"


def _is_bool_column(column: pd.Series) -> bool:
    """Return True for bool columns, including bool columns that contain missing values."""
    if pd.api.types.is_bool_dtype(column):
        return True
    if column.dtype != object:
        return False
    present = column.dropna()
    return not present.empty and bool(present.map(lambda value: isinstance(value, bool | np.bool_)).all())


_BOOL_STRINGS = {"true": True, "false": False}


def _bool_to_number(value: Any, *, allow_strings: bool) -> Any:
    """Map a boolean (or, at prediction time, a "true"/"false" string) to 1.0/0.0.

    Missing values stay missing. Any other value is returned unchanged.
    """
    if isinstance(value, bool | np.bool_):
        return float(value)
    if allow_strings and isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in _BOOL_STRINGS:
            return float(_BOOL_STRINGS[lowered])
    return value


def _convert_bool_columns(frame: pd.DataFrame, bool_columns: list[str]) -> pd.DataFrame:
    """Return a copy of ``frame`` with the given boolean columns turned into 0/1 floats.

    The remembered ``bool_columns`` are the columns that were boolean during
    training. For those columns, "true"/"false" strings (any letter case, surrounding
    whitespace ignored) are converted as well. Boolean columns that are not
    remembered are still converted when their dtype shows it. Missing values stay
    missing. Other values are left unchanged.
    """
    out = frame.copy()
    for name in frame.columns:
        column = frame[name]
        remembered = str(name) in bool_columns
        if not (remembered or _is_bool_column(column)):
            continue
        converted = [_bool_to_number(value, allow_strings=remembered) for value in column.astype(object).tolist()]
        if all(isinstance(value, float) or _is_missing_scalar(value) for value in converted):
            out[name] = pd.Series(
                [np.nan if _is_missing_scalar(value) else value for value in converted],
                index=column.index,
                dtype="float64",
            )
        else:
            out[name] = pd.Series(converted, index=column.index, dtype=object)
    return out


def _is_missing_scalar(value: Any) -> bool:
    if value is None or value is pd.NA or value is pd.NaT:
        return True
    return isinstance(value, float | np.floating) and bool(np.isnan(value))


class BooleanNormalizer(FunctionTransformer):  # type: ignore[misc]
    """Pipeline step that turns boolean feature columns into 0/1 floats.

    It subclasses FunctionTransformer so that scikit-learn records
    ``feature_names_in_`` for the pipeline. The columns that were boolean during
    training are stored in ``bool_columns_`` and saved with the model, so that a
    prediction request that sends booleans as the strings "true" and "false"
    (in any letter case) is converted the same way as the training data.
    """

    def fit(self, x: pd.DataFrame, y: Any = None) -> BooleanNormalizer:
        super().fit(x, y)
        self.bool_columns_: list[str] = [str(name) for name in x.columns if _is_bool_column(x[name])]
        return self

    def transform(self, x: pd.DataFrame) -> pd.DataFrame:
        super().transform(x)
        columns = getattr(self, "bool_columns_", None)
        if columns is None:
            columns = [str(name) for name in x.columns if _is_bool_column(x[name])]
        return _convert_bool_columns(x, columns)


def normalize_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Apply the boolean normalization fitted on ``frame`` itself (used to decide column roles)."""
    return BooleanNormalizer().fit(frame).transform(frame)


def _unsupported_columns(features: pd.DataFrame) -> list[str]:
    return [str(name) for name in features.columns if features[name].dtype.kind in "mM"]


def train_baseline(
    df: pd.DataFrame,
    target: str,
    *,
    n_estimators: int = 200,
    test_size: float = 0.2,
    random_state: int = 42,
) -> dict[str, Any]:
    """Fit a Random Forest baseline with a standard numeric/categorical pipeline.

    Returns a dict with ``task_type``, ``estimator``, ``metrics``, and ``model``
    (the fitted sklearn pipeline).
    """
    if target not in df.columns:
        raise TrainingError(f"Target column {target!r} is not in the dataset")
    if len(df) < MIN_TRAIN_ROWS:
        raise TrainingError(f"Need at least {MIN_TRAIN_ROWS} rows to train a baseline model, got {len(df)}")

    features = df.drop(columns=[target])
    labels = df[target]
    if labels.isna().all():
        raise TrainingError("Target column is entirely missing")
    if features.shape[1] == 0:
        raise TrainingError("Dataset must contain at least one feature column besides the target")
    unsupported = _unsupported_columns(features)
    if unsupported:
        raise TrainingError(
            "Datetime and timedelta feature columns are not supported: "
            + ", ".join(repr(name) for name in unsupported)
            + ". Drop them or encode them as numbers."
        )

    # A row without a label cannot be used for fitting or scoring, so it is dropped.
    labelled = labels.notna()
    dropped = int((~labelled).sum())
    if dropped:
        features = features.loc[labelled]
        labels = labels.loc[labelled]
        if len(labels) < MIN_TRAIN_ROWS:
            raise TrainingError(
                f"Need at least {MIN_TRAIN_ROWS} rows with a target value to train a baseline model, "
                f"got {len(labels)} ({dropped} rows have a missing target)"
            )

    task = infer_task_type(labels)
    # Column roles are decided on the normalized frame, which is what the preprocessor will see.
    numeric_cols = normalize_features(features).select_dtypes(include="number").columns.tolist()
    categorical_cols = [column for column in features.columns if column not in numeric_cols]

    preprocessor = ColumnTransformer(
        [
            (
                "num",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric_cols,
            ),
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("oh", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical_cols,
            ),
        ]
    )

    if task == "classification":
        estimator: Any = RandomForestClassifier(n_estimators=n_estimators, random_state=random_state)
        estimator_name = "RandomForestClassifier"
    else:
        estimator = RandomForestRegressor(n_estimators=n_estimators, random_state=random_state)
        estimator_name = "RandomForestRegressor"

    pipeline = Pipeline(
        [
            ("normalize", BooleanNormalizer()),
            ("prep", preprocessor),
            ("model", estimator),
        ]
    )

    stratify = labels if task == "classification" else None
    try:
        x_train, x_test, y_train, y_test = train_test_split(
            features,
            labels,
            test_size=test_size,
            random_state=random_state,
            stratify=stratify,
        )
    except ValueError:
        x_train, x_test, y_train, y_test = train_test_split(
            features,
            labels,
            test_size=test_size,
            random_state=random_state,
            stratify=None,
        )

    pipeline.fit(x_train, y_train)
    y_hat = pipeline.predict(x_test)

    if task == "classification":
        metrics: dict[str, Any] = {
            "accuracy": float(accuracy_score(y_test, y_hat)),
            "f1_macro": float(f1_score(y_test, y_hat, average="macro", zero_division=0)),
        }
        _maybe_add_roc_auc(pipeline, x_test, y_test, metrics)
    else:
        metrics = {
            "mae": float(mean_absolute_error(y_test, y_hat)),
            "rmse": float(np.sqrt(mean_squared_error(y_test, y_hat))),
            "r2": float(r2_score(y_test, y_hat)),
        }

    return {
        "task_type": task,
        "estimator": estimator_name,
        "metrics": metrics,
        "model": pipeline,
        "rows_dropped_missing_target": dropped,
    }


def _maybe_add_roc_auc(
    pipeline: Pipeline,
    x_test: pd.DataFrame,
    y_test: pd.Series,
    metrics: dict[str, Any],
) -> None:
    if not hasattr(pipeline, "predict_proba"):
        return
    try:
        proba = pipeline.predict_proba(x_test)
    except Exception:
        return
    try:
        if proba.ndim == 2 and proba.shape[1] == 2:
            metrics["roc_auc"] = float(roc_auc_score(y_test, proba[:, 1]))
        elif proba.ndim == 2 and proba.shape[1] > 2:
            metrics["roc_auc_ovr"] = float(roc_auc_score(y_test, proba, multi_class="ovr"))
    except ValueError:
        return
