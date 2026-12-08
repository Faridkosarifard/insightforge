"""Baseline training for classification and regression, plus validation errors."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from insightforge.services.automl import (
    MIN_TRAIN_ROWS,
    TrainingError,
    infer_task_type,
    normalize_features,
    train_baseline,
)


def test_infer_task_type_classification_and_regression() -> None:
    assert infer_task_type(pd.Series(["a", "b", "a"])) == "classification"
    assert infer_task_type(pd.Series([0, 1, 0, 1])) == "classification"
    assert infer_task_type(pd.Series(range(20))) == "regression"


def test_train_classifier_on_iris(iris_frame: pd.DataFrame) -> None:
    result = train_baseline(iris_frame, "species", n_estimators=20)
    assert result["task_type"] == "classification"
    assert result["estimator"] == "RandomForestClassifier"
    assert 0.0 <= result["metrics"]["accuracy"] <= 1.0
    assert "f1_macro" in result["metrics"]
    # Three iris classes should produce a one-vs-rest ROC AUC.
    assert "roc_auc_ovr" in result["metrics"]
    predictions = result["model"].predict(iris_frame.drop(columns=["species"]).head(3))
    assert len(predictions) == 3


def test_train_regressor(regression_frame: pd.DataFrame) -> None:
    result = train_baseline(regression_frame, "y", n_estimators=20)
    assert result["task_type"] == "regression"
    assert result["estimator"] == "RandomForestRegressor"
    metrics = result["metrics"]
    assert {"mae", "rmse", "r2"} <= metrics.keys()
    assert metrics["mae"] >= 0.0


def test_train_handles_missing_and_categorical() -> None:
    frame = pd.DataFrame(
        {
            "num": [1.0, None, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
            "cat": ["x", "y", "x", "y", "x", "y", "x", None],
            "label": ["yes", "no", "yes", "no", "yes", "no", "yes", "no"],
        }
    )
    result = train_baseline(frame, "label", n_estimators=20)
    assert result["task_type"] == "classification"
    assert result["metrics"]["accuracy"] >= 0.0


def test_train_binary_roc_auc() -> None:
    frame = pd.DataFrame(
        {
            "x": [0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1],
            "y": [0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1],
        }
    )
    result = train_baseline(frame, "y", n_estimators=20)
    assert "roc_auc" in result["metrics"]


def test_train_rejects_missing_target(iris_frame: pd.DataFrame) -> None:
    with pytest.raises(TrainingError, match="not in the dataset"):
        train_baseline(iris_frame, "not_a_column")


def test_train_rejects_too_few_rows() -> None:
    frame = pd.DataFrame({"x": [1, 2], "y": [0, 1]})
    with pytest.raises(TrainingError, match=str(MIN_TRAIN_ROWS)):
        train_baseline(frame, "y")


def test_train_rejects_no_features() -> None:
    frame = pd.DataFrame({"y": [0, 1, 0, 1, 0, 1]})
    with pytest.raises(TrainingError, match="feature column"):
        train_baseline(frame, "y")


def test_train_rejects_all_missing_target() -> None:
    frame = pd.DataFrame({"x": [1, 2, 3, 4], "y": [None, None, None, None]})
    with pytest.raises(TrainingError, match="entirely missing"):
        train_baseline(frame, "y")


def test_stratify_fallback_on_rare_class() -> None:
    # One class appears once, so stratified splitting fails and we fall back.
    frame = pd.DataFrame(
        {
            "x": list(range(8)),
            "y": ["a", "a", "a", "a", "a", "a", "a", "b"],
        }
    )
    result = train_baseline(frame, "y", n_estimators=10)
    assert result["task_type"] == "classification"


def test_train_drops_rows_with_missing_target(iris_frame: pd.DataFrame) -> None:
    frame = iris_frame.copy()
    frame.loc[[0, 60, 120], "species"] = None
    result = train_baseline(frame, "species", n_estimators=10)
    assert result["rows_dropped_missing_target"] == 3
    clean = train_baseline(iris_frame, "species", n_estimators=10)
    assert clean["rows_dropped_missing_target"] == 0


def test_train_missing_target_in_regression(regression_frame: pd.DataFrame) -> None:
    frame = regression_frame.copy()
    frame.loc[[1, 5], "y"] = np.nan
    result = train_baseline(frame, "y", n_estimators=10)
    assert result["task_type"] == "regression"
    assert result["rows_dropped_missing_target"] == 2


def test_train_rejects_when_too_few_labelled_rows_remain() -> None:
    frame = pd.DataFrame({"x": [1, 2, 3, 4, 5, 6], "y": ["a", "b", "a", None, None, None]})
    with pytest.raises(TrainingError, match="3 rows have a missing target"):
        train_baseline(frame, "y")


def test_train_with_bool_features() -> None:
    frame = pd.DataFrame(
        {
            "flag": [True, False, True, False, True, False, True, False],
            "maybe": pd.Series([True, None, False, True, None, False, True, False], dtype=object),
            "nullable": pd.array([True, False, None, True, False, True, False, True], dtype="boolean"),
            "y": ["a", "b", "a", "b", "a", "b", "a", "b"],
        }
    )
    result = train_baseline(frame, "y", n_estimators=10)
    predictions = result["model"].predict(frame.drop(columns=["y"]).head(2).fillna(True))
    assert len(predictions) == 2


@pytest.mark.parametrize("kind", ["datetime", "timedelta"])
def test_train_rejects_datetime_and_timedelta_features(kind: str) -> None:
    values = pd.date_range("2026-01-01", periods=8, freq="D")
    column = values if kind == "datetime" else values - values[0]
    frame = pd.DataFrame({"when": column, "x": range(8), "y": ["a", "b"] * 4})
    with pytest.raises(TrainingError, match="'when'"):
        train_baseline(frame, "y")


def test_normalize_features_converts_only_bool_columns() -> None:
    frame = pd.DataFrame(
        {
            "flag": [True, False, True],
            "gappy": pd.Series([True, None, False], dtype=object),
            "number": [1, 2, 3],
            "text": ["a", "b", "c"],
            "empty": pd.Series([None, None, None], dtype=object),
        }
    )
    out = normalize_features(frame)
    assert out["flag"].tolist() == [1.0, 0.0, 1.0]
    assert out["gappy"].isna().tolist() == [False, True, False]
    assert out["gappy"].dropna().tolist() == [1.0, 0.0]
    assert out["number"].tolist() == [1, 2, 3]
    assert out["text"].tolist() == ["a", "b", "c"]
    assert out["empty"].isna().all()
    assert frame["flag"].dtype == bool


def test_trained_model_exposes_feature_names(iris_frame: pd.DataFrame) -> None:
    model = train_baseline(iris_frame, "species", n_estimators=10)["model"]
    names = list(model.feature_names_in_)
    assert names == ["sepal_length", "sepal_width", "petal_length", "petal_width"]


def test_bool_columns_are_remembered_by_saved_pipeline() -> None:
    frame = pd.DataFrame(
        {
            "x": list(range(8)),
            "flag": [True, False] * 4,
            "y": ["a", "b"] * 4,
        }
    )
    model = train_baseline(frame, "y", n_estimators=10)["model"]
    assert model.named_steps["normalize"].bool_columns_ == ["flag"]
    as_bool = model.predict(pd.DataFrame([{"x": 1, "flag": True}]))
    as_text = model.predict(pd.DataFrame([{"x": 1, "flag": "TRUE"}]))
    assert as_bool.tolist() == as_text.tolist()
