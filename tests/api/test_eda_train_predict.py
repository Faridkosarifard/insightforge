"""EDA, training, and prediction endpoints."""

from __future__ import annotations

from pathlib import Path
from typing import ClassVar

import pandas as pd
import pytest
from fastapi.testclient import TestClient


def upload_iris(client: TestClient, iris_bytes: bytes, target: str | None = "species") -> int:
    params: dict[str, str] = {"name": "iris"}
    if target:
        params["target"] = target
    response = client.post(
        "/datasets",
        params=params,
        files={"file": ("iris.csv", iris_bytes, "text/csv")},
    )
    assert response.status_code == 200, response.text
    return int(response.json()["id"])


def upload_frame(client: TestClient, frame: pd.DataFrame, name: str, target: str) -> int:
    csv_bytes = frame.to_csv(index=False).encode("utf-8")
    response = client.post(
        "/datasets",
        params={"name": name, "target": target},
        files={"file": (f"{name}.csv", csv_bytes, "text/csv")},
    )
    assert response.status_code == 200, response.text
    return int(response.json()["id"])


def test_eda_and_missing_dataset(client: TestClient, iris_bytes: bytes) -> None:
    assert client.post("/eda/99").status_code == 404
    dataset_id = upload_iris(client, iris_bytes)
    response = client.post(f"/eda/{dataset_id}")
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["dataset_id"] == dataset_id
    report = body["report_json"]
    assert report["n_rows"] == 150
    assert report["target"]["type"] == "categorical"
    assert "setosa" in report["target"]["top_counts"]


def test_train_requires_target(client: TestClient, iris_bytes: bytes) -> None:
    dataset_id = upload_iris(client, iris_bytes, target=None)
    response = client.post(f"/train/{dataset_id}")
    assert response.status_code == 400
    assert "Target column" in response.json()["detail"]


def test_train_and_predict_iris(client: TestClient, iris_bytes: bytes) -> None:
    dataset_id = upload_iris(client, iris_bytes)
    missing = client.post("/train/99")
    assert missing.status_code == 404

    trained = client.post(f"/train/{dataset_id}", params={"n_estimators": 20})
    assert trained.status_code == 200, trained.text
    body = trained.json()
    assert body["task_type"] == "classification"
    assert body["estimator"] == "RandomForestClassifier"
    assert "accuracy" in body["metrics"]
    assert body["artifact_path"]
    assert Path(body["artifact_path"]).is_file()

    rows = [
        {
            "sepal_length": 5.1,
            "sepal_width": 3.5,
            "petal_length": 1.4,
            "petal_width": 0.2,
        }
    ]
    predicted = client.post(f"/predict/{dataset_id}", json=rows)
    assert predicted.status_code == 200, predicted.text
    preds = predicted.json()["predictions"]
    assert len(preds) == 1
    assert preds[0] in {"setosa", "versicolor", "virginica"}


def test_predict_errors(client: TestClient, iris_bytes: bytes) -> None:
    dataset_id = upload_iris(client, iris_bytes)
    assert client.post(f"/predict/{dataset_id}", json=[]).status_code == 400
    assert client.post(f"/predict/{dataset_id}", json=[{"x": 1}]).status_code == 404

    client.post(f"/train/{dataset_id}", params={"n_estimators": 20})
    bad = client.post(f"/predict/{dataset_id}", json=[{"not": "features"}])
    assert bad.status_code == 400
    assert "Missing feature values" in bad.json()["detail"]


def test_predict_rejects_too_many_rows(client: TestClient, iris_bytes: bytes) -> None:
    dataset_id = upload_iris(client, iris_bytes)
    client.post(f"/train/{dataset_id}", params={"n_estimators": 20})
    rows = [{"sepal_length": 5.0, "sepal_width": 3.0, "petal_length": 1.0, "petal_width": 0.2}] * 10_001
    response = client.post(f"/predict/{dataset_id}", json=rows)
    assert response.status_code == 400
    assert "10" in response.json()["detail"]


def test_train_and_predict_regression(client: TestClient, regression_frame: pd.DataFrame) -> None:
    dataset_id = upload_frame(client, regression_frame, "synth", "y")
    trained = client.post(f"/train/{dataset_id}", params={"n_estimators": 20})
    assert trained.status_code == 200, trained.text
    assert trained.json()["task_type"] == "regression"
    rows = [{"x": 10, "group": "a"}]
    predicted = client.post(f"/predict/{dataset_id}", json=rows)
    assert predicted.status_code == 200
    assert isinstance(predicted.json()["predictions"][0], float)


def test_eda_missing_file_returns_404(client: TestClient, iris_bytes: bytes, app) -> None:
    dataset_id = upload_iris(client, iris_bytes)
    # Remove the stored file to simulate a missing artifact.
    from sqlalchemy.orm import Session

    from insightforge.models import Dataset

    factory = app.state.session_factory
    session: Session = factory()
    try:
        row = session.get(Dataset, dataset_id)
        assert row is not None
        Path(row.filename).unlink()
    finally:
        session.close()
    response = client.post(f"/eda/{dataset_id}")
    assert response.status_code == 404
    assert "missing" in response.json()["detail"].lower()


def test_train_invalid_dataset_file(client: TestClient, tmp_path: Path, app, iris_bytes: bytes) -> None:
    # Not used; kept as a hook if we add more file-corruption cases.
    dataset_id = upload_iris(client, iris_bytes)
    from sqlalchemy.orm import Session

    from insightforge.models import Dataset

    session: Session = app.state.session_factory()
    try:
        row = session.get(Dataset, dataset_id)
        assert row is not None
        Path(row.filename).write_text("", encoding="utf-8")
    finally:
        session.close()
    # empty csv with no columns/content
    response = client.post(f"/train/{dataset_id}", params={"n_estimators": 20})
    assert response.status_code == 400


def test_train_rejects_too_few_rows(client: TestClient) -> None:
    frame = pd.DataFrame({"x": [1, 2, 3], "y": ["a", "b", "a"]})
    dataset_id = upload_frame(client, frame, "tiny", "y")
    response = client.post(f"/train/{dataset_id}", params={"n_estimators": 20})
    assert response.status_code == 400
    assert "rows" in response.json()["detail"].lower()


def test_predict_missing_artifact_returns_404(client: TestClient, iris_bytes: bytes, app) -> None:
    dataset_id = upload_iris(client, iris_bytes)
    trained = client.post(f"/train/{dataset_id}", params={"n_estimators": 20})
    assert trained.status_code == 200
    Path(trained.json()["artifact_path"]).unlink()
    response = client.post(
        f"/predict/{dataset_id}",
        json=[{"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2}],
    )
    assert response.status_code == 404
    assert "artifact" in response.json()["detail"].lower()


IRIS_ROW = {"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2}


def _train_iris(client: TestClient, iris_bytes: bytes) -> int:
    dataset_id = upload_iris(client, iris_bytes)
    trained = client.post(f"/train/{dataset_id}", params={"n_estimators": 20})
    assert trained.status_code == 200, trained.text
    assert trained.json()["rows_dropped_missing_target"] == 0
    return dataset_id


def test_train_drops_rows_with_missing_target(client: TestClient, iris_frame: pd.DataFrame) -> None:
    frame = iris_frame.copy()
    frame.loc[[3, 70], "species"] = None
    dataset_id = upload_frame(client, frame, "iris_gaps", "species")
    trained = client.post(f"/train/{dataset_id}", params={"n_estimators": 20})
    assert trained.status_code == 200, trained.text
    assert trained.json()["rows_dropped_missing_target"] == 2
    predicted = client.post(f"/predict/{dataset_id}", json=[IRIS_ROW])
    assert predicted.status_code == 200, predicted.text


def test_train_with_too_few_labelled_rows_returns_400(client: TestClient) -> None:
    frame = pd.DataFrame({"x": [1, 2, 3, 4, 5], "y": ["a", "b", None, None, None]})
    dataset_id = upload_frame(client, frame, "sparse_labels", "y")
    response = client.post(f"/train/{dataset_id}", params={"n_estimators": 20})
    assert response.status_code == 400
    assert "target" in response.json()["detail"]


def test_train_and_predict_with_bool_feature(client: TestClient) -> None:
    frame = pd.DataFrame(
        {
            "x": list(range(12)),
            "flag": [i % 3 == 0 for i in range(12)],
            "y": ["a" if i % 2 == 0 else "b" for i in range(12)],
        }
    )
    dataset_id = upload_frame(client, frame, "with_bool", "y")
    trained = client.post(f"/train/{dataset_id}", params={"n_estimators": 20})
    assert trained.status_code == 200, trained.text
    predicted = client.post(f"/predict/{dataset_id}", json=[{"x": 3, "flag": True}, {"x": 4, "flag": False}])
    assert predicted.status_code == 200, predicted.text
    assert len(predicted.json()["predictions"]) == 2


def test_train_with_bool_feature_containing_gaps(client: TestClient) -> None:
    flags = ["True", "False", "", "True", "False", "True", "", "False", "True", "False"]
    csv = "x,flag,y\n" + "\n".join(f"{i},{flag},{'a' if i % 2 else 'b'}" for i, flag in enumerate(flags))
    response = client.post(
        "/datasets",
        params={"name": "bool_gaps", "target": "y"},
        files={"file": ("bool_gaps.csv", csv.encode(), "text/csv")},
    )
    assert response.status_code == 200, response.text
    dataset_id = response.json()["id"]
    trained = client.post(f"/train/{dataset_id}", params={"n_estimators": 20})
    assert trained.status_code == 200, trained.text
    predicted = client.post(f"/predict/{dataset_id}", json=[{"x": 1, "flag": True}])
    assert predicted.status_code == 200, predicted.text


def test_date_like_text_column_is_treated_as_category(client: TestClient) -> None:
    frame = pd.DataFrame(
        {
            "when": [f"2026-01-{day:02d}" for day in range(1, 13)],
            "x": list(range(12)),
            "y": ["a" if i % 2 == 0 else "b" for i in range(12)],
        }
    )
    dataset_id = upload_frame(client, frame, "dates_as_text", "y")
    trained = client.post(f"/train/{dataset_id}", params={"n_estimators": 20})
    assert trained.status_code == 200, trained.text


def test_predict_reports_rows_with_absent_features(client: TestClient, iris_bytes: bytes) -> None:
    dataset_id = _train_iris(client, iris_bytes)
    rows = [IRIS_ROW, {"sepal_length": 6.0}, IRIS_ROW]
    response = client.post(f"/predict/{dataset_id}", json=rows)
    assert response.status_code == 400
    detail = response.json()["detail"]
    assert "1 of 3 rows" in detail
    assert "row 1: sepal_width, petal_length, petal_width" in detail
    assert "row 0" not in detail


def test_predict_rejects_null_values(client: TestClient, iris_bytes: bytes) -> None:
    dataset_id = _train_iris(client, iris_bytes)
    response = client.post(f"/predict/{dataset_id}", json=[IRIS_ROW, {**IRIS_ROW, "petal_width": None}])
    assert response.status_code == 400
    assert "row 1: petal_width" in response.json()["detail"]


def test_predict_rejects_nan_literal(client: TestClient, iris_bytes: bytes) -> None:
    dataset_id = _train_iris(client, iris_bytes)
    body = '[{"sepal_length": NaN, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2}]'
    response = client.post(f"/predict/{dataset_id}", content=body, headers={"Content-Type": "application/json"})
    assert response.status_code == 400
    assert "row 0: sepal_length" in response.json()["detail"]


def test_predict_report_is_truncated_for_many_rows(client: TestClient, iris_bytes: bytes) -> None:
    dataset_id = _train_iris(client, iris_bytes)
    response = client.post(f"/predict/{dataset_id}", json=[{"sepal_length": 1.0}] * 25)
    assert response.status_code == 400
    detail = response.json()["detail"]
    assert "25 of 25 rows" in detail
    assert "and 15 more rows" in detail


def test_predict_ignores_extra_columns_and_reordered_keys(client: TestClient, iris_bytes: bytes) -> None:
    dataset_id = _train_iris(client, iris_bytes)
    row = dict(reversed(list(IRIS_ROW.items())))
    row["species"] = "setosa"
    response = client.post(f"/predict/{dataset_id}", json=[row])
    assert response.status_code == 200, response.text


def _artifact_path(app, dataset_id: int) -> Path:
    from insightforge.models import Model

    session = app.state.session_factory()
    try:
        row = session.query(Model).filter_by(dataset_id=dataset_id).order_by(Model.id.desc()).first()
        assert row is not None
        return Path(row.artifact_path)
    finally:
        session.close()


class _ModelWithoutFeatureNames:
    def predict(self, features: pd.DataFrame) -> list[str]:
        return ["setosa"] * len(features)


class _ModelWithEmptyFeatureNames:
    feature_names_in_: ClassVar[list[str]] = []

    def predict(self, features: pd.DataFrame) -> list[str]:
        return ["setosa"] * len(features)


@pytest.mark.parametrize("replacement", [_ModelWithoutFeatureNames, _ModelWithEmptyFeatureNames])
def test_predict_fails_closed_when_model_has_no_feature_names(
    client: TestClient, iris_bytes: bytes, app, replacement: type
) -> None:
    import joblib

    dataset_id = _train_iris(client, iris_bytes)
    joblib.dump(replacement(), _artifact_path(app, dataset_id))
    response = client.post(f"/predict/{dataset_id}", json=[IRIS_ROW])
    assert response.status_code == 500
    assert response.json()["detail"] == "Stored model has no feature names"


BOOL_FRAME = pd.DataFrame(
    {
        "x": list(range(12)),
        "flag": [i % 3 == 0 for i in range(12)],
        "group": ["a", "b"] * 6,
        "y": ["p" if i % 2 == 0 else "q" for i in range(12)],
    }
)


def test_predict_accepts_bool_strings_for_bool_feature(client: TestClient) -> None:
    dataset_id = upload_frame(client, BOOL_FRAME, "bool_strings", "y")
    assert client.post(f"/train/{dataset_id}", params={"n_estimators": 20}).status_code == 200

    expected = client.post(f"/predict/{dataset_id}", json=[{"x": 3, "flag": True, "group": "a"}]).json()["predictions"]
    for text in ["true", "TRUE", " True "]:
        response = client.post(f"/predict/{dataset_id}", json=[{"x": 3, "flag": text, "group": "a"}])
        assert response.status_code == 200, response.text
        assert response.json()["predictions"] == expected

    expected_false = client.post(f"/predict/{dataset_id}", json=[{"x": 4, "flag": False, "group": "a"}]).json()
    response = client.post(f"/predict/{dataset_id}", json=[{"x": 4, "flag": "false", "group": "a"}])
    assert response.status_code == 200, response.text
    assert response.json()["predictions"] == expected_false["predictions"]


def test_predict_bool_strings_are_not_accepted_for_numeric_or_text_features(client: TestClient) -> None:
    dataset_id = upload_frame(client, BOOL_FRAME, "bool_strings_other", "y")
    assert client.post(f"/train/{dataset_id}", params={"n_estimators": 20}).status_code == 200
    numeric = client.post(f"/predict/{dataset_id}", json=[{"x": "true", "flag": True, "group": "a"}])
    assert numeric.status_code == 400
    text = client.post(f"/predict/{dataset_id}", json=[{"x": 3, "flag": "yes", "group": "a"}])
    assert text.status_code == 400
