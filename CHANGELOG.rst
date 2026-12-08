Changelog
=========

All notable changes to this project are documented in this file.

Unreleased
----------

* ``POST /train/{id}`` drops rows whose target is missing instead of failing
  with ``500``, and reports the count as ``rows_dropped_missing_target``. If
  fewer than four labelled rows remain, it returns ``400``.
* Boolean feature columns are trained on as 0/1 numbers. Datetime and
  timedelta feature columns are rejected with ``400`` instead of ``500``.
* ``POST /predict/{id}`` returns ``400`` when a row lacks a feature or has a
  ``null`` value, and names the rows and columns. Previously the value was
  silently imputed. A column missing from every row now reports the same
  message instead of ``Prediction failed``.
* Uploads larger than ``MAX_UPLOAD_MB`` return ``413`` instead of ``400``.
* The README and API reference list all status codes (400, 404, 413, 422, 500)
  and describe the Compose Postgres defaults (``insight`` / ``insight``) as
  local development values. Compose now publishes the Postgres port on
  ``127.0.0.1`` only.
* The 0.1.0 entry below now includes the work that was listed as unreleased
  when the tag was created, and carries the tag date.

0.1.0 (2026-11-22)
------------------

* Initial application: CSV upload, exploratory analysis, a Random Forest
  baseline, predictions, and a Streamlit dashboard.
* Configuration is loaded from environment variables (see ``.env.example``).
  ``DATABASE_URL`` and the older alias ``DB_URL`` are both accepted.
* Application factory, ``/health`` endpoint, ``GET /datasets/{id}``, and stricter
  CSV validation (file type, empty files, missing target column, upload size).
* Unit and API tests, GitHub Actions CI (Python 3.11–3.13), Dockerfile, and
  working Compose entrypoints.
* Apache License 2.0, contributor notes, and a complete project README.
