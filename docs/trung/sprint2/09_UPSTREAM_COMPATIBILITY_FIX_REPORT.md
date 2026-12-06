# Sprint 2 — Upstream compatibility fix

## Scope and regression

Branch `trung/s2-feature-analysis`, HEAD `09cb24ce5be1d8cdffdf3ccd52b6cb74ae3aea42`. The ten prior failures are enumerated individually with original traces in `08_REGRESSION_ROOT_CAUSE_AND_FIX_REPORT.md`. One stale upstream manifest used `large_string`; one mock CSV timestamp parsed as microseconds under pandas 3.1.1; eight CLI fixture cases inferred Arrow large strings and failed before their intended assertion. No original check was skipped, weakened, or xfailed.

- `tests/test_sprint1_integration_smoke.py`: explicitly cast timezone-naive timestamp to ns at fixture boundary before behavioral call, preserving values; behavioral formulas unchanged.
- `tests/test_sprint2_cli.py`: `_write_fixture_parquet` explicitly safe-casts inferred Arrow `large_string` to `string` and timestamps to ns. Both normal fixtures and intentionally corrupted fixtures use it, so only intended corruption is introduced. No change to app validation.
- `src/data/migrate_arrow_schema.py`: audit by default; optional output stages copies, checks columns/order, safe casts only large_string to string with offset bounds, compares every original column after safe round-trip and every output table on readback. It never overwrites production. `tests/test_migrate_arrow_schema.py` tests staging, exact value preservation, protected output, nested target rejection. The one-time verified local installation/rollback driver and audit remain in the workspace, not part of Git.

Smoke plus CLI, migration, behavioral and integration focused suite: **27 passed**. Each previous failed test is covered by the targeted suite plus full data integration; `tests/test_data_integration.py`: **1 passed**. `pytest -q -rs -m "not integration"`: **189 passed, 2 deselected**. Full suite: **191 passed, 0 failed, 0 skipped**, 1 warning. `pip check`, `compileall -q src app tests`, `git diff --check` PASS. Python 3.14.4, pandas 3.1.1, PyArrow 26.0.1, scikit-learn 1.9.1, LightGBM 4.7.0. Python 3.13 execution NOT_VERIFIED; no interpreter available and no packages changed.

`python -m app.cli validate` exited 1 because `artifacts/models/lgbm.joblib` is absent, after data checks; independent `app.cli.validate_data_artifacts()` returns data contract PASS. This is a model handoff/development-demo limitation; no model was retrained.

## Changes and ownership

A Trung: `src/features/sprint2_analysis.py`, `src/features/sprint2_integration.py`, `tests/test_sprint2_trung.py`, Sprint 2 docs and aggregate results. B upstream compatibility for Toàn review: `src/data/migrate_arrow_schema.py`, `tests/test_migrate_arrow_schema.py`, `tests/test_sprint1_integration_smoke.py`, `tests/test_sprint2_cli.py`. C local artifact migration: four split Parquet plus behavioral runtime metadata; never commit these. Suggested separately reviewed commits A and B after approval. Existing raw/manifest/EDA changes are outside scope.
