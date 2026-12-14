# Sprint 2 Review Fix Report ? Toan

Date: 2026-12-05
Repository: `financial-fraud-detection`
Branch: `toan`
Review base: `8ebf4de8aefd8c2dda1e1678f2d34b5aefeeefeb`
Local main ref at review start: `6896b1b72ac8197ab40b58c1ef2f4f6e5e7ec955`

## 1. Initial state and scope

The local branch was `toan` at the reviewed commit. The working tree had no tracked modifications; pre-existing untracked Sprint 1 command logs and `TOAN_SPRINT2_REMAINING_WORK.md` were preserved. `git fetch origin` failed because GitHub port 443 was unreachable. No pull, merge, branch switch, stage, commit, or push was performed. Cached refs therefore do not establish current remote freshness.

The reviewer findings still applied. Work was limited to S2-F01 through S2-F04 that can be completed independently. No Sparkov download, EDA, split rebuild, behavioral feature rebuild, baseline retraining, final holdout scoring, or other members' experiments were run.

## 2. Root causes and fixes

### S2-F01 ? unit tests depended on ignored artifacts

`test_status_reports_development_ready_and_final_blocked` used repository-local model files through `configs/demo.yaml`; `test_validate_reports_all_behavioral_features_in_contract_order` called the production validator with local Sparkov Parquet. Two evaluation tests also used ignored prediction files from `results/imbalance/mock/`.

The status test now creates synthetic files under `tmp_path` and injects that root. Data validation is split into reusable manifest and behavioral validators with explicit contract parameters; production defaults remain the Sparkov row counts, 25 normalized columns, 10 features, `nearest_row_count`, and the approved split hash. Small fixtures cover manifest hash/count/ID integrity, schema/order/dtypes, behavioral row counts, feature order and artifact checksums. Full Sparkov tests use the registered `integration` marker and skip only when required artifacts are absent. Existing artifacts that are present but invalid still fail the assertions. The evaluation tests now create prediction CSVs in `tmp_path` from the checked-in synthetic sample rather than reading ignored model outputs.

### S2-F02 ? threshold metadata was not bound to the selected experiment

Previously the final gate did not verify the threshold's strategy, seed, experiment ID or file checksum against the final handoff. It accepted incomplete model metadata for strategy/seed and expected `threshold_source` inside the threshold JSON, while the evaluator's canonical field is `selected_on`.

Final mode now requires and checks a threshold checksum and locked threshold metadata. It matches model and threshold metadata against the final handoff for `experiment_id`, model ID, feature set, strategy, seed, split hash, rule and validation source; it also checks model/config checksums, model commit, feature order, lock state and test protocol before prediction. The explicit contract is `selected_on: validation` in the threshold artifact, matched to `threshold_source: validation` in the final config. No `run_id` to `experiment_id` conversion is inferred. Existing evaluator outputs carry `run_id`; the owners still need to confirm whether final artifacts will provide an `experiment_id` or an explicit mapping before a real handoff is accepted.

The evaluator can represent a no-alert threshold just above the maximum score, including a value slightly above 1 when all scores are at 1. The demo now accepts any finite non-negative threshold while continuing to validate scores in [0, 1] and apply exactly `score >= threshold`. A locked threshold is never adjusted by the demo.

### S2-F03 ? no valid final-mode path had been exercised

A small synthetic fixture now creates its own train/validation/test manifest, fitted logistic model, model/config/threshold metadata and checksums, fixed test manifest, and approved synthetic config under `tmp_path`. It calls both `validate_final()` and `run_demo(..., mode="final")`, verifies manifest order and output counts, gets both alert and no-alert rows, and checks that output files contain no raw sample IDs or ground-truth labels. Additional parametrized tests reject missing/mismatched config and metadata, checksums, model/threshold locks, validation source, protocol, manifest hash, duplicate or out-of-test IDs and missing artifacts. A spy verifies invalid handoff is rejected before prediction. Synthetic approval exists only inside the fixture; production config remains pending.

## 3. Files changed

- `app/cli.py` ? injectable data-contract validators and production Sparkov integration call.
- `app/offline_demo.py` ? strict final provenance/checksum checks, test-only split-hash injection, and evaluator-compatible no-alert thresholds.
- `configs/demo.yaml` ? explicit pending `threshold_sha256` field.
- `pytest.ini`, `tests/test_data_integration.py`, `tests/test_sprint2_artifacts_integration.py` ? integration classification and conditional skips.
- `tests/test_sprint2_cli.py`, `tests/test_sprint2_offline_demo.py`, `tests/test_evaluation_run_validation.py` ? isolated fixtures and regression coverage.
- `README.md` ? artifact-independent versus integration tests, setup/artifact procedure, current branch/remote limitation, handoff contract and teammate checklist.
- `docs/sprint2/Toan_Sprint2_Report.md` ? appended current review-fix evidence; earlier 102/103-test reports retained as historical runs.
- `docs/sprint2/Toan_Sprint2_Review_Fix_Report.md` ? this report.

No data, model, prediction, LFS, or historical metric artifact was changed. No repository artifacts were deleted.

## 4. Verification evidence

Environment: Python 3.13.7, pandas 2.2.3, PyArrow 22.0.0; dependency versions are from the active environment.

| Check | Result |
|---|---|
| Targeted CLI, offline-demo and evaluation tests | 95 passed, 0 failed, 0 skipped; existing AnyIO warning |
| Clean source checkout collection | 187 collected; imports verified to resolve inside the isolated copy |
| Clean source checkout unit/non-artifact suite (`-m "not integration"`) | 185 passed, 2 integration items deselected |
| Clean source checkout full suite | 185 passed, 2 skipped because Sparkov artifacts were intentionally excluded: `test_full_pipeline_artifacts_preserve_rows_time_contract_and_hashes` (raw/audit/normalized/split files absent) and `test_sparkov_artifacts_satisfy_production_data_contract` (normalized/split/behavioral files absent) |
| Full local regression with artifacts | 187 passed, 0 failed, 0 skipped |
| `python -m app.cli smoke-test` | 1 passed |
| `python -m app.cli validate` | PASS: 1,852,394 rows, 25 columns, all 10 features including `txn_count_24h`, behavioral hashes PASS |
| Development demo | PASS, 20/20 predictions; synthetic validation sample had 0 alerts and 20 no-alerts (not a performance result) |
| Synthetic final E2E | PASS in test fixture; alert and no-alert cases, output/summary/log checks passed |
| Python compile, `pip check`, environment verification | PASS; no missing required packages or absolute user paths reported |
| `git diff --check` | PASS |
| Split hash | Unchanged: `aabb7d14153b48bc353dc84d25b624cce1b74f321edb74edfc6138ba08faf5b8` |

One existing third-party AnyIO `PytestRemovedIn10Warning` remains. The clean source suite used the active environment; a new isolated dependency installation was not attempted because package-index access had previously failed with `WinError 10013`. Other-machine verification was not performed. Neither result is represented as PASS.

## 5. Handoff and remaining review

S2-F05 remains `BLOCKED_BY_TEAM_HANDOFF`. There is no real locked final model/threshold bundle or approved fixed test manifest/protocol. The final config still has `lock_status: pending` and `final_test_protocol_approved: false`; no real Sparkov final E2E or holdout scoring was run.

Remaining blockers are owner confirmation of the `experiment_id` versus evaluator `run_id` contract, delivery of model/strategy/threshold metadata and checksums, approved test protocol and manifest, clean-environment installation, another-machine verification, and remote freshness when GitHub access is available. The source changes and evidence are ready for Trung to review; merge readiness is `PENDING_REVIEW` until that review is complete.

## 6. Reviewer-requested status

```text
BRANCH: toan
HEAD_SHA: 8ebf4de8aefd8c2dda1e1678f2d34b5aefeeefeb (fixes are uncommitted)
FILES_CHANGED: app/cli.py; app/offline_demo.py; configs/demo.yaml; pytest.ini; tests/test_data_integration.py; tests/test_evaluation_run_validation.py; tests/test_sprint2_cli.py; tests/test_sprint2_offline_demo.py; tests/test_sprint2_artifacts_integration.py; README.md; docs/sprint2/Toan_Sprint2_Report.md; docs/sprint2/Toan_Sprint2_Review_Fix_Report.md
S2-F01_STATUS: PASS ? clean-source unit suite passes; production integration tests remain strict
S2-F02_STATUS: PASS ? strict synthetic contract tests pass; owner confirmation of experiment_id/run_id naming is still needed for real handoff
S2-F03_STATUS: PASS ? synthetic final E2E and fail-closed cases pass
S2-F04_STATUS: PARTIAL ? documentation and local reproducibility checks updated; clean install, remote freshness, and another-machine run NOT_VERIFIED
S2-F05_STATUS: BLOCKED_BY_TEAM_HANDOFF
CLEAN_CHECKOUT_TESTS: 185 passed, 2 integration deselected in unit run; full clean suite 185 passed, 2 expected integration skips; 187 collected
FULL_LOCAL_TESTS: 187 passed, 0 failed, 0 skipped; targeted suite 95 passed; smoke test 1 passed
SKIPPED_TESTS_AND_REASONS: Clean full suite skipped test_data_integration due absent raw/audit/normalized/split artifacts and test_sprint2_artifacts_integration due absent normalized/split/behavioral artifacts; both ran locally and passed
DEVELOPMENT_E2E: PASS, 20/20 predictions; 0 alerts is only this synthetic sample's result
SYNTHETIC_FINAL_E2E: PASS; temporary synthetic model and manifest only
REAL_FINAL_E2E: NOT_RUN ? no real approved handoff/protocol
OTHER_MACHINE_VERIFICATION: NOT_VERIFIED
SPLIT_HASH_CHANGED: NO
REMAINING_BLOCKERS: Owner agreement on experiment_id/run_id field contract; final model/strategy/threshold handoff and checksums; approved test protocol/manifest; clean install; another-machine verification; fetch origin when network is available; Trung review
READY_TO_MERGE_DEVELOPMENT: PENDING_REVIEW
SPRINT2_TOAN_COMPLETE: NO
```

No Git index or history action was performed. All changes remain unstaged and uncommitted for review.
