# S2-T08 — Final regression and handoff

> **Latest review:** The two preceding commits (`0c454196edbaf33e46aa7e5a2fd49045207476bd` and `20f9ec8e92e2363d60b7bab56b693465b5aaae4f`) were pushed as reported by Trung and confirmed by remote ref. Failure/blocker entries below are historical where superseded by later updates. Feature order is seven baseline numeric + ten behavioral numeric + two categorical, matching Final Demo. E4–E6 technical handoff is ready; feature importance and cold-start prediction performance remain blocked on model handoff from Tú.

## Status

- T00 PASS: fetched, local main fast-forwarded to `09cb24ce5be1d8cdffdf3ccd52b6cb74ae3aea42`, created `trung/s2-feature-analysis` at that SHA. Local source/test/manifest/EDA backup and stash documented in `00_GIT_AND_ENVIRONMENT_SETUP.md`.
- T01 PARTIAL: behavioral validator PASS, checksums/ID coverage/feature schema PASS; upstream manifest and split ID Arrow types `large_string` conflict with main `string` contract.
- T02/T03 PASS: train class analysis and grouped figures generated; interpretation and no test-label policy in `02_BEHAVIORAL_FEATURE_ANALYSIS.md`.
- T04 PASS for existing/new targeted leakage fixtures, 11 passed. This does not prove online deployment semantics.
- T05 PASS for observed cold-start distribution; performance by cold-start BLOCKED_BY_MODEL_HANDOFF.
- T06 PARTIAL: join helper and synthetic LR training/prediction smoke PASS; real handoff conditional on upstream schema and team agreement. No E4–E6 full experiments performed.
- T07 BLOCKED_BY_MODEL_HANDOFF; plan in `06_FEATURE_IMPORTANCE_STATUS.md`.
- T08 FAIL: full regression is not green; see below.

## Executed tests

Python `.venv-clean\Scripts\python.exe`: mock test official main 5 passed; behavioral + new integration/leakage tests 11 passed; feature artifact validator PASS; `pip check` PASS; `compileall -q src tests` exit 0. `pytest -q -rs -m "not integration"`: **178 passed, 9 failed, 2 deselected**; `pytest -q -rs`: **179 passed, 10 failed, 0 skipped**, one warning. These are actual outcomes; no failures are masked. A targeted main `tests/test_sprint1_integration_smoke.py` run shows pandas 3.1.1 CSV parsing produces timestamp precision incompatible with strict behavioral `datetime64[ns]` check. Targeted `tests/test_sprint2_cli.py` fails when synthetic normalized ID gets Arrow `large_string` while application requires `string`. Full integration additionally fails because existing split manifest Arrow ID is `large_string`. This is not evidence that all failures have the same cause: detailed failure review is required with code owners. No other member's code or Sprint 1 artifacts were modified to force a pass.

`git diff --check` exit 128 because sandbox LFS filter subprocess reports `NtCreateDirectoryObject ... 0xC0000022`; a scoped check excluding the two raw paths returned 0, but does not certify the raw-filter paths. Git staged diff was empty. No stage, commit, push, merge or raw/split/formula change.

## Outputs / ownership

Trung scope: `src/features/sprint2_integration.py`, `src/features/sprint2_analysis.py`, `tests/test_sprint2_trung.py`, `docs/trung/sprint2/*.md`, aggregate CSV/plots in `results/features/sprint2/`. Existing changes `docs/data_manifest.json`, `results/eda/*` and the two LFS raw status entries predate this work, remain untouched, and must not be staged with Trung work. Raw/processed/split/feature Parquets, metadata, virtual environments and per-transaction data are not deliverables. The stash and backup must remain until user approves removal.

## Team decisions

Toàn: review old mock test delta and official serialization of local manifest/splits, identify compatible artifact transfer/rebuild without replacing current artifacts before approval. Tú: confirm E4–E6 inputs, settings and chosen representation; provide models/predictions when ready. Khoa: agree validation importance and cold-start analysis protocol. Resolve pandas/PyArrow synthetic fixture differences and timestamp precision with relevant owners. Verify actual online observed event and late-arrival policy. Current status **PARTIAL / NOT READY TO COMMIT OR MERGE** until regressions and artifact contract are resolved and reviewed.

## Regression investigation update

All ten failures individually reproduced and classified in `08_REGRESSION_ROOT_CAUSE_AND_FIX_REPORT.md`; none was silently suppressed. A temporary four-file Arrow migration preserves all values and split hash but changes manifest checksum and needs team-approved provenance before any production replacement. The targeted feature and integration tests now have 12 passes, including an added NaN and train-only imputer test. Post-investigation full suite 180 PASS / 10 FAIL, non-integration 179 PASS / 9 FAIL / 2 deselected. E4–E6 remains conditional; feature importance remains blocked on model handoff. `git diff --check` passed outside sandbox. See `TOAN_UPSTREAM_COMPATIBILITY_FEEDBACK.md` for owner actions.


## Final compatibility update

Post-fix update supersedes earlier partial status: upstream fixtures corrected, local split Arrow migration and provenance validated, actual train/validation integration smoke PASS, non-integration 189 passed/2 deselected, full suite 191 passed/0 skipped. `app.cli` data validation PASS; full CLI validate still needs missing model artifact. Independent feature work technically complete for review; model-based importance and cold-start prediction performance remain BLOCKED_BY_MODEL_HANDOFF. No stage/commit/push. See reports 09 and 10.

## Final GitHub review regression

Full suite: **197 passed, 0 failed, 0 skipped**, one pandas warning; non-integration: **195 passed, 2 deselected**. `tests/test_sprint2_trung.py`: 8 passed; migration tests: 2 passed; Final Demo tests: 79 passed. Behavioral validator and `pip check` PASS; split hash unchanged. These results are from the current Python 3.14 environment; cross-version execution has not been verified. The order and label checks were updated without changing feature values or behavioral formulas. The migration module stages conversions only; production installation, backups and rollback were separate operations. E4–E6 technical handoff is ready; feature importance and cold-start prediction performance await Tú's model/predictions.
