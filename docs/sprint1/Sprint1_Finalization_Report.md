# Sprint 1 Finalization and Hardening Report

Date: 2026-12-04
Repository: `financial-fraud-detection`
Branch: `toan`
HEAD: `6896b1b72ac8197ab40b58c1ef2f4f6e5e7ec955`

## 1. Executive summary

Local Sprint 1 hardening completed the behavioral feature artifact recovery, reconstructed the three baseline models and validation predictions, fixed the feature-list handoff needed for an original-plus-behavioral model, added a synthetic integration smoke test, refreshed the README and dependency snapshot, and updated the Sprint 1 summary. The primary environment passed the complete current suite: **94 passed, 0 failed, 0 skipped**. `pip check`, `compileall`, and `git diff --check` also passed.

The repository is **PARTIALLY READY FOR SPRINT 2**. Remote freshness and GitHub LFS availability remain unverified because the prior GitHub connection attempt failed; this task did not retry it. Team approval is still needed for raw-data Git/LFS tracking and existing row-level prediction files. A fresh dependency installation could not complete because network access to the package index was denied. No commit, push, merge, stage, branch change, reset, clean, or history rewrite was performed.

## 2. Starting state and preservation

- Working branch and HEAD are unchanged: `toan` at `6896b1b72ac8197ab40b58c1ef2f4f6e5e7ec955`.
- HEAD equals the cached `origin/main`; the cached `origin/toan` is 15 commits ahead. These are local refs only, not proof of current GitHub state.
- GitHub `git ls-remote` had already failed with a connection error to `github.com:443`. No retry or fetch was made.
- Existing untracked Arrow cross-version evidence in `docs/sprint1_completion/` was preserved. The current `docs/sprint1/` summary and this report are untracked deliverables.
- Git index is empty; no files are staged. `git lfs status` reports no staged or push objects.
- Raw CSV files remain present and LFS-tracked. Their SHA-256 values still match the project manifest:
  - `data/raw/fraudTrain.csv`: `fd7139200dbfcbed0b6742bbe05a4f1abce532c4fef20918228a651647a3e75d`
  - `data/raw/fraudTest.csv`: `12d553ab19440c752d2531ee1af44bb64f12cc3d3839f1649f19e81c230545f0`

## 3. F01-F12 remediation log

| ID | Issue and action | Evidence / touched paths | Status |
|---|---|---|---|
| F01 | Remote URL and cached refs were reviewed. GitHub access had failed in the preceding check; no network retry was made. | `origin` points at the expected repository; cached refs only | BLOCKED: remote freshness cannot be established offline |
| F02 | Reviewed LFS and ignore policy. Raw files remain LFS tracked; no untracking, history change, or LFS object deletion. Proposed external raw-data procedure is in section 12. | `.gitattributes`, `.gitignore`, `git lfs status`, manifest checksums | PENDING TEAM APPROVAL |
| F03 | Regenerated missing behavioral Parquets from verified normalized/split inputs and ran the validator. | `data/features/behavioral_v1/{train,validation,test}.parquet`, `metadata.json`; `src/features/validate_behavioral.py` | VERIFIED locally |
| F04 | Reconstructed LR, RF, and LightGBM fitted pipelines and validation predictions into local output locations. Historical metric files were not overwritten; test rows were not scored. | `artifacts/models/{lr,rf,lgbm}.joblib`; `data/processed/.sprint1_finalization/baseline/` | VERIFIED locally |
| F05 | Validation AP was compared to historical baseline values; all three deltas are zero. No holdout metric was computed. | Run metadata and predictions under ignored `.sprint1_finalization` output | VERIFIED locally |
| F06 | Removed unused `polars` dependency and generated a pinned 112-package environment snapshot for Windows/Python 3.13.7. | `requirements.txt`, `requirements-lock-py313-windows.txt` | PARTIAL: clean install could not reach package index |
| F07 | Added optional explicit numeric/categorical feature lists to model preprocessing and training, with validation of duplicates, overlap, and excluded fields. Baseline default behavior is retained. | `src/models/preprocessing.py`, `src/models/train.py`, `tests/test_models.py` | VERIFIED by regression tests |
| F08 | Added synthetic end-to-end smoke coverage from Arrow contract through feature join, model fit/predict, validation evaluation/threshold, and model/threshold serialization. Mock test split is not scored. | `tests/test_sprint1_integration_smoke.py` | VERIFIED |
| F09 | Rewrote project setup, module, data, validation, and reproducibility guidance. | `README.md` | COMPLETED |
| F10 | Created an isolated clean venv. Dependency installation was denied by socket/network policy. Python 3.11.9 subset tests passed, but full-suite collection lacks ML dependencies. | Ignored `data/processed/.sprint1_finalization/clean_env/`; Python 3.11.9 compatibility environment | PARTIAL / NOT VERIFIED as a clean install |
| F11 | Reviewed tracked files, raw files, model artifacts, and row-level predictions. Added ignore patterns for new local feature output and future prediction exports; existing tracked files were not untracked. | `.gitignore`; three existing validation prediction CSVs in `results/imbalance/sparkov/` | PARTIAL: sharing policy for existing row-level outputs needs review |
| F12 | Updated current readiness and artifact facts while retaining the initial audit as historical evidence. | `docs/sprint1/Sprint1_Summary.md` | COMPLETED |

**Counts:** 7 items fixed/completed/verified locally (F03-F05, F07-F09, F12); 5 items remain blocked, partial, or approval-dependent (F01-F02, F06, F10-F11). These counts describe the task items, not formal team acceptance.

## 4. Data integrity and split contract

- Raw checksums are listed above and remain unchanged.
- Canonical timestamp remains `trans_date_trans_time`; `unix_time` is excluded because it is offset by seven years.
- Normalized dataset: 1,852,394 rows, 25 columns. Arrow string and nanosecond timestamp contract were checked against local Parquet metadata.
- Split counts: train 1,037,340; validation 259,335; test 555,719.
- Split/manifest hash: `aabb7d14153b48bc353dc84d25b624cce1b74f321edb74edfc6138ba08faf5b8`.
- The manifest contains 1,852,394 unique transaction IDs. Each split has unique non-null `trans_num`; splits are mutually exclusive, and chronological ordering was checked.
- No raw record, identifier value, or raw CSV content is included in this report.

## 5. Behavioral artifacts

Generated files are local and ignored by Git:

| Path | Rows | SHA-256 |
|---|---:|---|
| `data/features/behavioral_v1/train.parquet` | 1,037,340 | `307f033554ad6b3cb4121a0cc4c1358400b09e3db82e4a53eb565a3c5d3feb7e` |
| `data/features/behavioral_v1/validation.parquet` | 259,335 | `799fb9679807d3ab7d73d5b8aba8e54957f110beae88527c627225124d3cd93b` |
| `data/features/behavioral_v1/test.parquet` | 555,719 | `6aa26fa55e384900568773bc43bd8b753479b12c80d250d39ad87627a715b5a5` |

The metadata records input and output hashes, split hash, feature order, environment, and runtime (47.18 seconds). Each file has one Arrow string key plus ten behavioral features; the validator passed counts, schema, hashes, and feature invariants. Peak working set was approximately 727 MB. The split hash did not change.

## 6. Baseline model artifacts and predictions

Three fitted sklearn pipelines were regenerated from the existing split using `baseline_v1`, seed 42, and the baseline feature set. Model files are local and ignored. Validation predictions and run metadata are under `data/processed/.sprint1_finalization/baseline/`. Historical metrics were not overwritten, and test rows were not used.

| Model | Validation AP | Historical delta | Model SHA-256 | Prediction SHA-256 |
|---|---:|---:|---|---|
| LR | 0.2407878326808979 | 0.0 | `a8df5a792a85058f1fd240d0a203e9ce3212f8aa6f1930176b8446e8abf132a5` | `6119bf9ddf1c7144ef0e35970d3f8a19c9fe8b2f4115b9922e7ef58e3d971545` |
| RF | 0.8555688199277752 | 0.0 | `bad4071ffc205107a89696ec4a3216e4576e1730476055edf6ce1766238adf03` | `611bb5c4703fc63ad7781f2a3504508caa8062cf095c348f4622719b0c679a61` |
| LightGBM | 0.8801871236611934 | 0.0 | `5dc46daeb1e447182ac8926322677dad4d2a05029c05314ee37a7dc04179ffbf` | `dede2d55b2261f7d60ac91f2059674455fe9dcc6e2a406283c3114aac69265c4` |

Each validation prediction file has 259,335 rows and unique IDs. Reloaded model predictions match saved scores. Prediction rows identify the validation split; no test evaluation was performed.

## 7. Dependency and environment results

- Main verification environment: Windows, Python 3.13.7, pandas 2.2.3, PyArrow 22.0.0.
- Snapshot: `requirements-lock-py313-windows.txt`, 112 pinned packages, generated from the used dependency closure. It is platform/Python-specific and not a portable lock.
- Removed `polars` from `requirements.txt` because project source and notebooks do not use it.
- `pip check`: PASS, no broken requirements.
- Isolated clean venv creation: PASS. Installing the snapshot was blocked by socket permission `WinError 10013`; clean installation is therefore not verified. The partial venv is ignored and remains local.
- Python 3.11.9 / pandas 3.1.1 / PyArrow 26.0.1: 27 data/behavioral tests passed. The full suite could not collect because that environment lacks scikit-learn, SciPy, and joblib. This is not a full-suite pass on Python 3.11.

## 8. Integration and module handoff

The new synthetic smoke test makes a deterministic 300-row fixture, round-trips it through the Arrow contract, joins behavioral features one-to-one, assembles original plus behavioral columns, fits LR on mock train, evaluates/selects a threshold on mock validation, and saves/loads model and threshold. It checks unique IDs and bounded finite scores. It does not score the mock test split and does not claim research performance.

The model preprocessing interface now accepts explicit numeric/categorical feature lists. `train()` forwards those lists from config, allowing a downstream experiment to supply the original-plus-behavioral feature union while preserving the existing baseline defaults. Tests reject duplicate, overlapping, incomplete, or excluded identifier fields.

## 9. Files changed or created

Tracked-file modifications:

- `.gitignore`
- `README.md`
- `requirements.txt`
- `src/models/preprocessing.py`
- `src/models/train.py`
- `tests/test_models.py`

New deliverables:

- `requirements-lock-py313-windows.txt`
- `tests/test_sprint1_integration_smoke.py`
- `docs/sprint1/Sprint1_Summary.md`
- `docs/sprint1/Sprint1_Finalization_Report.md`
- Preserved Arrow cross-version logs and metadata under `docs/sprint1_completion/`.

Local ignored artifacts include the behavioral Parquets, three model joblib files, baseline validation predictions and metadata, plus the isolated environment. No raw/processed/split dataset, model binary, or temporary environment is staged or committed; no files were staged at all.

## 10. Verification log

| Command / check | Result |
|---|---|
| `python -m pip check` | PASS: no broken requirements |
| `python -m compileall -q src tests` | PASS |
| `python -m pytest -q -rs` on main Python 3.13.7 env | **94 passed, 0 failed, 0 skipped**, 25.88 seconds; one third-party AnyIO deprecation warning |
| Targeted model and integration tests | 15 passed, one third-party AnyIO deprecation warning |
| Python 3.11.9 data/behavioral subset | 27 passed; separate from the full-suite result |
| Behavioral artifact validator | PASS |
| Behavioral schema/count/hash/invariant checks | PASS |
| Baseline prediction/model reload parity | PASS |
| `git diff --check` | PASS; Git printed a non-blocking LF-to-CRLF advisory for README |
| Git/LFS staged state | PASS: no staged files or LFS objects to commit/push |

Known incomplete checks: clean dependency install, current GitHub remote state, remote LFS object availability, group approval of tracking/prediction policy, clean-machine artifact handoff, notebook execution, and any holdout evaluation.

## 11. Sprint 1 closure checklist

- [x] Local data checksum, schema, split, chronology, and ID integrity checked.
- [x] Behavioral feature Parquets regenerated and validated locally.
- [x] Three baseline models and validation predictions regenerated; historical validation AP reproduced; no holdout use.
- [x] Module feature-list handoff regression covered; synthetic end-to-end smoke passes.
- [x] Full local test suite and static checks pass on the main environment.
- [x] README and Sprint 1 summary reflect current local artifacts and status.
- [ ] Raw Git/LFS policy and remote freshness approved/verified.
- [ ] Clean dependency installation and cross-machine artifact handoff verified.
- [ ] Sharing policy approved for existing row-level prediction CSVs.
- [ ] Holdout test protocol approved and run only after model/threshold freeze.
- [ ] Offline demo and formal team acceptance.

## 12. Remaining work and recommended raw-data policy

**Technical/external blockers:** GitHub remote and server-side LFS objects were not reachable in the last attempt; remote freshness is unknown. The clean install was blocked by local network/socket policy. Generated Parquet/model artifacts are ignored and need a team-approved artifact channel or reproducible regeneration on the consumer machine.

**Team decisions:** Decide whether raw CSVs should remain LFS-tracked or move outside Git. If approved to untrack later, first create and verify an independent local backup, record the authoritative source/release and both SHA-256 values in the manifest, then use a reviewed index-only untracking change that leaves the working files in place. Do not delete existing LFS objects or rewrite history as part of that cleanup. A fresh clone will not contain external raw files; each member must obtain them through the approved source and verify both hashes before running the pipeline. The repository owner must approve any tracking or history change.

Existing `results/imbalance/sparkov/*_predictions.csv` files are tracked per-transaction validation outputs. Their rows were checked for expected schema, row count, unique IDs, model/split fields, and bounded scores without printing IDs. Access and sharing policy should be decided before widening repository access. New prediction exports are ignored; that does not untrack existing files.

Sprint 2 experiment sequence, model/strategy selection, ablations, and final holdout evaluation remain deferred until the data/artifact handoff is agreed and the selection protocol is approved. Sparkov is simulated data and does not establish real-world fraud detection performance.

## 13. Conclusion

The Sprint 1 implementation is **PARTIALLY READY FOR SPRINT 2** on this machine. The code integration and local artifacts have concrete passing evidence, including a 94-test full suite and validation-only baseline parity. Readiness is not complete across machines or remote Git: LFS/data policy approval, clean installation, artifact distribution, and row-level output policy remain open. The team has not formally accepted Sprint 1. No commit or remote action was taken.
