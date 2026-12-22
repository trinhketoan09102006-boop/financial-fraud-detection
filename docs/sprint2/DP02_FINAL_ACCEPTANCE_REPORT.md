# DP-02 Final Demo Acceptance Report — M4/E8

**Date:** 2026-12-22  
**Status:** Final CLI and browser acceptance PASS; global full regression PASS; targeted `.venv-final` tests PASS. Full-suite collection in `.venv-final` is blocked by missing `matplotlib`. The earlier mode-switch issue was a Playwright readiness-marker mistake and did not reproduce with correct waits. No commit, push, or merge was performed.

## Approval and locked protocol

Toàn confirmed that the group approved Final Demo Protocol v1.0, including the previously reviewed display scope. This records the user's confirmation in this conversation; no separate signed approval artifact was supplied. `configs/demo.yaml` now has `lock_status: locked` and `final_test_protocol_approved: true`.

The previously frozen sample and protocol remain unchanged: 200 IDs chosen from canonical test by ascending SHA-256 of UTF-8 `trans_num`; no labels or prediction values used for selection; 19 existing past-only `behavioral_v1` features; split hash `aabb7d14153b48bc353dc84d25b624cce1b74f321edb74edfc6138ba08faf5b8`; threshold `0.22420933871803603`.

## Preflight checks

| Item | Expected / verified SHA-256 | Result |
|---|---|---|
| M4/E8 model `artifacts/models/final/M4_E8/M4.joblib` | `fd70d15cb96605c0434bc17ea58d64fabe501d1419634d4a7503d83627fb7b4f` | PASS |
| Threshold file | `1367eb7236207714e338ac11e2e132750d2f376d65ee75ef2198fe1a32f5fbf2` | PASS |
| 200-row fixed manifest | `110a454b72b53ebacbf0ccc7e0c4e51a9250cac07e81602a0276e33fa74bd089` | PASS; 200 unique IDs, all test split |
| Final input Parquet | `76ac0961d19f8c76ca3db7f6befaacfac4a637ba2d33ecdc4286a0ecdcedb66a` | PASS; 200 rows, exactly trans_num + 19 configured features |

The model loaded in `.venv-final` and scored a synthetic 19-feature row before final inference. M4/E8 emitted zero `InconsistentVersionWarning` warnings there. No model, threshold, feature order, manifest, or input data was changed in this acceptance run.

## Runtime environment

The accepted commands used `.venv-final` (Python 3.13.7): pandas 3.1.2, PyArrow 26.0.1, scikit-learn 1.9.1, LightGBM 4.7.0, imbalanced-learn 0.14.2 and Streamlit 1.68.0. `pip check` reported no broken requirements.

The previous report mixed up which model caused the version warnings. Direct loads now establish the exact source:

- Development E3 was serialized with scikit-learn 1.8.0. Under global Python/scikit-learn 1.8.0 it emits 0 `InconsistentVersionWarning`; under `.venv-final`/scikit-learn 1.9.1 it emits 15 warnings from version 1.8.0.
- Final M4/E8 was serialized with scikit-learn 1.9.1. Under global Python/scikit-learn 1.8.0 it emits 15 warnings from version 1.9.1; under `.venv-final`/scikit-learn 1.9.1 it emits 0.

Therefore, the 15 sklearn warnings in the global full regression run came from loading M4/E8 in the Final `AppTest`, not from Development E3. The runtime stays unchanged; use `.venv-final` for the final application.

## CLI final execution

Command sequence:

```powershell
.venv-final\Scripts\python.exe -m app.cli validate --mode final
.venv-final\Scripts\python.exe -m app.cli demo --config configs/demo.yaml --mode final
```

Final validator: **PASS** (`data_contract`, behavioral checksums, and final model contract passed). Final demo: **PASS**, run `20261222T030444Z-178f0749`.

- Model: `lgbm`, M4/E8 handoff
- Feature set: `behavioral_v1`; configured feature count: 19
- Threshold rule/value: `score >= 0.22420933871803603`
- Input/output: 200/200
- Aggregate decisions: 0 ALERT, 200 NO ALERT
- Split hash: `aabb7d14153b48bc353dc84d25b624cce1b74f321edb74edfc6138ba08faf5b8`
- `execution_status`: `PASS`

The report intentionally excludes transaction-level IDs and score rows. The run output is in the local ignored `results/sprint2/final/` directory.

### Defect found and fixed during acceptance

The first Final CLI demo attempt failed with a duplicate `amt` column request. `validate_final()` requested `amt` explicitly and also included it in the configured feature list; the Parquet reader then received duplicate names. `app/offline_demo.py` now de-duplicates requested columns while preserving their first-seen order. A regression test constructs Parquet input and checks the fixed-manifest inference path. No feature or score calculation changed.

## Streamlit / Playwright

The live dashboard at `http://localhost:8501` was exercised with Google Chrome through Playwright. The earlier reported mode-switch issue did not reproduce once the test waited for the current page's completed source marker. Its cause was in the test harness:

1. A prior wait searched for the substring `FINAL MODE`, which also appears in `DEVELOPMENT MODE - NOT FINAL MODEL`, so the wait returned before Streamlit finished rerunning.
2. A later wait looked for the Overview source label while the selected page was Model Information, where that label is not rendered.
3. Streamlit dataframes render through a canvas; searching only `body.innerText` cannot verify their cells. Model fields were checked through Technical Details and the expanded feature-group controls instead.

In one browser session, the mode sequence **Development -> Final -> Development -> Final** passed. Development returned `baseline_v1` and 20 synthetic samples. Final returned the approved manifest source and 200 samples; it never fell back to E3.

| E2E check | Observed | Status |
|---|---|---|
| Final Overview | 200 transactions; `lgbm`, `behavioral_v1`, `oversampling`, threshold `0.22420934`, fixed approved manifest source | PASS |
| Final Transaction Analysis | Manual input absent. The 19 model features are available through the feature view. First displayed transaction score `0.00414696211102` and threshold `0.224209338718` match the first row in CLI output `20261222T030444Z-178f0749`; decision `NO ALERT` | PASS |
| Final Model Information | Expanded feature groups expose all 19 configured names; Technical Details show M4/E8 model path, `lgbm`, `behavioral_v1`, oversampling, threshold and hashes | PASS |
| Final Batch Detection | Explicit final-only restriction appears; no file upload control | PASS |
| Final Demo Scenarios | Explicit final-only restriction appears; no synthetic scenario card/control | PASS |
| Development -> Final switching | Both transitions passed in the same browser session; Development remained E3 and Final remained M4/E8 | PASS |
| Final responsive pages at 390x844 | Overview, Transaction Analysis and Model Information had document/body width 390px; no horizontal page overflow | PASS |
| Browser runtime | No Playwright `pageerror` | PASS |
| Console telemetry | Streamlit metrics-config timeout and metrics deactivation messages remain; no dashboard inference error observed | PARTIAL (known telemetry warning) |

The CLI Final run used the same 200-row manifest and input and reported 200/200, 0 ALERT, 200 NO ALERT. UI/CLI first-row score and threshold matched exactly at displayed precision. No sample or threshold was changed.

### Development verification

The approved Development sample Overview rendered 20 rows; the live mode sequence returned to Development with E3 before switching back to Final. In a browser served from `.venv-final`, all seven manual numeric fields accepted valid zero values, a score rendered, and a later blank submit showed the required-field error and removed the prior score. The existing DP-02 E2E report records its earlier manual 33-case Development run as 33 PASS; no runnable source script for that historical 33-case run is present, so all 33 manual browser actions were not replayed in this review.

## Full regression

Command:

```powershell
python -m pytest -q -p no:cacheprovider --basetemp <unique directory under %TEMP%>
```

Result: **285 passed, 0 failed, 0 skipped; 5 subtests passed; 18 warnings; 51.58 seconds**. Warnings included existing AnyIO/pytest configuration messages, pandas FutureWarnings, and 15 `InconsistentVersionWarning` entries caused by the global scikit-learn 1.8.0 process loading M4/E8 objects serialized by scikit-learn 1.9.1. This does not indicate an E3 warning in that global environment; see direct load evidence under Runtime environment.

The two DP-02 test modules also passed in `.venv-final`: **92 passed** (163 warnings; including repeated E3 scikit-learn 1.8.0 -> 1.9.1 compatibility warnings and the repo's unknown `cache_dir` pytest option). A full `.venv-final` test collection is **BLOCKED** because `matplotlib`, although declared in `requirements.txt`, is missing from that environment. Three test modules could not import it. Installing `matplotlib==3.10.7` was attempted in the isolated venv but package-index access failed with Windows `WinError 10013`; no package was installed and the global environment was untouched.

The only test expectation change in this review was to make `test_manual_transaction_form_scores_without_stale_result` submit after changing values. Streamlit 1.68 `st.form` does not send edited values to Python until its submit button is clicked; the previous assertion expected a rerun before submit. The revised test covers a valid resubmission and then a blank submit, which must remove the old score. Live `.venv-final` browser verification confirmed the same invalid-submit behavior. No application source changed.

## Files in the Final acceptance change set

- `configs/demo.yaml` — records the approved, locked Final protocol.
- `app/offline_demo.py` — fixes duplicate column requests for Parquet input.
- `tests/test_sprint2_offline_demo.py` — regression for fixed-manifest Parquet input.
- `tests/test_streamlit_dashboard.py` — updates the stale pending-lock assertion to assert active approved Final Overview metrics.
- `app/streamlit_app.py` — Model Card now says model hash is checked against the active config/metadata, rather than incorrectly saying development config only.
- `docs/sprint2/DP02_FINAL_DEMO_PROTOCOL_V1_REPORT.md` — appends group-confirmation and activation checks.
- `docs/sprint2/DP02_FINAL_ACCEPTANCE_REPORT.md` — this report.

This review added documentation corrections to `README.md`, `DP02_FINAL_ENVIRONMENT_REPORT.md`, `DP02_FINAL_MODEL_INTEGRATION_REPORT.md`, and this report, plus the test-only `tests/test_streamlit_dashboard.py` form-submit correction described above. No application source, model, threshold, feature-order, manifest, input or config changes were made during the retest. Other earlier local DP-02 changes remain uncommitted; generated model/input/output artifacts remain ignored and were not staged.

## Full diff review and proposed commit scope

The working tree contains this task's changes plus earlier local DP-02 work. No files were staged. `git diff --check` passes. Model, threshold, input Parquet, generated prediction outputs and `.venv-final` remain ignored/untracked and were not added to Git.

| Review area | Recommendation |
|---|---|
| DP-02 implementation/config/tests | Candidate: `.gitignore`, `README.md`, `.streamlit/config.toml`, `app/cli.py`, `app/offline_demo.py`, `app/streamlit_app.py`, `app/streamlit_helpers.py`, `configs/demo.yaml`, `configs/demo_scenarios.yaml`, `requirements.txt`, `requirements-demo-e3.txt`, `requirements-demo-final.txt`, `tests/test_sprint2_offline_demo.py`, `tests/test_streamlit_dashboard.py`. |
| Current reports and handoff | Candidate: `docs/sprint2/DP02_ARTIFACT_HANDOFF.md`, `DP02_FINAL_DEMO_PROTOCOL_V1_REPORT.md`, `DP02_FINAL_ENVIRONMENT_REPORT.md`, `DP02_FINAL_MODEL_INTEGRATION_REPORT.md`, and this acceptance report. Historical snapshots are labelled as such. |
| Mock scenario manifest | `data/samples/mock_scenario_manifest.csv` contains only synthetic IDs and three development scenario labels; candidate for the PR because the checked-in scenario config references it. |
| Test IDs and payloads | Exclude `data/samples/final_demo_protocol_v1_manifest.csv`, all model bundles, the 200-row Final input Parquet, generated outputs, raw/processed/split/behavioral data and all venvs. The final manifest is hash-pinned in config and must be restored from controlled storage. |
| Historical/stale documents | Exclude `docs/sprint2/DP02_E2E_TEST_REPORT.md` from this PR until its stale evidence links/results are converted into an archive-safe report. Its historic 33-case result is summarized here. Also exclude `CHATGPT_HANDOFF_CONTEXT.md`, `DP02_HANDOFF_READINESS.md`, and `docs/final/Toan_Data_Pipeline_Audit.md` (Sprint 1 scope). |
| Browser evidence | Exclude all screenshots and `e2e_*.json`; these are local historical evidence, include synthetic row values, and include a pre-approval lock view. Narrow ignore rules now prevent accidental staging. |
| Artifact placeholder | `artifacts/.gitkeep` is restored; no deletion is proposed. |
| Dependency reproducibility | Direct dependency pins are separate. Another-machine installs and full `.venv-final` suite collection remain unverified; package-index access prevented the missing plotting dependency install during this session. |

### M4/E8 and final-input handoff policy

Keep the verified model bundle out of Git by default. `/artifacts/*` and `*.joblib` are ignored, and the current M4 file is 222,383 bytes. Publish a versioned, access-controlled artifact bundle through the team's approved immutable release/storage channel, with `M4.joblib`, model metadata, `behavioral.yaml`, threshold, `SHA256SUMS.txt`, environment versions, and a bundle checksum. If the group later chooses Git tracking, use only path-specific exceptions for `artifacts/models/final/M4_E8/`; never add a broad `*.joblib` rule or commit other models implicitly.

The 30,221-byte `input.parquet` is also ignored under processed data. Hand it off only as the exact 200-row Protocol v1.0 input through the same approved access-controlled channel. Include its SHA-256 and schema (`trans_num` plus the 19 ordered features), but no labels or full test partition. Keep the approved two-column manifest versioned only if the group accepts sharing its 200 synthetic Sparkov IDs. A receiving member should verify all hashes, create `.venv-final` from the pinned environment, run `validate --mode final`, run the final CLI demo, then launch Streamlit; no reselection or rebuilding of behavioral values is part of handoff.

## Review conclusion

**APPROVE** for DP-02 Final Demo acceptance: protocol and hash checks pass, CLI scores the fixed 200 rows, corrected Playwright checks pass in both modes, lock-gated pages behave as designed, and full regression passes. This approval is for code review only. No commit, push or merge was performed. The global full regression and `.venv-final` targeted DP-02 tests pass; `.venv-final` full-suite collection remains blocked because `matplotlib` was unavailable in the restricted environment. Remaining PR decisions are whether the protected manifest may be shared, which historical documents to retain, and whether to add a transitive dependency lock after package-index access is available.

## PR preparation update

For PR preparation, `artifacts/.gitkeep` was restored because there was no functional reason to remove the empty directory marker. `requirements-demo-e3.txt` and `requirements-demo-final.txt` pin separate direct dependencies for E3 and M4/E8; they are not transitive lock files, and clean install on another machine remains unverified. `DP02_ARTIFACT_HANDOFF.md` records protected restore paths and expected SHA-256 values. `.gitignore` now excludes the fixed Final manifest because it contains the 200 test transaction IDs. The model bundle, final input Parquet, manifest, screenshots, browser evidence JSON, prediction outputs, and virtual environments are excluded from the proposed Git change set.

The existing `.venv-final` full-suite collection was blocked before `matplotlib` could be installed; package-index access failed. The historical 33 Development browser cases are recorded as 33/33 in the dated E2E report but were not all replayed during final acceptance. No new full-suite or all-33-case rerun was performed for this PR-preparation update; the previously recorded results above remain unchanged.
