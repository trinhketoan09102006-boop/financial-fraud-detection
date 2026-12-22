# DP-02 Final Model M4/E8 - Integration and Pre-Approval Verification

**Status:** Historical pre-approval integration snapshot. Final Mode was subsequently activated under approved Protocol v1.0; current acceptance and Playwright results are in [DP02_FINAL_ACCEPTANCE_REPORT.md](DP02_FINAL_ACCEPTANCE_REPORT.md). No commit, push, or merge was performed.

**Protocol v1.0 update:** The fixed 200-ID manifest and label-free 19-feature input are prepared and hashed. The group later approved the protocol and the CLI Final Demo passed; see [DP02_FINAL_DEMO_PROTOCOL_V1_REPORT.md](DP02_FINAL_DEMO_PROTOCOL_V1_REPORT.md) and [DP02_FINAL_ACCEPTANCE_REPORT.md](DP02_FINAL_ACCEPTANCE_REPORT.md). The blocker list below records the earlier pre-approval state.

## 1. Handoff provenance

- Source: `M4_E8_Handoff.zip` (archive SHA-256 `5c28cb569d14790984ad7a736e0fa854e75b4f57c06efccb39fc85b5cac6621b`).
- The archive contains 11 files under `M4_E8/`, including `SHA256SUMS.txt`. All 10 listed payload checksums passed before copy and after copy.
- The target `artifacts/models/final/M4_E8/` did not exist before integration. Its 11 files were copied byte-for-byte from the archive. No existing artifact was overwritten.
- `M4.joblib` SHA-256: `fd70d15cb96605c0434bc17ea58d64fabe501d1419634d4a7503d83627fb7b4f`.
- `behavioral.yaml` SHA-256: `27a8e632174a1575223d6e1c72739a5138bbfbc1e626ec8383206d13325ef1f2`.
- `threshold.json` SHA-256: `1367eb7236207714e338ac11e2e132750d2f376d65ee75ef2198fe1a32f5fbf2`.
- Handoff identity: LightGBM, experiment E8 / ablation M4, `behavioral_v1`, oversampling, seed 42, 19 features, split hash `aabb7d14153b48bc353dc84d25b624cce1b74f321edb74edfc6138ba08faf5b8`.
- Threshold: `0.22420933871803603`, inclusive `score >= threshold`, selected on validation for target FPR 1%.

### Cross-checks against included and repository source records

- `model_metadata.json`, `threshold.json`, and `sources/M4.json` agree on E8, M4, model, feature set, strategy, seed, split hash, feature order and threshold.
- The repository's `results/evaluation/sparkov/ablation/lock.json` M4 entry agrees on the model SHA, E8, behavioral feature set, oversampling and threshold. The repository validation threshold record agrees as well.
- `sources/run_metadata.json` and the repository imbalance run metadata agree on the feature order, seed, split hash and model commit `6d81bc73d90f629d42d94d7991b01e52c2907d58`.
- `sources/lock.json` records evaluation lock commit `96097865d365a86d27b70d9ab022f470cab29a76`; this is distinct from the model commit above. Both commit objects exist in the local Git object database.
- Feature order (as handed off): `amt, hour, day_of_week, month, is_weekend, age_at_transaction, merchant_distance_km, txn_count_1h, txn_count_24h, txn_count_7d, hist_amt_mean, hist_amt_std, amt_ratio, txn_recency, is_new_merchant, is_new_category, hour_deviation, merchant, category`.
- The original source model path `artifacts/models/ablation/sparkov/M4.joblib` is absent in this checkout, so its file bytes could not be independently compared. The handoff model's hash matches the M4 SHA recorded in the source lock and metadata.
- Handoff metadata says `test_used_for_selection: false`; source lock records that a test evaluation occurred after lock. This integration did not read, select from, or score holdout/test rows. Threshold source is validation.

## 2. Environment and synthetic model check

Environment at verification: Python 3.13.7, pandas 2.2.3, NumPy 2.3.4, PyArrow 22.0.0, scikit-learn 1.8.0, LightGBM 4.7.0, imbalanced-learn 0.14.2, joblib 1.5.3. Handoff training metadata records Python 3.13.7, pandas 3.1.2, NumPy 2.5.5, PyArrow 26.0.1, scikit-learn 1.9.1, LightGBM 4.7.0, imbalanced-learn 0.14.2, joblib 1.6.0.

After verifying the model SHA, the model loaded as a scikit-learn Pipeline with 19 `feature_names_in_` in the exact handed-off order and classes `[0, 1]`. One synthetic row with all 19 columns was passed through the existing `predict_score()` inference function; inference returned one finite score. No threshold was changed and this was not used for model selection.

The load emitted scikit-learn `InconsistentVersionWarning` messages because the handoff uses 1.9.1 while this environment uses 1.8.0. The synthetic inference succeeded, but this is not a clean version match. For a reproducible final deployment/review environment, use the handoff-compatible scikit-learn version or obtain team approval for the current environment. No dependency was installed or changed for this check.

## 3. Configuration integration and lock separation

`configs/demo.yaml` now records the final model artifact, E8/M4 metadata, model/config/threshold hashes, split hash, feature lists and exact feature order from `demo_final.example.yaml`. The Development E3 section retains its prior model path, checksum, threshold path, nine-feature definition, sample files, strategy and threshold.

The following protocol values remain intentionally incomplete:

```yaml
lock_status: pending
input_path: null
sample_manifest_path: null
sample_manifest_sha256: null
sample_split: test
final_test_protocol_approved: false
```

The research model lock in the handoff says the model and validation threshold are locked. It does not approve this repository's Final Demo protocol. The app-level Final Demo lock remains pending and was not bypassed.

## 4. Final Demo protocol contract and proposal

The current `validate_final()` contract requires:

- `input_path`: repository-relative CSV or Parquet source with `trans_num`, `amt`, and all 19 configured features. Behavioral features must already be produced by the approved past-only behavioral pipeline. The validator reads only the configured inference columns.
- `sample_manifest_path`: repository-relative CSV with unique, non-null `trans_num` and `split` columns. Every row must say `test`; the file cannot include target labels or prediction outputs. Every ID must belong to the canonical split manifest's test partition and resolve to a row in `input_path`.
- `sample_manifest_sha256`: exact SHA-256 of the final frozen manifest bytes, recorded only after the manifest is finalized.
- `sample_split`: exactly `test`. The handoff example sets this value, but it does not supply an input file, manifest or manifest hash.
- The current canonical split hash, locked model and threshold metadata, and explicit group approval (`final_test_protocol_approved: true`) are separately required before validation can pass.

**Proposed protocol for review:** have the data/evaluation owners agree the fixed sample size and owner, then create a versioned manifest from the canonical test partition by a deterministic rule based only on transaction IDs (never labels, model scores or decisions). Keep the input source as the canonical test feature table containing past-only `behavioral_v1` values; keep the manifest to `trans_num,split` only. Record its SHA-256 and approve the exact pair of paths/hash. Do not make or inspect this manifest for this pre-approval task. The owners should confirm whether the test partition is approved for the final presentation and whether any row-level values may be displayed.

Recommended owner: Khoa/evaluation to confirm test-use/display protocol; Toan/data to bind the canonical feature input and manifest paths/hash; Tu/model to confirm the artifact/version handoff. Final config should be set to `locked` and `final_test_protocol_approved: true` only after this review is recorded.

## 5. Streamlit compatibility review

The app's routing and rendering were inspected without unlocking Final Mode:

| Page/workflow | M4/E8 schema assessment | Pre-approval runtime status |
|---|---|---|
| Overview | Uses generic prediction columns and can display a validated final sample. | Blocked until the approved manifest/input exists. |
| Transaction Analysis | Existing-transaction detail rendering iterates `info.features`; mobile feature view is generic. Final mode disables manual input. | Not run under M4/E8 because Final Mode is locked. |
| Batch Detection | Current Final route explicitly rejects batch upload; batch helper takes the Development bundle. | Development-only, intentionally unavailable for final model. |
| Demo Scenarios | Current Final route explicitly rejects synthetic scenarios; scenario config remains E3. | Development-only; no synthetic behavioral values were invented. |
| Model Information | Model card is driven by model metadata and feature order and can represent 19 features. | Hidden behind the Final lock until approved. |

Manual entry cannot produce trustworthy historical behavioral features on its own, so it must remain disabled for M4/E8 unless a separately reviewed, valid history-backed input contract is designed. Batch Detection and Demo Scenarios are explicitly development-only in current code. This task did not change UI source or try to route E3 scenarios through M4/E8. The generic model was checked directly on a synthetic 19-column row as described above; that verifies model inference/schema, not the locked Final UI flow.

## 6. Verification results

- `python -m app.cli status`: Development configured; Final not ready. Missing fields reported: `input_path`, `sample_manifest_path`, `sample_manifest_sha256`, group protocol approval and `lock_status=locked`. No final artifact file is missing.
- `python -m app.cli validate`: PASS for data contract, behavioral artifact checks, Development E3 model/threshold contract and 20 development samples. Split hash reported as the locked hash.
- `python -m app.cli demo --config configs/demo.yaml`: PASS, 20/20 Development E3 predictions, `execution_status=PASS`, score semantics remained "model score; not calibrated probability".
- Full regression: `python -m pytest -q -p no:cacheprovider --basetemp <unique OS temp dir>` - **284 passed, 0 failed, 0 skipped; 5 subtests passed; 6 warnings; exit code 0**.
- `git diff --check`: PASS.
- Final Mode remains blocked by the app gate (`lock_status=pending`, approval false). No final inference over canonical test rows was attempted.

The six warnings are the existing AnyIO deprecation, pytest cache configuration warning with cacheprovider disabled, and four pandas `FutureWarning` instances. No telemetry/dependency warnings were changed.

## 7. Files changed in this integration

- `artifacts/models/final/M4_E8/M4.joblib`
- `artifacts/models/final/M4_E8/model_metadata.json`
- `artifacts/models/final/M4_E8/behavioral.yaml`
- `artifacts/models/final/M4_E8/imbalance.yaml`
- `artifacts/models/final/M4_E8/threshold.json`
- `artifacts/models/final/M4_E8/demo_final.example.yaml`
- `artifacts/models/final/M4_E8/DOC_TRUOC.txt`
- `artifacts/models/final/M4_E8/SHA256SUMS.txt`
- `artifacts/models/final/M4_E8/sources/run_metadata.json`
- `artifacts/models/final/M4_E8/sources/lock.json`
- `artifacts/models/final/M4_E8/sources/M4.json`
- `configs/demo.yaml` - populated the final handoff fields while preserving Development E3 and keeping protocol inputs null and approval false.
- `docs/sprint2/DP02_FINAL_MODEL_INTEGRATION_REPORT.md` - this provenance, protocol and verification report.

No model was trained, no artifact was overwritten, no threshold/feature definition/pipeline changed, and no holdout/test rows were used in this integration. No source code, dependencies, commit, push or merge was changed/performed by this integration.

## 8. Git tracking note

The repository currently ignores `/artifacts/*` (see `.gitignore:242`), so the copied M4/E8 bundle does not appear in `git status`. `.gitattributes` has no M4/joblib LFS rule (`filter: unspecified`); only raw CSV is LFS-tracked. I left both tracking policies unchanged. Before a future PR, the team must decide whether to add a narrow ignore exception and commit this 222 KB model/source bundle, or distribute it through an approved external artifact handoff. A config-only commit would otherwise point to a missing model for other checkouts.

## 9. Review blockers before Final Demo

1. Approve the final demo sample protocol, owner and display boundary.
2. Receive/create the fixed manifest and approved input path under the agreed policy; bind the exact manifest SHA-256.
3. Record group approval, then separately change the app-level lock fields.
4. Resolve or explicitly accept the scikit-learn 1.8.0 vs 1.9.1 environment mismatch and rerun model/version validation in the approved environment.
5. Only then run `python -m app.cli validate --mode final`, followed by the approved final demo. Until then, Final remains locked.
