# DP-02 Final Demo Protocol v1.0 - M4/E8

**Status:** Protocol v1.0 approved by user confirmation and activated; the final CLI run is recorded in the acceptance update below. The initial sections below document the protocol preparation state before approval.

## Frozen selection rule

Use the canonical test partition and compute `SHA-256(trans_num.encode("utf-8"))` for every test ID. Sort ascending by the hexadecimal digest and take the first 200 IDs. A transaction ID lexical fallback is defined only for the theoretical event of a digest tie. The selection script read only `trans_num` from the canonical test partition; it did not read `is_fraud`, another label, or prediction values. It did not call the model. No post-selection change was made based on features, score, or decision.

Canonical split manifest recomputed to `aabb7d14153b48bc353dc84d25b624cce1b74f321edb74edfc6138ba08faf5b8`. The canonical test partition contained 555,719 rows. The 200 selected IDs are unique, all have `split=test` in the canonical manifest, and all exist in the behavioral test input.

## Files and checksums

| Role | Repository path | SHA-256 | Rows/schema |
|---|---|---|---|
| Fixed manifest | `data/samples/final_demo_protocol_v1_manifest.csv` | `110a454b72b53ebacbf0ccc7e0c4e51a9250cac07e81602a0276e33fa74bd089` | 200 rows; exactly `trans_num,split`; all split values `test` |
| Final inference input | `data/processed/final_demo_protocol_v1/input.parquet` | `76ac0961d19f8c76ca3db7f6befaacfac4a637ba2d33ecdc4286a0ecdcedb66a` | 200 rows; `trans_num` plus exactly the 19 configured features |

Input was assembled after selection by joining only the nine existing baseline feature columns from `data/splits/test.parquet` with the ten existing `behavioral_v1` columns from `data/features/behavioral_v1/test.parquet`. Both joins were one-to-one on selected `trans_num`. The output contains no target, label, score, prediction, or other sidecar column. No behavioral value was synthesized. The existing `behavioral_v1` artifacts and metadata identify the past-only feature pipeline; its temporal implementation computes a timestamp batch before adding that batch to each account's history, so tied transactions do not see one another.

The input feature order is: `amt, hour, day_of_week, month, is_weekend, age_at_transaction, merchant_distance_km, txn_count_1h, txn_count_24h, txn_count_7d, hist_amt_mean, hist_amt_std, amt_ratio, txn_recency, is_new_merchant, is_new_category, hour_deviation, merchant, category`.

## Configuration (pre-approval snapshot)

`configs/demo.yaml` now uses:

```yaml
input_path: data/processed/final_demo_protocol_v1/input.parquet
sample_manifest_path: data/samples/final_demo_protocol_v1_manifest.csv
sample_manifest_sha256: 110a454b72b53ebacbf0ccc7e0c4e51a9250cac07e81602a0276e33fa74bd089
sample_split: test
lock_status: pending
final_test_protocol_approved: false
```

M4/E8 identity, threshold, feature order, model metadata/config paths and hashes are unchanged. Development E3 values were parsed and compared before/after protocol update; they are unchanged.

## Verification

- Manifest schema, 200 rows, non-null unique IDs, test-only membership and exact configured SHA-256: **PASS**.
- Canonical split hash and partition/manifest agreement: **PASS**.
- All selected IDs present in both baseline and behavioral test feature sources: **PASS**.
- Serialized input schema/order and 200-row correspondence with manifest: **PASS**.
- Labels/predictions read for selection: **NO**; final inference over selected test rows: **NOT RUN**.
- `python -m app.cli status`: final artifacts/files present; Final readiness is false only for the explicit group approval and app lock gates.
- `python -m app.cli validate`: **PASS** for the existing data contract, behavioral artifact checks and Development E3 contract.
- Full regression `python -m pytest -q -p no:cacheprovider --basetemp <unique OS temp dir>`: **284 passed, 0 failed, 0 skipped; 5 subtests passed; 6 existing warnings**.
- `git diff --check`: **PASS**.

## Remaining conditions before Final Mode (pre-approval snapshot)

1. The group must approve this exact manifest/input pair and the row-level display policy. Then, and only then, set `final_test_protocol_approved: true` and `lock_status: locked`.
2. Resolve or formally accept the scikit-learn environment mismatch documented in `DP02_FINAL_MODEL_INTEGRATION_REPORT.md` (local 1.8.0, handoff 1.9.1). No dependencies were changed here.
3. `.gitignore` excludes all of `/artifacts/*`, so the copied M4/E8 model bundle remains ignored. Decide whether it belongs in Git through a narrow ignore exception or should use an approved external artifact handoff.
4. `data/processed/final_demo_protocol_v1/input.parquet` is ignored by the existing processed-data rule. The manifest has transaction IDs and appears as a local untracked sample file; review data-sharing policy before any commit/push.
5. After approval and environment resolution, run `python -m app.cli validate --mode final`, then perform the approved final demo. No such run was performed in this preparation stage.

## Files changed by this protocol task

- `configs/demo.yaml` - bound the fixed input, manifest, manifest SHA and test split while preserving M4/E8 and Development E3; approval and lock remain pending.
- `data/samples/final_demo_protocol_v1_manifest.csv` - fixed 200-ID manifest.
- `data/processed/final_demo_protocol_v1/input.parquet` - 200-row, label-free inference input assembled from existing split and past-only behavioral features.
- `docs/sprint2/DP02_FINAL_DEMO_PROTOCOL_V1_REPORT.md` - this report.
- `docs/sprint2/DP02_FINAL_MODEL_INTEGRATION_REPORT.md` - added a pointer/update so the earlier pre-protocol blocker status is not mistaken for current state.

No source code, model, threshold, split, feature definition or dependency changed. No commit, push or merge was performed.

## Approval and activation update (2026-12-22)

Toan confirmed in the current conversation that the group approved Final Demo Protocol v1.0, including its previously reviewed display scope. The approval is recorded here as user-provided confirmation; this report does not claim a separate signed approval artifact. `configs/demo.yaml` is now set to `lock_status: locked` and `final_test_protocol_approved: true`. The frozen 200-ID manifest, input Parquet, feature order, model, threshold, and selection rule were not changed.

Preflight SHA-256 verification passed again:

- `M4.joblib`: `fd70d15cb96605c0434bc17ea58d64fabe501d1419634d4a7503d83627fb7b4f`
- `threshold.json`: `1367eb7236207714e338ac11e2e132750d2f376d65ee75ef2198fe1a32f5fbf2`
- `final_demo_protocol_v1_manifest.csv`: `110a454b72b53ebacbf0ccc7e0c4e51a9250cac07e81602a0276e33fa74bd089`
- `input.parquet`: `76ac0961d19f8c76ca3db7f6befaacfac4a637ba2d33ecdc4286a0ecdcedb66a`

`.venv-final` passed final validation and executed the approved 200-row protocol. The Playwright mode transition now passes with page-ready waits; see `DP02_FINAL_ACCEPTANCE_REPORT.md` for final E2E and regression results. Approval did not change the sample or any model research choice.

