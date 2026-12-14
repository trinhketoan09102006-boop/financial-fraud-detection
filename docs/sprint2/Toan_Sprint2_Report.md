# Báo cáo Sprint 2 — Toàn: Data Engineering & System Integration

Ngày thực hiện: 04-05/12/2026
Repository: `financial-fraud-detection`
Branch: `toan`
HEAD: `6896b1b72ac8197ab40b58c1ef2f4f6e5e7ec955`
Working tree: có thay đổi local Sprint 1 hardening chưa stage và các thay đổi Sprint 2; không commit/push/merge.

## 1. Tổng quan

Phạm vi gồm kiểm tra hợp đồng giữa data/features/models/evaluation, quản lý artifact và provenance, thêm CLI orchestration, offline development demo, regression tests, logging, cập nhật README và kiểm tra khả năng tái lập. Không làm thay các thí nghiệm E4–E10/M1–M4, không chọn model/strategy cuối và không đánh giá holdout test.

Artifacts Sprint 1 đã được kiểm tra và tái sử dụng: normalized/split Parquet, manifest, behavioral Parquet, ba baseline model local và threshold validation của baseline LGBM. Không chạy lại full data pipeline, EDA, split, behavioral generation, training hay imbalance experiments.

## 2. Trạng thái trước triển khai

- Snapshot Sprint 1 trước Sprint 2: 94 passed trên Python 3.13.7; split hash `aabb7d14153b48bc353dc84d25b624cce1b74f321edb74edfc6138ba08faf5b8`.
- Artifact counts: 1,852,394 normalized rows; train 1,037,340; validation 259,335; test 555,719.
- Behavioral metadata và Parquets có mặt trên máy, split hash tương thích.
- LR/RF/LGBM fitted pipelines có mặt local; validation AP khớp metrics lịch sử. Chúng là baseline, không phải model cuối.
- Threshold LGBM được chọn trên validation, `score >= threshold`, split hash khớp baseline metadata.
- GitHub remote chưa xác minh do lỗi kết nối trước đó; không retry. Raw CSV vẫn LFS-tracked; không thay đổi tracking.
- Plan file `Plan_chia_viec_Fraud_Detection_2_tuan_v2` không tìm thấy trong workspace.

## 3. Tiến độ S2-T01 đến S2-T08

| ID | Nhiệm vụ | Kết quả thực tế | Bằng chứng | Trạng thái | Dependency |
|---|---|---|---|---|---|
| S2-T01 | Kiểm tra và tích hợp pipeline | CLI kiểm tra split, row counts, normalized Arrow schema, behavioral hashes/counts và baseline model/threshold contract. Smoke test Sprint 1 nối Arrow → behavioral join → model → validation threshold. Full production pipeline không chạy lại theo giới hạn tiết kiệm tài nguyên. | `python -m app.cli validate`; `tests/test_sprint1_integration_smoke.py` | COMPLETED cho contract/integration local; full rebuild không thực hiện | Artifact local hiện có |
| S2-T02 | Data, manifest, artifact readiness | `status` liệt kê nhóm data/feature/evaluation/dev/final artifacts. `validate` tái tính split manifest hash, kiểm schema/count và behavioral checksums. Demo execution manifest lưu provenance và output hashes, không lưu transaction rows. | `app/cli.py`, `app/offline_demo.py` | COMPLETED local | Chia sẻ artifacts trên máy khác còn cần quyết định |
| S2-T03 | CLI điều phối | Có `status`, `validate`, `smoke-test`, `verify-environment`, `demo`; có `--help`, mã lỗi non-zero và thông báo cụ thể. | `python -m app.cli --help` | COMPLETED | Không cần mạng |
| S2-T04 | Offline fraud demo | Development mode chạy LGBM baseline trên 20 mẫu validation synthetic cố định, dùng threshold validation hiện có. Ghi prediction CSV, summary và execution log trong thư mục ignored. Final mode fail-closed. | `configs/demo.yaml`, log tại `results/sprint2/development/` | DEVELOPMENT COMPLETED; FINAL BLOCKED | Không dùng test trong development; final cần handoff nhóm |
| S2-T05 | Tích hợp model/threshold cuối | Interface và kiểm tra tương thích đã chuẩn bị: model hash, ID, feature set/order, split hash, validation-selected threshold, fixed test manifest hash, lock metadata và approval protocol. Final artifact hiện chưa có. | `configs/demo.yaml`; final guard trong `validate_final()` | BLOCKED BY TEAM HANDOFF | Tú: model/config/features; Tùng: strategy; Khoa: threshold/test protocol; Trung: feature metadata nếu dùng |
| S2-T06 | E2E và logging | Regression tests kiểm demo, score/threshold boundary, metadata mismatch, final lock guard. E2E dev run thực tế PASS; log có run ID/time, commit/dirty, env, config/model/threshold/input/output checksums, counts/runtime/status, không có raw row hay transaction ID. | `tests/test_sprint2_offline_demo.py`, `tests/test_sprint2_cli.py`, execution log JSON | COMPLETED cho development | Final E2E chưa thể xác minh |
| S2-T07 | README | Bổ sung CLI, setup, demo dev/final, artifact paths, output/logging, threshold semantics và final handoff requirements. | `README.md` | COMPLETED | Final commands chỉ chạy khi config handoff được cấp |
| S2-T08 | Reproducibility | `verify-environment` PASS; source/config được quét không thấy absolute user paths; lệnh dùng repo-relative paths và chạy offline. Lock Windows/Python 3.13 có sẵn nhưng clean install từng bị chặn `WinError 10013`; chưa tuyên bố clean-machine pass. | `python -m app.cli verify-environment`; `requirements-lock-py313-windows.txt` | PARTIAL / NOT VERIFIED trên máy sạch | Package index/network access |

## 4. Kiến trúc tích hợp hiện thực

```mermaid
flowchart TD
  A[Raw data + audit artifacts] --> B[Normalized Parquet + Arrow contract]
  B --> C[Temporal split + split manifest]
  C --> D[Original features]
  C --> E[Past-only behavioral features]
  D --> F[Feature assembly by trans_num, one-to-one]
  E --> F
  F --> G[Train-only preprocessing / imbalance]
  G --> H[Model training by owners]
  H --> I[Validation predictions]
  I --> J[Validation threshold lock by Khoa]
  J --> K{Locked final handoff?}
  K -->|No| L[Development demo on synthetic validation fixture]
  K -->|Yes + approved test protocol| M[Guarded fixed test sample demo]
```

Solid local path currently works for the synthetic integration smoke and development baseline inference. The path after final handoff is implemented with guards, but remains unverified because no final model/threshold/approved sample manifest has been delivered.

## 5. Data và artifact management

CLI validation confirms:

- Canonical split metadata and recomputed manifest hash equal `aabb7d14153b48bc353dc84d25b624cce1b74f321edb74edfc6138ba08faf5b8`.
- Split counts: train 1,037,340; validation 259,335; test 555,719; manifest IDs are unique/non-null.
- Normalized Parquet has 1,852,394 rows and 25 fields; `trans_num` is Arrow string, `timestamp` is timezone-naive `timestamp[ns]`, `unix_time` is absent.
- Behavioral Parquet metadata hash, 10-feature order, per-split rows and SHA-256 values match.
- Model joblib checksum matches the baseline reconstruction manifest. Threshold model ID, feature set, selected-on-validation status and split hash match.
- Raw SHA-256 values remain in `docs/data_manifest.json`; this task did not rescan raw CSVs or alter them.

The execution log is JSON and includes `run_id`, UTC timestamp, git commit/dirty state, Python/packages, input dataset ID, split hash, seed/strategy when present, feature columns, threshold source/value/rule, sample manifest hash, artifact checksums, row counts, runtime and status. Missing provenance remains null rather than inferred. Development inputs are synthetic. Outputs contain display sample IDs and are ignored at `results/sprint2/`.

## 6. CLI commands

From the repository root:

```powershell
python -m app.cli --help
python -m app.cli status
python -m app.cli validate
python -m app.cli smoke-test
python -m app.cli verify-environment
python -m app.cli demo --config configs/demo.yaml
```

- `status`: reports present/missing artifacts and final blockers; does not train or rebuild.
- `validate`: validates canonical data/feature contracts plus configured model/threshold compatibility.
- `smoke-test`: reruns only the existing Sprint 1 synthetic integration test.
- `verify-environment`: reports Python/dependency versions and scans source/config for absolute user paths.
- `demo`: runs development mode by default; outputs under unique timestamped run directory.

Observed development output: banner `DEVELOPMENT MODE - NOT FINAL MODEL`; model `lgbm`, feature set `baseline_v1`, threshold `0.016409284649135693`, 20 input/20 output, 0 alerts/20 no-alerts. The persisted run is `results/sprint2/development/20261204T170035Z-64e143d5/`; it contains `predictions.csv`, `summary.json`, and `execution.log.json`. The no-alert result is only the observed synthetic sample output and is not a performance claim. Separate tests cover scores below/equal/above threshold, including the inclusive `>=` boundary.

## 7. Offline demo modes

### Development

Command: `python -m app.cli demo --config configs/demo.yaml`. It reads `data/samples/mock_transactions.csv` and `mock_split_manifest.csv`, selects the fixed validation partition in manifest order, uses no labels, and does not score its test partition. It loads the local Sprint 1 LGBM baseline and the matching validation-selected threshold. The output CSV includes display sample ID, amount, model/feature set, score, threshold, predicted label, alert status and split context. Score is not described as calibrated probability.

### Final

Command when handoff is approved: `python -m app.cli demo --config configs/demo.yaml --mode final`. Currently it returns non-zero with `FINAL E2E NOT VERIFIED` because final artifacts are absent; an ignored failure execution log is written under `results/sprint2/final/<run_id>/`. No baseline fallback occurs. The final guard requires locked model and threshold metadata, matching checksums/model/config/feature order/split hash, a checksum-pinned test-only manifest whose IDs belong to the canonical test split, and explicit group approval of the final test protocol. It never computes test metrics or reselects a threshold.

No row-level output is written to tracked source paths; `results/sprint2/` is ignored. Development output was created locally only.

## 8. End-to-end tests and logs

Commands executed during implementation:

| Command/check | Result |
|---|---|
| `python -m pytest -q -rs tests/test_sprint2_offline_demo.py tests/test_sprint2_cli.py` | 8 passed; one existing AnyIO deprecation warning |
| `python -m app.cli smoke-test` | 1 passed; existing Sprint 1 synthetic integration test |
| `python -m app.cli validate` | PASS; data contracts, counts, split hash, behavioral hashes, development model/threshold; 20 fixed mock validation samples available |
| `python -m app.cli demo --config configs/demo.yaml` | PASS; 20/20 outputs and execution log; no test scoring |
| `python -m app.cli demo --config configs/demo.yaml --mode final` | Expected fail-closed: final handoff incomplete |
| `python -m app.cli verify-environment` | PASS; Python 3.13.7, required packages present, no absolute user paths found |
| `python -m pip check` | PASS; no broken requirements |
| `python -m compileall -q src app tests` | PASS |
| YAML/JSON parse | PASS |
| `git diff --check` | PASS; Git reports a non-blocking README LF/CRLF advisory |
| `python -m pytest -q -rs` full regression | **102 passed, 0 failed, 0 skipped**, 28.20 seconds; one AnyIO deprecation warning |

The full regression suite and static checks above were run after the implementation and documentation updates. Existing third-party AnyIO `PytestRemovedIn10Warning` is unchanged from Sprint 1.

## 9. Reproducibility

- Main environment: Windows, Python 3.13.7; pandas 2.2.3, NumPy 2.3.4, PyArrow 22.0.0, scikit-learn 1.8.0, LightGBM 4.7.0, imbalanced-learn 0.14.2, joblib 1.5.3, PyYAML 6.0.3.
- Dependency snapshot: `requirements-lock-py313-windows.txt`; no new lock created.
- All CLI config paths are relative to repository root and path traversal/absolute paths are rejected.
- Inference requires local artifacts and does not make network calls.
- `verify-environment` passed on the current environment. A clean install on this machine was not verified due prior `WinError 10013`; execution on another machine is NOT VERIFIED.

Suggested teammate check after obtaining data/artifacts through the approved channel:

```powershell
python -m pip install -r requirements-lock-py313-windows.txt
python -m pip check
python -m app.cli verify-environment
python -m app.cli status
python -m app.cli validate
python -m app.cli smoke-test
python -m app.cli demo --config configs/demo.yaml
```

## 10. Files changed

- Code: `app/__init__.py`, `app/cli.py`, `app/offline_demo.py`.
- Config: `configs/demo.yaml`.
- Tests: `tests/test_sprint2_cli.py`, `tests/test_sprint2_offline_demo.py`.
- Ignore/output policy: `.gitignore` excludes `results/sprint2/`.
- Docs: `README.md`, `docs/sprint2/Toan_Sprint2_Report.md`.
- Local ignored outputs: development prediction CSV, `summary.json`, and `execution.log.json` under `results/sprint2/development/<run_id>/`.
- Preserved from Sprint 1 hardening: modified README/dependency/model interface/tests, Sprint 1 reports, lock snapshot and cross-version logs. No pre-existing work was removed or staged.
- Unchanged: raw CSVs/checksums, processed/split/behavioral Parquet, baseline models, historical metrics, threshold files, branch and commit history.

## 11. Dependencies from other members

| Thành viên | Cần bàn giao | Đã có? | Ảnh hưởng đến Toàn |
|---|---|---|---|
| Trung | Final feature set/order, metadata/split hash and compatible feature artifact or reproducible builder input | Sprint 1 `behavioral_v1` artifacts exist locally; final experiment set not selected | Current development demo uses `baseline_v1`; final model using behavioral features must supply preassembled matching input/features |
| Tú | Selected model A / final fitted model, preprocessing, config, model ID/hash and feature schema/order | No | Final model load/predict cannot be enabled |
| Tùng | Selected strategy B and final experiment metadata | No | Final model/strategy provenance cannot be locked |
| Khoa | Validation-locked threshold, threshold rule/source, final test protocol approval and fixed sample manifest/hash | Baseline validation thresholds exist; final handoff/approval absent | Final mode correctly remains blocked |

## 12. Sprint 2 acceptance checklist

- [x] Current data/split/feature artifacts validated without rerunning pipeline.
- [x] CLI commands implemented with help, status, validation and explicit errors.
- [x] Development offline inference runs using fixed synthetic validation inputs.
- [x] Output includes score, threshold, label, alert and batch summary; score calibration caveat shown.
- [x] Structured per-run log contains provenance, checksums, counts, runtime and status without transaction IDs.
- [x] Final mode fails closed without a locked, compatible handoff and approved test protocol.
- [x] Full regression suite after final review: 103 passed, 0 failed, 0 skipped.
- [ ] Final experiment model/strategy/threshold integrated after owner handoff.
- [ ] Clean install and another-machine reproduction verified.
- [ ] Final test sample manifest approved; final test scoring remains unrun.
- [ ] Team review/acceptance.

## 13. Work remaining

**Toan:** no outstanding independent code item for the development path after final regression suite; review CLI output and diff before any future commit. Cross-machine reproduction remains to be verified when package access is available.

**Waiting for team:** final artifacts from Tú/Tùng/Khoa and feature-order/provenance from Trung if behavioral features are selected; group approval of the final test protocol and test sample manifest. Populate the `final` block in `configs/demo.yaml` only from those approved handoffs.

**External blocker:** clean dependency install could not access package index (`WinError 10013`). GitHub remote and LFS freshness remain unverified from the previous attempt.

**Approval/policy:** raw CSVs remain LFS tracked; existing row-level imbalance prediction outputs remain tracked. This task did not untrack or rewrite anything.

## 14. Conclusion

Toan's independent **development integration** work is ready for team review: status/validation CLI, synthetic offline demo, provenance logging, final-mode guards, README and tests are implemented. Development E2E is PASS. The final system integration is **not ready** until final model/strategy/threshold and test protocol/sample manifest are handed off and locked. Sprint 2 work for Toan can be accepted only for the independent development scope; overall final integration and cross-machine reproducibility are not yet verified.

## 15. Windows pytest permission fix (2026-12-05)

**Observed cause:** pytest's default `tmp_path` base resolves to `%LOCALAPPDATA%\Temp\pytest-of-<user>`, while its persistent cache defaults to `.pytest_cache\v\cache`. Windows ACL inspection showed these existing trees were protected from normal ACL inheritance and granted access through owner/SYSTEM/Administrators entries. The reported `WinError 5` occurs when the running account lacks effective write/delete access to one of those default trees; it is an environment permission issue, not a failing test assertion. In this Codex process the direct write probes and the original smoke command passed, so the reported denial could not be reproduced under the current token. No ACL was changed.

**Fix:** `app.cli smoke-test` now creates a unique `TemporaryDirectory` under the repository's already-ignored `data/processed/.pytest-tmp/` and passes it as `--basetemp`. Each invocation receives an independent directory, so parallel runs do not clear each other's fixture files. `pytest.ini` routes the normal cache to `data/processed/.pytest_cache/`, which is also covered by the existing processed-data ignore rule. Cache remains enabled; the CLI no longer touches the old root `.pytest_cache` path. README troubleshooting gives a GUID-based `--basetemp` command for a full suite. No user path is hard-coded and no Administrator/global ACL change is required.

**Verification, in order:**

| Check | Result |
|---|---|
| Targeted integration smoke: `python -m pytest -q -rs --basetemp <unique data/processed path> tests/test_sprint1_integration_smoke.py` | 1 passed, 0 failed, 0 skipped |
| `python -m app.cli smoke-test` | 1 passed, 0 failed, 0 skipped; no temp/cache permission warning and no unknown-config warning |
| Full suite: `python -m pytest -q -rs --basetemp <unique data/processed path>` | 102 passed, 0 failed, 0 skipped in 26.53 seconds |

One pre-existing AnyIO `PytestRemovedIn10Warning` remains. `.pytest_cache` and `pytest-of-admin` are left untouched; no existing data/model artifacts or tests were removed. No commit, push, merge, stage, or branch switch occurred.


## 16. Final review and regression (2026-12-05)

- `python -m app.cli validate` passes and reports all 10 behavioral features, including `txn_count_24h`. The metadata and all three Parquet schemas contain the same feature order. The validator now explicitly compares each artifact schema to the metadata/implementation feature contract.
- Full suite: **103 passed, 0 failed, 0 skipped** on Python 3.13.7, pandas 2.2.3, and PyArrow 22.0.0 using a unique writable `data/processed/.pytest-tmp/` basetemp. The existing AnyIO `PytestRemovedIn10Warning` remains non-failing.
- Split hash remains `aabb7d14153b48bc353dc84d25b624cce1b74f321edb74edfc6138ba08faf5b8`; no data pipeline, EDA, split, feature rebuild, or model training was run for this review.
- `git diff --check` passes. Development demo previously passed 20/20 predictions; no demo/model logic changed in this review.

## 17. Trung review follow-up (2026-12-05)

The prior 102-test implementation result and 103-test reviewed-commit result in this report are retained as historical records. This follow-up is a new local run after addressing the review findings; it does not revise the earlier counts.

- Clean source copy excluded raw CSV, processed/split/behavioral Parquet, model and prediction artifacts, and virtual environments. Imports resolved inside the isolated copy. Collection found 187 cases. The non-integration suite passed 185 cases; the two Sparkov integration cases were deselected from that command. The full clean-source suite passed 185 and skipped only `test_full_pipeline_artifacts_preserve_rows_time_contract_and_hashes` (raw/audit/normalized/split files absent) and `test_sparkov_artifacts_satisfy_production_data_contract` (normalized/split/behavioral files absent).
- Full local suite with artifacts: **187 passed, 0 failed, 0 skipped**. Targeted CLI/offline/evaluation tests: 95 passed. CLI smoke test: 1 passed. The existing AnyIO `PytestRemovedIn10Warning` remains.
- CLI validation still passes with 1,852,394 normalized rows, 25 columns, all 10 behavioral features, behavioral checksums PASS, and split hash `aabb7d14153b48bc353dc84d25b624cce1b74f321edb74edfc6138ba08faf5b8`. Development demo passes 20/20 synthetic validation inputs.
- Synthetic final E2E passes with temporary model and test manifest; invalid checksums/provenance/lock/protocol/manifest are rejected before prediction. This fixture is software-only and is not real Sparkov final E2E.
- Threshold provenance follows the evaluator's existing `selected_on: validation` field. Final config requires `threshold_source: validation` and binds it by value. The threshold checksum is pinned in final config. The final config/model/threshold must carry a consistent `experiment_id`; no equivalence to evaluator `run_id` is inferred. Owners must confirm this field contract before real handoff.
- README now distinguishes artifact-independent tests from marked Sparkov integration tests and describes clean setup/artifact restoration. `requirements-lock-py313-windows.txt` is tracked. The clean dependency install remains `NOT_VERIFIED` due the previous package-index `WinError 10013`; another-machine verification is `NOT_VERIFIED`. Fetching origin during this follow-up failed because GitHub port 443 was unreachable.
- S2-F05 remains `BLOCKED_BY_TEAM_HANDOFF`; production final config remains pending and protocol approval false. No final test/holdout scoring was run. Changes are unstaged and uncommitted, awaiting Trung's review.
