# Khai phá hành vi khách hàng và phát hiện giao dịch tài chính gian lận bằng thuật toán LightGBM trên dữ liệu mất cân bằng

> **Status verified 2026-12-22:** DP-01 and the data contract PASS. Development E3 and Final M4/E8 are verified. The group approved Final Demo Protocol v1.0; `configs/demo.yaml` locks M4/E8, 19 behavioral features, validation threshold `0.22420933871803603`, and a 200-transaction manifest. The Final CLI demo processed 200/200. This is a fixed-manifest demo, not a holdout metrics report.

Dự án nghiên cứu khai phá hành vi khách hàng và phát hiện giao dịch tài chính gian lận trên bộ Sparkov Credit Card Transactions Fraud Detection bằng LightGBM trên dữ liệu mất cân bằng. Xử lý mất cân bằng là phương pháp bổ trợ. Dataset Sparkov là dữ liệu mô phỏng, không đại diện trực tiếp cho giao dịch ngân hàng thực.

Sprint 1 integrates data engineering, behavioral feature engineering, LR/RF/LightGBM baselines, imbalance adapters and evaluation. Sprint 2 includes the CLI and Streamlit dashboard. Development uses baseline E3; Final Mode uses M4/E8 and scores only the 200 transactions in approved Protocol v1.0.

## Thành viên

| Thành viên | Vai trò | Module |
|---|---|---|
| Toàn | Data Engineering / System Integration | `src/data/` |
| Trung | Feature Engineering | `src/features/` |
| Tú | Machine Learning | `src/models/` |
| Tùng | Imbalanced Learning | `src/imbalance/` |
| Khoa | Evaluation | `src/evaluation/` |

## Cấu trúc

```text
src/data/         Audit, normalization, temporal split, EDA, mock, Arrow contract
src/features/     Past-only behavioral features and validator
src/models/       Train, preprocess, predict, baseline runner
src/imbalance/    Undersampling, oversampling, class weight, trainer
src/evaluation/   Metrics, validation threshold, plots
data/raw/         Source CSVs (currently Git LFS tracked in this repository)
data/processed/   Local normalized Parquet (ignored)
data/splits/      Local split Parquet, manifest and metadata (ignored)
data/features/    Local behavioral Parquet outputs (ignored)
data/samples/     Fixed 300-row synthetic fixture and split manifest
configs/          Data contract, split, model, imbalance, evaluation configs
notebooks/        Data understanding notebook
results/          EDA aggregates and recorded experiment outputs
artifacts/        Local fitted model binaries (ignored)
app/              Offline CLI and guarded fraud scoring demo
tests/            Unit, integration and smoke tests
docs/             Contracts, reports and member handoffs
```

## Môi trường

Đã xác minh code và toàn bộ suite trên Python 3.13.7, pandas 2.2.3, PyArrow 22.0.0. `requirements-lock-py313-windows.txt` là version snapshot cho Windows/Python 3.13 được tạo từ dependency closure trong môi trường đó. Cài đặt lock trên một venv sạch chưa được xác minh trong sandbox vì kết nối package index bị chặn. `requirements.txt` là danh sách dependency không pin để tham khảo môi trường khác.

```powershell
$repoRoot = 'C:\path\to\financial-fraud-detection'
Set-Location $repoRoot
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-lock-py313-windows.txt
python -m pip check
```

Python 3.11.9/pandas 3.1.1/PyArrow 26.0.1 đã được dùng trước đó để kiểm tra Arrow compatibility. Môi trường đó hiện thiếu sklearn/scipy/joblib nên không thể chạy full project suite.

## Chuẩn bị dữ liệu

Đặt bản Sparkov được nhóm chấp thuận vào:

```text
data/raw/fraudTrain.csv
data/raw/fraudTest.csv
```

Pipeline không tự tải hoặc sửa raw data. Trước khi chạy, kiểm tra SHA-256:

| File | SHA-256 được xác minh |
|---|---|
| `fraudTrain.csv` | `fd7139200dbfcbed0b6742bbe05a4f1abce532c4fef20918228a651647a3e75d` |
| `fraudTest.csv` | `12d553ab19440c752d2531ee1af44bb64f12cc3d3839f1649f19e81c230545f0` |

```powershell
Get-FileHash data/raw/fraudTrain.csv -Algorithm SHA256
Get-FileHash data/raw/fraudTest.csv -Algorithm SHA256
```

**Git/LFS:** hai CSV hiện vẫn tracked bằng Git LFS trong snapshot repository. `.gitignore` không untrack file đã commit. Không stage hoặc commit raw data; phương án quản lý raw ngoài Git và lịch sử LFS cần chủ repository/nhóm phê duyệt. Fresh clone có thể cần quyền tải LFS; trạng thái remote GitHub chưa được xác minh trong lần hardening này.

## Data contract và split

- Grain: một dòng mỗi giao dịch; join key: `trans_num`.
- Canonical time: `trans_date_trans_time`, lưu timezone-naive `timestamp[ns]`.
- `unix_time` lệch bảy năm lịch và bị loại khỏi normalized/model inputs.
- `cc_num` dùng cho grouping lịch sử, không đưa trực tiếp vào baseline model.
- `is_fraud` là target; `source_dataset` là metadata.
- `configs/data_schema.yaml` là schema chuẩn; text columns dùng Arrow `string`.
- Split hiện hành: `nearest_row_count`, cutoff `2020-03-06T07:16:43`.
- Train 1,037,340; validation 259,335; test 555,719.
- Split hash: `aabb7d14153b48bc353dc84d25b624cce1b74f321edb74edfc6138ba08faf5b8`.

`trans_num` là khóa kết nối mọi feature/prediction; join phải one-to-one. Transform encoder/imputer fit trên train. Behavioral features chỉ dùng cùng-card history có timestamp nhỏ hơn thời gian hiện tại; timestamp ties được xử lý theo batch. Sampling/weighting chỉ tác động train. Threshold chọn trên validation, sau đó khóa trước khi dùng test.

Contract chi tiết: [`docs/DATA_CONTRACT.md`](docs/DATA_CONTRACT.md). Hướng dẫn/hashes và báo cáo hiện có: `docs/SPRINT1_DATA_HANDOFF.md`, `docs/DATA_READINESS_REPORT.md`, `docs/sprint1/Sprint1_Summary.md`.

## Data pipeline

Từ root repo, chọn **một** cách: chạy `--stage all` hoặc chạy các stage riêng. Không chạy lặp stage lên output đã có mà không kiểm tra trước; các bước từ chối ghi đè theo mặc định.

```powershell
python -m src.data.pipeline --stage all
# Hoặc từng bước:
# python -m src.data.pipeline --stage audit
# python -m src.data.pipeline --stage preprocess
# python -m src.data.pipeline --stage split
# python -m src.data.pipeline --stage eda

# Mock là stage synthetic riêng, không phải Sparkov data pipeline:
python -m src.data.pipeline --stage mock
```

Đầu ra local: `data/processed/transactions.parquet`, `data/splits/{train,validation,test}.parquet`, `data/splits/split_manifest.parquet`, `data/splits/split_metadata.json`; các file này bị ignore và cần tái tạo trên máy mới. Notebook `notebooks/01_data_understanding.ipynb` dùng cùng code EDA.

## Behavioral features

Feature set `behavioral_v1` có 10 trường: `txn_count_1h`, `txn_count_24h`, `txn_count_7d`, `hist_amt_mean`, `hist_amt_std`, `amt_ratio`, `txn_recency`, `is_new_merchant`, `is_new_category`, `hour_deviation`. Source và validator: `src/features/behavioral.py`, `src/features/validate_behavioral.py`.

```powershell
python -m src.features.behavioral
python -m src.features.validate_behavioral
```

Builder yêu cầu normalized Parquet và split manifest hiện hành, kiểm hash/count, rồi tạo train/validation/test features tại `data/features/behavioral_v1/`. Parquets và metadata là local artifacts bị ignore. Không dùng `is_fraud` để tính features. Xem feature dictionary và handoff trong `docs/trung/`.

## Baseline, imbalance và evaluation

Baseline `baseline_v1` dùng 7 numeric + 2 categorical features; seed 42; LR, RF, LightGBM; imputer/scaler/encoder fit trên train. Metrics validation lịch sử nằm tại `results/baseline/sparkov/metrics.csv`; đó không phải kết quả test.

Runner có sẵn:

```powershell
python -m src.models.run_baselines
python -m src.imbalance.run_imbalance
python -m src.evaluation.run_validation
```

Các runner ghi vào đường dẫn mặc định trong repo và một số sẽ ghi model/prediction artifacts. Kiểm tra thư mục đích và sao lưu output trước khi chạy lại; không ghi đè kết quả lịch sử. Imbalance Sparkov hiện chỉ có LGBM validation pilot. Threshold config chọn từ validation với target FPR 1%. Validation metrics, threshold JSON và plots ở `results/evaluation/sparkov/validation/`. Chưa chạy final test evaluation.

## Synthetic integration smoke và tests

`data/samples/mock_transactions.csv` và `mock_split_manifest.csv` có 300 dòng sinh tổng hợp (seed 2026), không phải bản sao từ Sparkov và không dùng cho research metrics. Integration smoke test kiểm tra Arrow contract, 1:1 join, behavioral features, custom feature preprocessing, LR train trên train mock, prediction/evaluation/threshold từ validation mock và save/load model. Mock test split không được chấm điểm.

```powershell
python -m pytest -q tests/test_sprint1_integration_smoke.py
python -m pytest -q -rs
python -m compileall -q src app tests
python -m pip check
```

On Windows, if pytest reports `PermissionError` under `%LOCALAPPDATA%\Temp\pytest-of-<user>` or `.pytest_cache`, run pytest with a unique writable `--basetemp` inside the ignored processed-data area. Do not change global Windows ACLs. The CLI `smoke-test` command does this automatically; persistent pytest cache writes are routed to the ignored processed-data area. For a full suite in PowerShell:

```powershell
$pytestBase = Join-Path 'data/processed/.pytest-tmp' ([guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $pytestBase | Out-Null
python -m pytest -q -rs --basetemp $pytestBase
```

Pytest's persistent cache is configured at the ignored `data/processed/.pytest_cache` path.

## Sprint 2 offline integration CLI

The commands below are local and offline. `status` reports artifact presence without training or rebuilding data; `validate` checks the current split and behavioral artifact hashes/schema, then checks the configured development model/threshold contract. The demo uses only the fixed synthetic validation fixture and does not read labels for scoring.

```powershell
python -m app.cli --help
python -m app.cli status
python -m app.cli validate
python -m app.cli verify-environment
python -m app.cli smoke-test
python -m app.cli demo --config configs/demo.yaml
```

### Trạng thái CLI đã kiểm tra tại máy này

`python -m app.cli status` currently finds the data/feature/evaluation artifacts, Development E3 handoff and Final M4/E8 handoff; `development_demo_configured: true`, `final_demo_ready: true`.

`python -m app.cli validate` PASS với split hash `aabb7d14153b48bc353dc84d25b624cce1b74f321edb74edfc6138ba08faf5b8`, 10 behavioral features và model/threshold contract PASS. Các test DP-02 liên quan Streamlit/CLI/offline demo được ghi trong `docs/sprint2/DP02_HANDOFF_READINESS.md`.

Development CLI demo in `DEVELOPMENT MODE - NOT FINAL MODEL`, ghi prediction CSV, summary và execution log dưới `results/sprint2/development/`. Console hiển thị model features theo config cùng score/threshold/decision. Output CSV dùng display sample ID thay vì transaction ID. Score là model score, chưa được calibration thành xác suất. Alerting theo contract `score >= threshold`.

## Streamlit offline dashboard

Use a dedicated environment for each model. E3 was serialized with scikit-learn 1.8.0; M4/E8 was serialized with scikit-learn 1.9.1. Do not install both model environments into one venv. The pinned demo requirement files record the versions used for the accepted runtimes; clean installation on another machine has not yet been verified.

```powershell
# Development E3
py -3.13 -m venv .venv-e3
.\.venv-e3\Scripts\python.exe -m pip install -r requirements-demo-e3.txt
.\.venv-e3\Scripts\python.exe -m pip check
.\.venv-e3\Scripts\python.exe -m streamlit run app/streamlit_app.py

# Final M4/E8 (separate environment)
py -3.13 -m venv .venv-final
.\.venv-final\Scripts\python.exe -m pip install -r requirements-demo-final.txt
.\.venv-final\Scripts\python.exe -m pip check
.\.venv-final\Scripts\python.exe -m streamlit run app/streamlit_app.py
```

Both model environments need the external artifacts described in [DP02_ARTIFACT_HANDOFF.md](docs/sprint2/DP02_ARTIFACT_HANDOFF.md) before their corresponding demo can run. `requirements.txt` remains the broad research environment; it is not the model-compatible demo lock.

The navy sidebar opens Overview, Transaction Analysis, Batch Detection, Demo Scenarios and Model Information. Overview can show one source at a time: fixed development samples, synthetic scenarios, or the latest batch in this session. Its alert rate is not called a fraud rate.

Transaction Analysis supports selecting an existing sample or manually entering a synthetic development transaction. Manual fields are built from the configured feature order and use the fitted model pipeline. Batch Detection provides a CSV template and a safe synthetic example; validate the preview before running detection. CSVs must contain `trans_num` followed by configured feature columns in exact model order, with unique IDs and complete finite model inputs. Target and sensitive fields are rejected. Behavioral models require valid precomputed past-only behavioral features; the UI does not generate them. Uploads are held in a temporary ignored folder and removed after scoring, including error paths. Prediction downloads omit transaction IDs and feature values.

Demo Scenarios displays three actual model outputs: normal, suspicious and near threshold. Near threshold is descriptive only and does not change the binary alert decision. Model Information is a model card with feature groups and expandable checksums/provenance. Final Mode is enabled only for the approved, checksum-pinned 200-row manifest. Final mode rejects uploads and synthetic scenarios and never falls back to the baseline.

The `Final` selector is available under the approved v1.0 protocol. It uses M4/E8 (`behavioral_v1`, oversampling, seed 42) with the validation-selected threshold `0.22420933871803603`; it accepts only the locked fixed test manifest. Development scenarios continue to use synthetic mock validation rows:

```powershell
python -m app.cli demo --config configs/demo_scenarios.yaml
```

Final mode never falls back to the baseline. The current configuration has the approved M4/E8 handoff, current split hash, checksum-pinned 200-row test manifest and explicit Protocol v1.0 approval. The validated command is:

```powershell
python -m app.cli demo --config configs/demo.yaml --mode final
```

Final contracts were validated with `python -m app.cli validate --mode final`; the approved final demo was run with the command below. It scores only the fixed manifest rows and does not calculate test metrics or choose a model, strategy, or threshold. Do not replace the manifest or change the threshold.

If local artifacts are missing, use the status output to identify them. Rebuild processed/split/behavioral data only via the documented pipeline after verifying raw source checksums and confirming output paths; do not retrain baselines for inference. Generated model/data outputs and the clean-environment lock snapshot are not committed. The lock snapshot currently targets Windows/Python 3.13 and its clean install has not been verified because package-index access was blocked in the development environment.

## Kết quả và giới hạn

- Sparkov là dataset mô phỏng; currency và timezone không được nguồn khai báo.
- Test split được giữ riêng; chưa có kết quả holdout test được xác minh.
- Development E3 and the group-approved Final M4/E8 handoff are kept separate; final inference uses only the Protocol v1.0 fixed manifest and does not report holdout metrics.
- Không có model binaries trong Git; model files/predictions sinh trong local ignored folders.
- Prediction CSV theo từng giao dịch đã có trong `results/imbalance/sparkov/`; rà soát quyền chia sẻ trước khi phát hành.
- `app/` has the offline CLI and dashboard for Development E3 and Final M4/E8; Final Mode accepts only the locked 200-transaction manifest under Protocol v1.0.
- Raw/LFS remote availability, clean-machine package installation và cross-machine artifact rebuild còn cần xác minh.

Không commit raw, processed/split/behavioral Parquet, model binaries, virtual environments, hoặc dữ liệu/predictions theo dòng nếu chưa được chính sách nhóm cho phép. Sprint 2 chỉ bắt đầu so sánh sau khi thống nhất data hash, feature schema, model/strategy protocol và cách khóa threshold trên validation.

## Sprint 2 review: setup, tests, and artifacts

`requirements-lock-py313-windows.txt` is tracked and targets Windows with Python 3.13. It is a platform-specific snapshot, not a cross-platform lock. A clean installation has not been verified in this environment because package-index access previously failed with `WinError 10013`; run the commands below in a new environment and record the actual result before claiming a clean-install pass. The active Python environment is not changed by this procedure.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-lock-py313-windows.txt
python -m pip check
python -m app.cli verify-environment
```

### Tests and required artifacts

The default unit and synthetic-fixture tests do not need Sparkov CSVs, processed/split/behavioral Parquet, or fitted model files. Sparkov artifact checks carry the registered `integration` marker. The integration tests skip only when required files are absent; if files exist but fail a schema, count, hash, or ID assertion, the test fails.

```powershell
# Unit, synthetic E2E, and all tests that do not require local Sparkov artifacts
python -m pytest -q -rs -m "not integration"

# Sparkov data-contract checks; requires raw/audit/processed/split/behavioral files
python -m pytest -q -rs -m integration

# Complete collection and run, including conditional artifact tests
python -m pytest -q -rs
```

Use the pytest temporary-folder workaround above when running a full suite on Windows. `pytest.ini` sets the persistent cache under the ignored `data/processed/.pytest_cache/`. For a clean source checkout, run the unit command from that checkout and then run the integration command on a machine where the required artifacts are present.

### Restoring local artifacts

Raw CSVs are not downloaded automatically. Obtain them only through the data source or group-approved storage, then verify both SHA-256 values against `docs/data_manifest.json`. If normalized/split outputs are absent, rebuild only those stages with `python -m src.data.pipeline --stage preprocess` and `python -m src.data.pipeline --stage split --cutoff-policy nearest_row_count`; each command refuses to overwrite an existing output by default. Then run `python -m src.features.behavioral` and `python -m src.features.validate_behavioral`. Avoid `--force` unless an intentional rebuild has been reviewed. The complete DP-01 findings and current artifact status are in `docs/final/Toan_Data_Pipeline_Audit.md`.

These data commands do not recreate a fitted model. Model binaries and matching run metadata must come from the model owner or an approved artifact channel. `python -m app.cli validate` checks data and then the configured development model contract, so it returns non-zero when the data is valid but the model handoff is absent. Unit tests and synthetic E2E fixtures must not depend on ignored local model files.

### Final handoff contract

The production `final` block is locked and group-approved for Protocol v1.0. It binds the M4/E8 experiment, model, feature set/order, strategy, seed, split hash, model/config/threshold checksums, validation-selected threshold, fixed test-only manifest checksum, and protocol approval. The evaluator threshold provenance is `selected_on: validation`, matched to `threshold_source: validation`; the scoring rule is `score >= threshold`. Final demo scores only the approved 200 manifest rows and does not publish test metrics or tune the model.

### Branch and remote freshness

At the 2026-12-20 documentation review, the checked-out branch was `main`, local `HEAD` was `1020d80f8e2152fc3c455c08f0177d90e9a4120c`, and the tracked working tree was clean before these documentation edits. Remote freshness was not fetched during this review; the `origin/main` tracking ref alone does not establish current GitHub state.

For a teammate reproduction, record the Python and dependency versions, commit SHA, commands, test counts, skip reasons, and whether artifacts came from the approved channel. Clean checkout tests, clean environment installation, local artifact integration, and another-machine verification are separate results. Other-machine verification remains `NOT_VERIFIED` until a teammate runs it.
