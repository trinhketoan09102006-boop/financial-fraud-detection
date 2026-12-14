# Financial Fraud Detection

> Sprint 2 local update: `app.cli` now provides artifact status/validation, environment verification, a Sprint 1 integration smoke command, and a guarded offline development demo. Development uses the fixed synthetic validation fixture and a Sprint 1 baseline; it is not the selected final model. Final mode remains blocked until the team supplies a locked model, threshold, and approved fixed test sample manifest.

Dự án nghiên cứu phát hiện giao dịch gian lận trên bộ Sparkov Credit Card Transactions Fraud Detection bằng **khai phá hành vi khách hàng** và machine learning. Xử lý mất cân bằng là phương pháp bổ trợ. Dataset Sparkov là dữ liệu mô phỏng, không đại diện trực tiếp cho giao dịch ngân hàng thực.

Sprint 1 đã tích hợp data engineering, behavioral feature engineering, LR/RF/LightGBM baseline, các adapter xử lý mất cân bằng và evaluation. Phần local system integration của Sprint 2 có CLI và development demo; các thí nghiệm E4–E10/M1–M4, lựa chọn model/strategy chính thức và đánh giá holdout cuối vẫn chờ các thành viên phụ trách. Final demo chưa sẵn sàng vì chưa có final handoff được khóa và protocol test được nhóm duyệt.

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

The development demo prints `DEVELOPMENT MODE - NOT FINAL MODEL`, then writes per-sample output, a batch summary, and a JSON execution log under a unique directory in `results/sprint2/development/`. Outputs are local and ignored. The output uses display sample IDs, not transaction IDs. Scores are model scores and are not calibrated probabilities. Alerting follows the evaluation contract `score >= threshold`.

Final mode never falls back to the baseline. It requires a locked handoff block in `configs/demo.yaml`, compatible model and threshold metadata, the current split hash, a checksum-pinned test-only sample manifest, and explicit group approval of the final test protocol. Until those are supplied, the following command must fail closed with `FINAL E2E NOT VERIFIED`:

```powershell
python -m app.cli demo --config configs/demo.yaml --mode final
```

When the final handoff is ready, validate its contracts with `python -m app.cli validate --mode final` before running final demo inference. A final demo only scores the fixed manifest rows; it does not calculate test metrics or choose a model, strategy, or threshold. Do not replace the manifest after it is locked.

If local artifacts are missing, use the status output to identify them. Rebuild processed/split/behavioral data only via the documented pipeline after verifying raw source checksums and confirming output paths; do not retrain baselines for inference. Generated model/data outputs and the clean-environment lock snapshot are not committed. The lock snapshot currently targets Windows/Python 3.13 and its clean install has not been verified because package-index access was blocked in the development environment.

## Kết quả và giới hạn

- Sparkov là dataset mô phỏng; currency và timezone không được nguồn khai báo.
- Test split được giữ riêng; chưa có kết quả holdout test được xác minh.
- Không có model A/strategy B được chọn chính thức; E4–E10 và M1–M4 thuộc Sprint 2.
- Không có model binaries trong Git; model files/predictions sinh trong local ignored folders.
- Prediction CSV theo từng giao dịch đã có trong `results/imbalance/sparkov/`; rà soát quyền chia sẻ trước khi phát hành.
- `app/` có offline CLI và development demo; final mode đóng cho đến khi có model/threshold/sample handoff đã khóa.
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

Raw CSVs are not downloaded automatically. Obtain them only through the data source or group-approved storage, then verify both SHA-256 values against `docs/data_manifest.json` before running `python -m src.data.pipeline --stage all`. The behavioral outputs can then be reproduced with `python -m src.features.behavioral`; validate them with `python -m src.features.validate_behavioral` and `python -m app.cli validate`. These commands may create large ignored Parquet files; inspect destinations and existing artifacts before running. Model binaries and final handoff metadata must come from the model/evaluation owners or their approved artifact channel. Unit tests and the synthetic final E2E fixture must never rely on those ignored local files.

### Final handoff contract

The production `final` block remains `pending` until owners provide real, locked artifacts and group approval. It binds `experiment_id`, model ID, feature set/order, strategy, seed, split hash, model/config/threshold checksums, lock states, a validation-selected threshold, a fixed test-only manifest checksum, and explicit test-protocol approval. The evaluator's canonical threshold provenance field is `selected_on: validation`; it is compared with the handoff's `threshold_source: validation`. The scoring rule remains `score >= threshold`. A finite non-negative threshold above all scores is valid and produces no alerts, consistent with `src/evaluation/threshold.py`; do not change a locked threshold to manufacture alerts.

### Branch and remote freshness

Work is being reviewed on the local `toan` branch. At the 2026-12-05 review-fix start, local `HEAD` was `8ebf4de8aefd8c2dda1e1678f2d34b5aefeeefeb`. A fetch from `origin` failed because GitHub port 443 was unreachable from the current environment, so cached remote refs do not establish current GitHub state. Run `git fetch origin` and compare the branch before any later push or merge; do not infer that local changes are already published.

For a teammate reproduction, record the Python and dependency versions, commit SHA, commands, test counts, skip reasons, and whether artifacts came from the approved channel. Clean checkout tests, clean environment installation, local artifact integration, and another-machine verification are separate results. Other-machine verification remains `NOT_VERIFIED` until a teammate runs it.
