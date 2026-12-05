# Tổng kết và kiểm toán Sprint 1

> Cập nhật sau Sprint 2 local integration ngày 04/12/2026: hiện có CLI và development demo offline; full suite mới nhất đạt 102 passed. Final demo vẫn chờ model/threshold handoff và phê duyệt protocol. Chi tiết tại `docs/sprint2/Toan_Sprint2_Report.md`. Các phần dưới đây ghi lại audit Sprint 1 và hardening tại thời điểm tương ứng.

> Báo cáo kiểm tra trực tiếp repository local ngày **04/12/2026**. Báo cáo phân biệt trạng thái mã nguồn, test, kết quả thực nghiệm, artifact đang có trên máy và trạng thái remote. Đây không phải biên bản nghiệm thu chính thức của nhóm.

## Mục lục

1. [Tổng quan và executive summary](#1-tổng-quan-và-executive-summary)
2. [Phương pháp và trạng thái Git](#2-phương-pháp-và-trạng-thái-git)
3. [Cấu trúc repository thực tế](#3-cấu-trúc-repository-thực-tế)
4. [Kiến trúc và luồng pipeline](#4-kiến-trúc-và-luồng-pipeline)
5. [Data Engineering — Toàn](#5-data-engineering--toàn)
6. [Feature Engineering — Trung](#6-feature-engineering--trung)
7. [Machine Learning — Tú](#7-machine-learning--tú)
8. [Imbalanced Learning — Tùng](#8-imbalanced-learning--tùng)
9. [Evaluation — Khoa](#9-evaluation--khoa)
10. [Hợp đồng module và handoff](#10-hợp-đồng-module-và-handoff)
11. [Kiểm thử, chất lượng và tái lập](#11-kiểm-thử-chất-lượng-và-tái-lập)
12. [Đối chiếu kế hoạch Sprint 1](#12-đối-chiếu-kế-hoạch-sprint-1)
13. [Điều kiện sẵn sàng Sprint 2](#13-điều-kiện-sẵn-sàng-sprint-2)
14. [Hướng dẫn tái lập](#14-hướng-dẫn-tái-lập)
15. [Handoff và việc tiếp theo của Toàn](#15-handoff-và-việc-tiếp-theo-của-toàn)
16. [Hạn chế, rủi ro và kết luận](#16-hạn-chế-rủi-ro-và-kết-luận)

## 1. Tổng quan và executive summary

**Đề tài:** phát hiện giao dịch tài chính gian lận bằng khai phá hành vi khách hàng và học máy trên dữ liệu Sparkov Credit Card Transactions Fraud Detection. Khai phá hành vi là trọng tâm nghiên cứu; xử lý mất cân bằng là phương pháp bổ trợ.

**Sprint 1:** 20/11–26/11/2026. **Ngày kiểm toán:** 04/12/2026. **Branch local:** `toan`. **Commit được kiểm toán:** `6896b1b72ac8197ab40b58c1ef2f4f6e5e7ec955` (merge PR #11, ngày 01/12/2026).

Nhóm đã đưa vào cùng snapshot local các module dữ liệu, đặc trưng hành vi, ba baseline, ba cách xử lý mất cân bằng và evaluator. Artifact Sparkov hiện có đủ để chạy integration tests và kiểm tra split trên máy này. Lệnh kiểm thử đầy đủ trong môi trường hiện tại đạt **91 passed, 0 failed, 0 skipped**. Các bảng kết quả baseline, imbalance và validation là kết quả validation; không tìm thấy kết quả holdout test được báo cáo.

**Kết luận của lần kiểm toán ban đầu:** **PARTIALLY READY FOR SPRINT 2**. Kết quả 91 tests và thiếu artifacts behavioral/model ở phần tiếp theo là snapshot trước hardening, không phải trạng thái mới nhất; xem mục “Cập nhật sau hardening” bên dưới và báo cáo finalization.

## Cập nhật sau hardening — 04/12/2026

- Behavioral artifacts được tạo lại từ normalized/split Parquets đã kiểm hash: `data/features/behavioral_v1/{train,validation,test}.parquet` và `metadata.json`. Validator PASS; 10 feature, row counts 1,037,340 / 259,335 / 555,719, schema 1 cột Arrow string ID + 10 feature, split hash không đổi. Các file local bị ignore.
- Ba baseline được huấn luyện lại bằng config/seed 42 và original `baseline_v1`; fitted preprocessing nằm trong model pipeline đã serialize. Validation AP khớp metrics lịch sử với delta 0.0 cho LR/RF/LightGBM. Models: `artifacts/models/{lr,rf,lgbm}.joblib`; validation predictions, config copies và run metadata ở `data/processed/.sprint1_finalization/baseline/`. Các file trên đều local/ignored; metrics lịch sử không bị ghi đè; test split không được dùng.
- Integration smoke synthetic mới nối Arrow contract → behavioral join → original + behavioral feature columns → LR train trên train mock → validation predictions/evaluation/threshold → model/threshold save-load. Test split mock không được chấm điểm. Targeted tests: 15 passed; data/behavioral checks trên Python 3.11.9: 27 passed.
- Test module count: repository hiện có 13 file `test_*.py`; full suite sau hardening đạt 94 passed, 0 failed, 0 skipped trên Python 3.13.7. Xem chi tiết và giới hạn môi trường ở báo cáo finalization.
- README đã được cập nhật; `requirements-lock-py313-windows.txt` snapshot 112 dependency từ Windows Python 3.13.7; `polars` bị loại khỏi `requirements.txt` vì không được dùng trong source/notebook. Cài lock trong venv sạch bị chặn bởi network policy (`WinError 10013`), nên clean-install chưa PASS.
- Raw CSV vẫn LFS tracked; GitHub remote không truy cập được ở lần thử gần nhất; thay đổi tracking/history cần nhóm duyệt. Ba validation prediction CSV trong `results/imbalance/sparkov/` vẫn tracked từ trước; đã thêm ignore rule cho prediction outputs mới, không untrack file cũ.
- **Readiness sau hardening:** vẫn **PARTIALLY READY FOR SPRINT 2** do remote/LFS approval, clean environment installation, tracked row-level prediction policy và chưa có holdout test protocol/results. E4–E10, A/B selection và M1–M4 chưa chạy.

| Lĩnh vực | Trạng thái kỹ thuật local | Bằng chứng chính | Hạn chế hiện tại |
|---|---|---|---|
| Data Engineering | PASS trên artifact local | Pipeline `src/data/pipeline.py`, full suite 94 passed, Parquet và split metadata | Raw CSV vẫn tracked bằng LFS; remote không xác minh được; Parquet không được version-control |
| Behavioral features | PASS local; artifact được khôi phục và validate | `src/features/behavioral.py`, validator, `data/features/behavioral_v1/metadata.json` | Parquet bị ignore/local; cần kênh bàn giao hoặc tái tạo ở consumer |
| Baseline ML | PASS local; model artifacts được tái tạo | validation AP khớp lịch sử; `artifacts/models/{lr,rf,lgbm}.joblib` | Artifacts local/ignored; không có test metrics |
| Imbalance | PASS cho LGBM pilot trên validation | `results/imbalance/sparkov/metrics.csv`, `sample_counts.csv`, tests | Chỉ có LGBM cho ba chiến lược; không có test evaluation |
| Evaluation | IMPLEMENTED, validation artifacts có | `src/evaluation/`, validation metrics, threshold JSON và plots | Threshold được chọn trên validation; chưa xác nhận đánh giá cuối trên test |
| Offline demo | NOT FOUND | `app/` chỉ có `.gitkeep` | Chưa có app/CLI end-to-end fraud score cho người dùng |
| Git handoff | CONDITIONAL/BLOCKED cho remote verification | local `toan` bằng cached `origin/main`; raw tracked LFS | `git ls-remote` không kết nối được GitHub; raw CSV hiện nằm trong Git LFS |

## 2. Phương pháp và trạng thái Git

Kiểm tra trực tiếp gồm Git status/history, source/config/tests, metadata và checksum, schema/count của Parquet, manifest, bảng metrics và artifact đã lưu. Không chạy lại pipeline full, không huấn luyện mô hình, không lấy mẫu lại, không đánh giá trên test, không tải dữ liệu, không stage/commit/push/merge và không thay đổi branch.

```text
Repository root: D:/Khai phá và phân tích dữ liệu/financial-fraud-detection
Branch:          toan
HEAD:            6896b1b72ac8197ab40b58c1ef2f4f6e5e7ec955
origin/main:     6896b1b72ac8197ab40b58c1ef2f4f6e5e7ec955 (local remote-tracking ref)
origin/toan:     3fa094b... (local remote-tracking ref; HEAD ahead 15 commits)
```

`git diff origin/main HEAD` rỗng; `git log HEAD..origin/main` rỗng. Do đó branch `toan` local hiện trùng snapshot cached `origin/main`, không có commit riêng chưa merge so với ref đó. Git log first-parent ghi nhận các merge PR #7 (behavioral features), #8 và #5/#4 (data engineering), #9 (baseline ML), #10 (imbalance), #11 (evaluation). Branch local `main` cũ hơn; không dùng branch đó làm chuẩn trong báo cáo.

**Remote chưa được xác minh qua mạng:** `git ls-remote origin refs/heads/main` thất bại vì không kết nối được `github.com:443`. Vì vậy `origin/main` ở đây chỉ là remote-tracking reference đã cache trên máy; không khẳng định nó là HEAD hiện tại trên GitHub.

Working tree trước khi tạo báo cáo không có modified hoặc staged tracked files. Có **15 file untracked** trong `docs/sprint1_completion/11_*` (log/JSON bằng chứng Arrow cross-version từ lượt làm trước); chúng được giữ nguyên. Báo cáo này là file mới. Không có file nào được stage. Một linked worktree `financial-fraud-detection-sprint1` đã tồn tại trước audit và không bị thay đổi.

Hai raw CSV đang được Git theo dõi bằng LFS (`git lfs ls-files`); checksum local khớp `docs/data_manifest.json`:

| File | Kích thước local | SHA-256 |
|---|---:|---|
| `data/raw/fraudTrain.csv` | 351,238,196 bytes | `fd7139200dbfcbed0b6742bbe05a4f1abce532c4fef20918228a651647a3e75d` |
| `data/raw/fraudTest.csv` | 150,354,339 bytes | `12d553ab19440c752d2531ee1af44bb64f12cc3d3839f1649f19e81c230545f0` |

`.gitattributes` chỉ đặt LFS cho `data/raw/*.csv`; `.gitignore` bỏ qua nội dung raw/processed/splits mới và artifact model. Tuy vậy, ignore rules không untrack file đã được commit. Cả hai CSV vẫn tracked và có thể được đưa xuống từ GitHub LFS. Raw chứa trường danh tính/địa chỉ theo nguồn Sparkov; chỉ số tổng hợp trong báo cáo này không chứa raw row hoặc thông tin định danh.

## 3. Cấu trúc repository thực tế

```text
financial-fraud-detection/
├── src/
│   ├── data/                 # audit, chuẩn hóa, split, EDA, mock, Arrow schema
│   ├── features/             # behavioral features và validator
│   ├── models/               # preprocessing, train, predict, baseline runner
│   ├── imbalance/            # strategies, trainer, experiment runner
│   └── evaluation/           # metrics, threshold, plot, validation runner
├── data/
│   ├── raw/                  # Sparkov CSV, hiện tracked bằng LFS
│   ├── processed/            # Parquet đã tạo local, Git-ignore
│   ├── splits/               # Parquet/manifest/metadata local, Git-ignore
│   └── samples/              # 300 dòng mock tổng hợp và mock manifest
├── configs/                  # schema, split, features, models, imbalance, evaluation
├── notebooks/                # 01_data_understanding.ipynb
├── results/
│   ├── eda/                  # bảng tổng hợp và 10 biểu đồ
│   ├── baseline/sparkov/     # metrics validation
│   ├── imbalance/{mock,sparkov}/
│   ├── evaluation/sparkov/validation/
│   └── features/behavioral_v1/ # chất lượng/EDA aggregate của feature
├── artifacts/                # model .joblib tái tạo local; Git-ignore
├── app/                      # hiện chỉ có .gitkeep; chưa có demo
├── tests/                    # 13 test modules sau hardening
├── docs/                     # contract, reports và handoffs theo thành viên
├── README.md
├── requirements.txt
├── requirements-lock-py313-windows.txt # snapshot 112 package; install chưa verify sạch
├── run_mock_baselines.py   # helper runner for mock experiments
└── .gitignore / .gitattributes
```

Các directory `models/` và `imbalance/` nằm dưới `src/`, không có module top-level cùng tên. `requirements.txt` không pin version; hardening bổ sung `requirements-lock-py313-windows.txt`. Trong workspace hiện có normalized/split/behavioral Parquets và reconstructed model artifacts; chúng đều Git-ignore, không nằm trong clone mới. Behavioral artifacts được tái tạo trong đợt hardening; feature/model outputs cần tạo lại hoặc chuyển qua kênh artifacts được duyệt trên máy khác.

## 4. Kiến trúc và luồng pipeline

```mermaid
flowchart LR
  R[Raw Sparkov CSV] --> A[Data audit]
  A --> P[Normalize and Arrow contract]
  P --> S[Temporal split + manifest]
  P --> E[EDA aggregates]
  S --> F[Behavioral features, past-only]
  S --> B[Baseline preprocessing + LR/RF/LGBM]
  S --> I[Train-only imbalance + LGBM pilot]
  B --> V[Validation predictions]
  I --> V
  V --> T[Validation threshold selection]
  T --> M[Metrics, curves, confusion matrices]
  F -. planned experiment integration .-> B
  M -. locked model/threshold required .-> H[Final test evaluation]
  H -. not evidenced as run .-> O[Offline score/demo]
```

Data pipeline `src.data.pipeline` điều phối audit, preprocessing, split, EDA và mock stages. ML, feature, imbalance và evaluation là các module/runner riêng; không có một app command duy nhất đang dựng từ raw đến giao diện score. Dotted edges biểu thị công việc tích hợp/test đánh giá cuối chưa có bằng chứng artifact ở checkout hiện tại.

### `src/` source inventory

| File | Chức năng, API chính, input → output | Phụ thuộc/module | Owner theo phân công |
|---|---|---|---|
| `src/data/audit.py` | `run_audit`; CSV raw → kiểm tra/schema/count/checksum/timestamp manifest và báo cáo tổng hợp | pandas, CSV; được pipeline gọi | Toàn |
| `src/data/arrow_schema.py` | `load_contract_arrow_schema`, `dataframe_to_arrow_table`; DataFrame + YAML → Arrow schema theo contract | PyYAML, pandas, PyArrow | Toàn |
| `src/data/preprocess.py` | `normalize_frame`, `preprocess`; raw frame/CSV → normalized Parquet và report | audit, Arrow helper, schema | Toàn |
| `src/data/split.py` | `choose_timestamp_cutoff`, `stable_split_hash`, `create_splits`; normalized Parquet → train/validation/test + manifest | audit, Arrow helper, split config | Toàn |
| `src/data/eda.py` | `run_eda`; train Parquet → aggregate tables, figures, EDA report | pandas, matplotlib, seaborn | Toàn |
| `src/data/generate_mock.py` | `generate_mock`; seed/rows-per-split → synthetic CSV và split manifest | pandas, schema conventions | Toàn |
| `src/data/pipeline.py` | `run`, `main`; chọn stage → gọi audit/preprocess/split/EDA/mock | các module `src.data` | Toàn |
| `src/features/behavioral.py` | `build_behavioral_features`; transaction rows + manifest → 10 behavioral fields theo `trans_num` | pandas, numpy, deque; split hash | Trung |
| `src/features/validate_behavioral.py` | `validate`; feature Parquets + metadata → schema/hash/count/invariant check | PyArrow, pandas, behavioral API | Trung |
| `src/models/preprocessing.py` | `load_feature_columns`, `build_preprocessor`; config/X train → imputer/scaler/encoder | sklearn, YAML | Tú |
| `src/models/train.py` | `load_model_config`, `build_model`, `train`; model id/config + X/y → fitted LR/RF/LGBM, elapsed time | sklearn, LightGBM | Tú |
| `src/models/predict.py` | `predict_score`, `prediction_frame`; model + X/IDs/split → fraud score keyed by `trans_num` | numpy, pandas | Tú |
| `src/models/run_baselines.py` | `run`; train/validation Parquet → baseline metrics/predictions/model files | model APIs, split manifest, sklearn | Tú |
| `src/imbalance/strategies.py` | `apply_undersampling`, `apply_oversampling`, `get_class_weight_params`, summary; train X/y → strategy result/parameters | imbalanced-learn, sklearn | Tùng |
| `src/imbalance/trainer.py` | `train_with_imbalance`; model + training data + strategy → fitted estimator and counts | models, strategies | Tùng |
| `src/imbalance/run_imbalance.py` | `_validate_splits`, `_load_dataset`, `run`; split/config → imbalance validation results | models, strategies, split hash | Tùng |
| `src/evaluation/metrics.py` | `evaluate`, `pr_auc`, `confusion_counts`, `threshold_metrics`, `attach_labels`; labels/scores → AP, precision/recall/F1/FPR, counts | sklearn metrics, pandas | Khoa |
| `src/evaluation/threshold.py` | `threshold_curve`, `threshold_for_fpr`, `threshold_max_f1`, `select_threshold`, save/load; validation labels/scores → threshold record | evaluation config, sklearn | Khoa |
| `src/evaluation/plots.py` | PR curve/panels, confusion matrix plotters; prediction/metric data → PNG | matplotlib | Khoa |
| `src/evaluation/run_validation.py` | `run`; prediction files + validation labels/config → validation metrics, selected thresholds, plots | evaluation APIs, model output contract | Khoa |
| `src/models/__init__.py` | Package marker cho APIs huấn luyện/dự đoán | Python imports | Tú |
| `src/imbalance/__init__.py` | Package exports cho strategy/trainer | Python imports | Tùng |
| `src/evaluation/__init__.py` | Package exports cho evaluation APIs | Python imports | Khoa |

Các module không có class chính; API được triển khai bằng function. `run_mock_baselines.py` ở repository root là runner phụ trợ cho mock. Không tìm thấy code ứng dụng trong `app/`.

## 5. Data Engineering — Toàn

### 5.1. Audit dữ liệu nguồn

Hai file có tổng **1,852,394** giao dịch và 23 cột nguồn chung. Các số đếm dưới đây được đối chiếu với `docs/data_manifest.json`; checksum cũng được tính lại trực tiếp trong audit này.

| File nguồn | Dòng | Fraud | Bình thường | Fraud rate | Khoảng timestamp canonical |
|---|---:|---:|---:|---:|---|
| `fraudTrain.csv` | 1,296,675 | 7,506 | 1,289,169 | 0.5789% | 2019-01-01 00:00:18 – 2020-06-21 12:13:37 |
| `fraudTest.csv` | 555,719 | 2,145 | 553,574 | 0.3860% | 2020-06-21 12:14:25 – 2020-12-31 23:59:34 |
| **Tổng** | **1,852,394** | **9,651** | **1,842,743** | **0.5210%** | 2019-01-01 – 2020-12-31 |

Audit ghi nhận cả hai file không có missing, duplicate complete row, duplicate/missing transaction ID, invalid label, timestamp parse error, invalid amount, invalid coordinate hoặc DOB tương lai. Có một timestamp decrease theo thứ tự nguồn ở train; pipeline sắp xếp theo timestamp trước temporal split. Card ID được giữ nguyên dạng string để nhóm lịch sử, không đưa vào baseline model; manifest audit ghi nhận một số ID ngắn hơn 12 chữ số (6,111 train; 2,708 test), nhưng báo cáo không tiết lộ giá trị.

**Canonical time:** `trans_date_trans_time`, parse thành timezone-naive `timestamp[ns]` vì nguồn không khai báo timezone. `unix_time` lệch đúng bảy năm lịch: cộng bảy năm lịch vào epoch seconds diễn giải UTC tái tạo timestamp canonical trên cả 1,852,394 dòng. `unix_time` bị loại khỏi normalized table/model input và chỉ còn trong raw/audit.

### 5.2. Schema, normalization và EDA

`configs/data_schema.yaml` định nghĩa 25 cột, grain một giao dịch, `trans_num` làm khóa join, `cc_num` là entity/history ID, `is_fraud` là target, và `source_dataset` là metadata. Parquet `data/processed/transactions.parquet` hiện có 1,852,394 dòng; schema đọc trực tiếp khớp 25 field contract, gồm Arrow `string` cho text/ID, `timestamp[ns]` timezone-naive, `is_fraud` int8. `first`, `last`, `street`, `Unnamed: 0` và `unix_time` không nằm trong normalized schema. `zip`, `city`, `state`, `cc_num` vẫn được giữ trong normalized table; baseline feature list loại các trường không phù hợp khỏi `X`.

EDA dùng train split và tạo 10 hình cùng aggregate tables tại `results/eda/`. `docs/eda_report.md` là diễn giải; `notebooks/01_data_understanding.ipynb` gọi phần triển khai EDA hiện có. Các báo cáo/lịch sử pipeline ghi notebook hoàn tất 2/2 code cell, nhưng notebook không được chạy lại trong audit này. EDA là thống kê nhóm, không phải kết quả model.

### 5.3. Temporal split và manifest

| Split | Dòng | Fraud | Bình thường | Fraud rate | Khoảng thời gian |
|---|---:|---:|---:|---:|---|
| Train | 1,037,340 | 5,968 | 1,031,372 | 0.5753% | 2019-01-01 00:00:18 – 2020-03-06 07:15:17 |
| Validation | 259,335 | 1,538 | 257,797 | 0.5931% | 2020-03-06 07:16:43 – 2020-06-21 12:13:37 |
| Test | 555,719 | 2,145 | 553,574 | 0.3860% | 2020-06-21 12:14:25 – 2020-12-31 23:59:34 |

`configs/split.yaml` và `data/splits/split_metadata.json` dùng `nearest_row_count`, yêu cầu train khoảng 80% của file fraudTrain, chọn cutoff tại ranh timestamp gần mục tiêu mà không chia các giao dịch đồng timestamp. Phần còn lại của fraudTrain là validation; fraudTest giữ nguyên làm test. Kiểm tra trực tiếp trong audit: manifest có 1,852,394 dòng, hash đúng `aabb7d14153b48bc353dc84d25b624cce1b74f321edb74edfc6138ba08faf5b8`; ID unique/non-null trong từng split và không giao nhau; `max(train) < min(validation) < min(test)`.

Cutoff `2020-03-06T07:16:43`; train kết thúc trước đó lúc `07:15:17`. Split hash chính thức không đổi trong code Arrow fix. Hash lịch sử `70886bb...` đã bị thay bằng `nearest_row_count`; không dùng hash cũ để tái tạo kết quả hiện hành.

### 5.4. Mock, pipeline và test

Mock `data/samples/mock_transactions.csv` có 300 dòng synthetic phân bố trên ba split, đi cùng `mock_split_manifest.csv`. Không phải bản sao Sparkov và không dùng để tuyên bố model performance. `src/data.pipeline` có stages audit, preprocess, split, EDA, all và mock. Các stage không tự tải nguồn; stage có output hiện hữu từ chối ghi đè theo mặc định. Cờ `--force` có thể thay artifact, nên cần sao lưu trước khi dùng.

Lần kiểm toán ban đầu có 12 test modules và 91 test pass. Đợt hardening thêm module integration smoke, nâng tổng số module lên 13; kết quả sau hardening được ghi trong mục “Cập nhật sau hardening” và `Sprint1_Finalization_Report.md`.

### 5.5. Handoff của Toàn và trạng thái dữ liệu

Các đầu vào model có thể lấy local từ `data/splits/{train,validation,test}.parquet` và `split_manifest.parquet`, join bằng `trans_num`. Split files hiện có ở máy này, bị ignore và không được tracked; teammate cần raw CSV đã xác minh cùng lệnh pipeline hoặc kênh chia sẻ artifact có kiểm soát. Raw CSV đang tracked LFS, vì vậy nhận định “raw bị loại khỏi Git” **không đúng với trạng thái hiện tại**.

Handoff contract và hướng dẫn nằm trong `docs/DATA_CONTRACT.md`, `docs/SPRINT1_DATA_HANDOFF.md`, `docs/DATA_READINESS_REPORT.md`, `configs/data_schema.yaml`, `configs/split.yaml` và `configs/base_features.yaml`. Tu dùng input feature + label từ train/validation; Trung dùng normalized rows + manifest; Tùng chỉ resample/reweight train; Khoa nhận prediction keyed `trans_num` cùng split/metadata.

## 6. Feature Engineering — Trung

### Feature set đã triển khai

`src/features/behavioral.py::build_behavioral_features` tạo đúng 10 feature theo card history:

| Nhóm | Feature | Ý nghĩa/logic |
|---|---|---|
| Velocity | `txn_count_1h`, `txn_count_24h`, `txn_count_7d` | Số sự kiện cùng card trong các cửa sổ thời gian trước/current batch; timestamp trùng được xử lý cùng nhóm |
| Amount history | `hist_amt_mean`, `hist_amt_std`, `amt_ratio` | Mean, population standard deviation và amount hiện tại chia mean lịch sử; không có history/mean 0 thì undefined |
| Recency | `txn_recency` | Khoảng cách thời gian tính bằng giây tới event lịch sử gần nhất |
| Novelty | `is_new_merchant`, `is_new_category` | Merchant/category hiện tại chưa xuất hiện trước đó trong lịch sử cùng card |
| Time pattern | `hour_deviation` | Độ lệch giờ theo circular history, undefined nếu hướng vòng tròn không xác định |

Hàm chọn các cột cần thiết, loại target khỏi computation view, sort ổn định theo card/timestamp/ID, xác nhận `trans_num` unique và manifest phủ đủ 1:1. Với mỗi card và timestamp `t`, các feature được tính từ history có thời gian `< t`; mọi event có cùng timestamp được tính trước khi cập nhật history. Do đó label hiện tại/tương lai và giao dịch đồng thời không làm feature cho nhau. `cc_num` chỉ dùng grouping, không phải feature xuất ra.

### Bằng chứng và giới hạn handoff

`tests/test_behavioral_features.py` có fixture cho cửa sổ, bound, thứ tự đầu vào, đổi label, cold-start, tie timestamps, duplicate/missing input và manifest/hash. `src/features/validate_behavioral.py` xác nhận schema, unique IDs, row counts, checksums và invariant. `results/features/behavioral_v1/assessment_summary.json` ghi các check/invariant aggregate đạt, ví dụ 44 nhóm timestamp/88 dòng fixture kiểm tra tie không vi phạm và cold-start 999 card không vi phạm quy tắc missing history.

Source, tests và các bảng/biểu đồ aggregate đã được merge. Ở snapshot kiểm toán ban đầu không tìm thấy `data/features/behavioral_v1/{train,validation,test}.parquet` hoặc `metadata.json`. Trong hardening, builder đã tạo chúng từ input Parquet đã xác minh; `validate_behavioral` PASS với input/output hashes và metadata tại `data/features/behavioral_v1/metadata.json`. Đây là local ignored artifacts; chưa chia sẻ ra máy khác. Handoff hiện **VERIFIED LOCALLY / CONDITIONALLY PORTABLE**.

## 7. Machine Learning — Tú

### Code và contract

`configs/base_features.yaml` định nghĩa 7 numeric features (`amt`, `hour`, `day_of_week`, `month`, `is_weekend`, `age_at_transaction`, `merchant_distance_km`) và 2 categorical (`merchant`, `category`). `trans_num`, `cc_num`, `is_fraud`, `timestamp`, `dob`, `unix_time`, source metadata và identity fields không được đưa vào baseline `X`. `src/models/preprocessing.py` tạo imputer/scaler/one-hot preprocessing; pipeline được fit trên train. `src/models/train.py` hỗ trợ Logistic Regression, Random Forest và LightGBM; `src/models/predict.py` trả score fraud, có khung record `trans_num, model_id, score, split`.

`configs/models/baseline.yaml`: seed 42, validation split, strategy `none`; Logistic Regression max_iter 1000; Random Forest 100 cây, `min_samples_leaf=2`; LightGBM 100 estimator, learning rate 0.05, 15 leaves. Cấu hình/runner và tests có trong `src/models/` và `tests/test_models.py`.

### Baseline validation results

| Model | Feature set | AP (validation) | Train time ghi trong metrics | Seed | Dữ liệu |
|---|---|---:|---:|---:|---|
| Logistic Regression | `baseline_v1` | 0.240788 | 3.00 s | 42 | Sparkov train 1,037,340; validation 259,335 |
| Random Forest | `baseline_v1` | 0.855569 | 179.27 s | 42 | Cùng split/hash |
| LightGBM | `baseline_v1` | **0.880187** | 3.69 s | 42 | Cùng split/hash |

Nguồn: `results/baseline/sparkov/metrics.csv`; metadata bao gồm commit hash lúc chạy và split hash hiện hành. Đây là validation AP (Average Precision), không phải test performance. Các artifact model không có trong `artifacts/` hiện tại; directory chỉ có `.gitkeep`. Không thấy baseline prediction CSV trong checkout hiện tại. Training không được chạy lại trong audit.

## 8. Imbalanced Learning — Tùng

`src/imbalance/strategies.py` triển khai random undersampling, random oversampling và class weights; `trainer.py` áp dụng strategy cho train data. Config chọn sampling strategy 0.1, seed 42; class-weight config cho LR/RF balanced và LGBM `scale_pos_weight: auto`. Validation rows giữ nguyên; `tests/test_imbalance.py` kiểm tra adapters và phần chạy.

Trên Sparkov, bằng chứng hiện có chỉ là LGBM `baseline_v1`, cùng seed/split, validation 259,335 rows:

| Strategy | Số dòng train sau xử lý | Fraud rate train sau xử lý | AP (validation) |
|---|---:|---:|---:|
| Không sampling (baseline) | 1,037,340 | 0.5753% | 0.880187 |
| Undersampling | 65,648 | 9.0909% | 0.866200 |
| Oversampling | 1,134,509 | 9.0909% | 0.870198 |
| Class weight | 1,037,340 | 0.5753% | 0.788807 |

Nguồn: `results/imbalance/sparkov/{sample_counts,metrics}.csv`. Các kết quả không cho thấy improvement AP so với LGBM không sampling trên validation này; không suy ra hiệu quả tổng quát hoặc kết quả holdout. Không có bằng chứng pilot Sparkov cho LR/RF với strategy hoặc behavioral features. Folder `results/imbalance/sparkov/` còn chứa ba prediction CSV theo từng giao dịch (mỗi file khoảng 18 MB), keyed theo transaction; các file này cần được xem là output độ hạt bản ghi và kiểm tra quyền chia sẻ trước khi phát hành ra ngoài nhóm.

## 9. Evaluation — Khoa

`src/evaluation/metrics.py` tính Average Precision/PR-AUC, ROC-AUC tham khảo, precision, recall, F1, FPR và confusion counts; `threshold.py` hỗ trợ `target_fpr` và `max_f1`; config đặt chọn threshold bằng validation với mục tiêu FPR 1%. `run_validation.py` đọc prediction outputs, gắn label theo contract, tạo metrics/thresholds và charts. Tests: `test_evaluation_metrics.py`, `test_evaluation_threshold.py`, `test_evaluation_run_validation.py`.

Validation evidence nằm tại `results/evaluation/sparkov/validation/`: `validation_metrics.csv`, threshold JSON cho LR/RF/LGBM và ba biến thể imbalance, PR curves/confusion matrices. Ví dụ baseline LightGBM tại target FPR 1% có threshold `0.0164093`, FPR `0.009996`, precision `0.3601`, recall `0.9428`, F1 `0.5211` trên 259,335 validation rows (1,538 fraud). Các số này chỉ mô tả điểm vận hành được chọn trên validation. Chưa có bằng chứng threshold đã khóa rồi chạy test holdout; không dùng test để chọn threshold/model.

## 10. Hợp đồng module và handoff

| Cung cấp | Consumer | Input | Output/contract | Vị trí hiện tại | Trạng thái |
|---|---|---|---|---|---|
| Data pipeline (Toàn) | Trung, Tú, Tùng, Khoa | Raw Sparkov + configs | `transactions.parquet`, split Parquets/manifest; join key `trans_num`; split hash | `data/processed/`, `data/splits/` local; contract/docs tracked | PASS local; cross-machine artifacts cần tái tạo |
| Behavioral features (Trung) | Model/evaluation | normalized rows + manifest | 1 row/`trans_num`, 10 features; train/validation/test separate | `src/features/`, `data/features/behavioral_v1/` (output hiện thiếu) | Code/test PASS; artifact CONDITIONAL |
| Models (Tú) | Imbalance, Khoa | train X/y; inference X | fitted estimator/score; prediction frame có ID, model, score, split | `src/models/`; baseline metrics tracked | Interface + validation result có; artifact model thiếu |
| Imbalance (Tùng) | Khoa | train X/y; strategy/config | fitted estimator + counts, validation predictions | `src/imbalance/`, `results/imbalance/` | Có LGBM Sparkov và mock evidence |
| Evaluation (Khoa) | Nhóm | labels + score keyed by ID/split + config | metrics, threshold JSON, curves, confusion charts | `src/evaluation/`, `results/evaluation/` | Validation output có; holdout test chưa xác nhận |

Leakage contract: mọi join theo `trans_num` và one-to-one; `cc_num` chỉ làm entity/history grouping; `is_fraud` không làm feature/history; preprocessing fit trên train; sampling chỉ train; behavioral history chỉ cùng-card thời gian strictly earlier, với timestamp ties thành batch; threshold chọn trên validation và khóa trước test. Không so sánh output từ split hash cũ với split hiện tại nếu chưa tái tạo theo hash mới.

## 11. Kiểm thử, chất lượng và tái lập

### Lệnh kiểm tra đã chạy trong audit

| Lệnh | Kết quả |
|---|---|
| `python --version` | Python 3.13.7 |
| `python -m pip check` | PASS, không có broken requirements |
| `python -m pytest -q -rs` (initial audit snapshot) | **91 passed, 0 failed, 0 skipped** in 36.22 s |
| `python -m compileall -q src tests` | PASS |
| Đọc Parquet/split metadata, tính manifest hash và raw SHA-256 | PASS; hash/count/schema/checksum khớp phần dưới |

Kết quả trên là mốc audit ban đầu. Sau hardening, `python -m pytest -q -rs` đạt **94 passed, 0 failed, 0 skipped trong 25.88 s** trên Python 3.13.7; có một cảnh báo bên thứ ba AnyIO `PytestRemovedIn10Warning`. Repository hiện có 13 file test module. Python 3.11.9 chạy được subset data/behavioral 27 tests; full-suite collection trên môi trường đó bị chặn vì thiếu scikit-learn, SciPy và joblib. Xem `Sprint1_Finalization_Report.md`.

### Schema, IDs, chronology và integrity

- Normalized Parquet: 1,852,394 rows, đúng 25 columns; Arrow strings và timestamp ns đúng contract.
- Mỗi split: số `trans_num` unique bằng row count; null ID 0; pairwise ID intersection bằng 0.
- Manifest: 1,852,394 dòng; hash tính lại khớp metadata và config: `aabb7d14153b48bc353dc84d25b624cce1b74f321edb74edfc6138ba08faf5b8`.
- Chronology: `2020-03-06 07:15:17` < `2020-03-06 07:16:43`; validation kết thúc `2020-06-21 12:13:37` < test bắt đầu `2020-06-21 12:14:25`.
- Raw SHA-256 đọc trực tiếp khớp cả `docs/data_manifest.json` và `configs/split.yaml`; không tải hoặc chỉnh sửa raw.
- Cross-version Arrow fix được lưu ở `docs/sprint1_completion/09_FINAL_SCHEMA_FIX.md` và `11_CROSS_VERSION_ARROW_COMPATIBILITY.md`. Trong hardening hiện tại, Python 3.11.9/pandas 3.1.1/PyArrow 26.0.1 chạy subset data/behavioral 27 passed; full suite không thu thập được do dependency ML thiếu. Python 3.13.7/pandas 2.2.3/PyArrow 22.0.0 chạy full suite 94 passed.

### Khả năng tái lập và các giới hạn đã biết

Đã thêm `requirements-lock-py313-windows.txt` (snapshot 112 packages cho Windows/Python 3.13.7), nhưng chưa chứng minh clean install vì truy cập package index bị chặn (`WinError 10013`). Đây không phải lock portable/cross-platform. Báo cáo feature-validation cũ có ghi Python 3.14.4/pandas 3.1.1/PyArrow 26.0.1. Cross-version Arrow logs ghi chênh lệch floating point nhỏ ở coordinate/derived-distance; ID, timestamps, labels và split assignment không đổi. Cần lưu ý khi so checksum Parquet giữa environments.

Trong đợt hardening, behavioral generation và ba baseline được chạy lại có kiểm soát vào output path local; không chạy full data pipeline, imbalance experiments, notebook, validation runner hay holdout test. Chi tiết provenance nằm trong `Sprint1_Finalization_Report.md`.

## 12. Đối chiếu kế hoạch Sprint 1

Trạng thái bên dưới chỉ đánh giá bằng chứng kỹ thuật trong repository local, không thay cho reviewer/group acceptance. `COMPLETED` nghĩa là có code và test/output phù hợp; các artifact không còn trên máy được đánh dấu riêng.

| STT | Thành viên | Nhiệm vụ theo kế hoạch | Kết quả thực tế/bằng chứng | Trạng thái | Ghi chú |
|---:|---|---|---|---|---|
| T01 | Toàn | Nạp và audit 2 CSV | `docs/data_manifest.json`, `src/data/audit.py`, checksum/row audit | COMPLETED | CSV local và LFS tracked |
| T02 | Toàn | EDA amount/category/time | `src/data/eda.py`, notebook, `results/eda/`, report | COMPLETED | Aggregate trên train |
| T03 | Toàn | Normalize IDs/schema, timestamp | `src/data/preprocess.py`, YAML contract, integration tests | COMPLETED | `unix_time` loại khỏi normalized |
| T04 | Toàn | Temporal train/val/test, manifest, Parquet | `split.py`, local outputs, metadata/hash, tests | COMPLETED | Local artifact; không tracked |
| T05 | Toàn | Pipeline, requirements, setup, mock | CLI stages, `requirements.txt`, 300-row fixture, README | COMPLETED | README chưa phản ánh đủ module mới |
| T06 | Toàn | Test IDs/chronology/schema | 91 tests; ID/hash/time checks | COMPLETED | Không bao gồm remote server verification |
| T07 | Toàn | Handoff raw an toàn khỏi Git | `git lfs ls-files` cho thấy hai CSV tracked | PARTIAL | Vấn đề policy/remote còn tồn tại |
| T08 | Trung | Thiết kế ≥10 behavioral features | Feature dictionary và code có 10 feature | COMPLETED | Metrics là history-only theo design |
| T09 | Trung | Rolling counts, amounts, ratio, recency, novelty/time | `build_behavioral_features` và unit tests | COMPLETED | 1h/24h/7d, tie batching |
| T10 | Trung | Rolling history theo card/cold-start/same timestamp | Code và behavioral tests/assessment summary | COMPLETED | Online lateness/watermark chưa phải service |
| T11 | Trung | Feature dictionary và dataset join 1:1 | `docs/trung/*`, validator kiểm ID/manifest/hash | COMPLETED | Có bằng chứng run trước |
| T12 | Trung | Feature output/Parquet handoff hiện có | Hardening tạo 3 Parquet + metadata; validator PASS | COMPLETED | Có local; cross-machine artifact share chưa xác nhận |
| T13 | Trung | Leakage/cold-start/tie tests | `tests/test_behavioral_features.py` chạy trong full suite | COMPLETED | Full suite pass |
| T14 | Tú | Train/predict API và preprocessing train-only | `src/models/{train,predict,preprocessing}.py`, tests | COMPLETED | Interface đã có |
| T15 | Tú | LR/RF/LGBM baseline trên validation | `results/baseline/sparkov/metrics.csv`, 3 models | COMPLETED | `baseline_v1`, seed 42 |
| T16 | Tú | Model config, seed, timing, prediction contract | config + metrics metadata | COMPLETED | Baseline model binaries/prediction CSV không có local |
| T17 | Tú | Unit/smoke tests cho train/predict | `tests/test_models.py`; full suite | COMPLETED | Không train lại trong audit |
| T18 | Tú | Tái sử dụng model artifacts/reproduce | Hardening tái huấn luyện 3 model; save/load predictions khớp | COMPLETED | Local ignored; không có holdout test evaluation |
| T19 | Tùng | Undersampling, oversampling, class weight | `src/imbalance/strategies.py` + YAML | COMPLETED | Cấu hình hiện có |
| T20 | Tùng | Adapter/trainer interface | `src/imbalance/trainer.py`, runner | COMPLETED | Kết nối model APIs |
| T21 | Tùng | Test ba adapter và chỉ tác động train | `tests/test_imbalance.py`, split guards | COMPLETED | Full suite pass |
| T22 | Tùng | Bảng sample counts trước/sau | `results/imbalance/sparkov/sample_counts.csv` | COMPLETED | LGBM strategy |
| T23 | Tùng | Ít nhất một Sparkov pilot trên validation | `metrics.csv`, ba strategy LGBM | COMPLETED | Không có test evaluation |
| T24 | Tùng | Giữ nguyên validation/test distribution | Runner giữ validation gốc; metrics có 259,335 rows | COMPLETED | Xem validator/code |
| T25 | Khoa | Evaluator và metric AP/precision/recall/F1/FPR | `src/evaluation/metrics.py`, metrics tests | COMPLETED | AP chính |
| T26 | Khoa | Threshold chọn từ validation | YAML target FPR 1%, threshold JSON | COMPLETED | Không chứng minh đã khóa trước test |
| T27 | Khoa | Confusion matrix và PR curves | PNG trong validation result folder | COMPLETED | Validation artifacts |
| T28 | Khoa | Bảng 3 baseline validation | `validation_metrics.csv` có LR/RF/LGBM | COMPLETED | Không có holdout test metrics |
| T29 | Khoa | Evaluation tests và output template | 3 evaluation test modules, CSV/JSON outputs | COMPLETED | 91 tests pass |
| T30 | Khoa | Kiểm soát test leakage trong chọn threshold | Code/config chỉ đọc validation để chọn | COMPLETED | Cần quy trình khóa threshold trước test |

**Tổng sau hardening theo các mục kiểm chứng ở bảng:** 30 mục; 29 `COMPLETED`, 1 `PARTIAL`, 0 `BLOCKED`, 0 `NOT FOUND`. Tỷ lệ mục hoàn thành kỹ thuật = 29/30 = **96.7%**, với mỗi mục có trọng số ngang nhau. Đây không phải điểm chất lượng/đánh giá cá nhân hoặc nghiệm thu chính thức. Approval LFS/row-level outputs, remote freshness và clean-install là dependency ngoài các mục implementation này và vẫn mở.

| Thành viên | Completed | Partial | Tổng mục | Tỷ lệ completed theo mục |
|---|---:|---:|---:|---:|
| Toàn | 6 | 1 | 7 | 85.7% |
| Trung | 6 | 0 | 6 | 100.0% |
| Tú | 5 | 0 | 5 | 100.0% |
| Tùng | 6 | 0 | 6 | 100.0% |
| Khoa | 6 | 0 | 6 | 100.0% |

## 13. Điều kiện sẵn sàng Sprint 2

| Gate | Trạng thái | Lý do |
|---|---|---|
| G0: data/contract/split đọc được và đã kiểm chứng | PASS local | schema, checksum, manifest/hash, chronology, tests |
| G1: behavioral feature + baseline + imbalance validation run | PARTIAL | baseline/imbalance validation có và behavioral artifacts đã tạo; chưa chạy model comparison Sparkov có behavioral features |
| Module integration smoke trên mock | PASS | test mới chạy Arrow/schema, behavioral join, model train/predict, validation evaluation/threshold và model save/load; test split mock không được chấm điểm |
| baseline 3 model validation | PASS | metrics đã lưu; không phải test score |
| test split giữ độc lập cho đánh giá cuối | PENDING | Không thấy test-result artifact; cần khóa model/threshold rồi mới đánh giá |
| module artifacts dùng được trên máy khác | PARTIAL | lock snapshot có; pip install vào clean venv bị chặn bởi network; Parquets/models ignored |
| Git/remote handoff an toàn | BLOCKED | raw CSV LFS tracked, GitHub remote không truy cập được để xác minh |
| offline demo fraud score | NOT FOUND | `app/` chỉ có `.gitkeep` |

**Kết luận sau hardening:** **PARTIALLY READY FOR SPRINT 2**. Behavioral artifacts và local baseline models/predictions đã khôi phục; synthetic module-integration smoke PASS. Trước khi thí nghiệm Sparkov có behavioral features, cần xác nhận artifacts dùng đúng trên cùng machine/hash/config, chốt remote/LFS data handoff, clean environment và review policy cho row-level outputs. Holdout test vẫn phải để dành đến sau khi khóa model/threshold.

## 14. Hướng dẫn tái lập

Các lệnh bên dưới dựa vào entry point/config hiện có. Chúng không được chạy lại trong audit này. Nguồn raw phải được cấp quyền và xác minh checksum trước; tạo backup nếu output path đã tồn tại. Tránh `--force` trừ khi chủ động muốn thay artifact.

### Windows PowerShell: môi trường và data

```powershell
$repoRoot = 'C:\path\to\financial-fraud-detection'; Set-Location $repoRoot
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip check

Get-FileHash data/raw/fraudTrain.csv -Algorithm SHA256
Get-FileHash data/raw/fraudTest.csv -Algorithm SHA256

python -m src.data.pipeline --stage audit
python -m src.data.pipeline --stage preprocess
python -m src.data.pipeline --stage split
python -m src.data.pipeline --stage eda
# Hoặc dùng một lệnh all thay cho bốn stage ở trên:
# python -m src.data.pipeline --stage all
# Mock là stage riêng, tùy chọn:
python -m src.data.pipeline --stage mock
python -m src.features.behavioral
python -m src.features.validate_behavioral
python -m pytest -q -rs
python -m compileall -q src tests
```

`--stage all` runs data stages; mock is its own stage and should not be mistaken for a Sparkov pipeline. Use either `--stage all` or the individual audit/preprocess/split/EDA commands, not both in sequence against the same output paths. Review the CLI’s overwrite behavior and existing outputs before rerunning any stage. Feature generation expects normalized Parquet and split manifest; behavioral output is under ignored `data/features/behavioral_v1/` by default.

### Experiment commands (chưa chạy lại trong audit)

Repository has module entry points `python -m src.models.run_baselines`, `python -m src.imbalance.run_imbalance`, and `python -m src.evaluation.run_validation`. These runners write results/artifacts under repository defaults; inspect their CLI/config and destination files before execution to prevent overwriting prior results. No training, resampling or evaluation is needed merely to run unit tests.

## 15. Handoff và việc tiếp theo của Toàn

### Dependency/sequence đề xuất

| Thứ tự | Việc | Có thể bắt đầu độc lập? | Cần bàn giao/phê duyệt |
|---:|---|---|---|
| 1 | Chốt quyền truy cập raw, LFS và remote ref; xác nhận checksum/split hash chung | Có thể bắt đầu ngay | Chủ repository/nhóm quyết định xử lý history/LFS; không sửa history trước approval |
| 2 | Xác minh data/behavioral artifacts, baseline config và seed trên cùng input | Sau bước 1 | Toàn/Trung/Tú đối chiếu hashes và schema |
| 3 | Chạy E1–E3: LR/RF/LGBM trên original features | Sau bước 2 | Validation only; ghi run manifest |
| 4 | Chạy E4–E6: ba model trên original + behavioral features | Sau bước 2 | Giữ nguyên seed/config/split để so sánh |
| 5 | Chọn model A theo validation của E4–E6 | Sau bước 4 | Khoa xác nhận metric và quy tắc tie-break; không xem test |
| 6 | Chạy E7–E9: A + original/behavioral features với Under/Over/Weight | Sau bước 5 | Tùng xác nhận sampling train-only và counts |
| 7 | Chọn strategy B theo validation | Sau bước 6 | Không chọn bằng test |
| 8 | Chạy E10: A với original features và B | Sau bước 7 | Lưu config, seed, split hash, prediction/metric provenance |
| 9 | Hoàn thiện ablation M1–M4 | Sau E1–E10 | Cùng protocol, không tuning ngoài kế hoạch |
| 10 | Khóa model/config/threshold rồi đánh giá holdout test theo protocol đã duyệt | Sau bước 9 | Chỉ đánh giá cuối; không quay lại chọn dựa trên test |
| 11 | Tạo offline CLI/notebook demo và log end-to-end trên mẫu cố định | Song song sau khi interface ổn định | Toàn tích hợp; chưa làm UI/web |
| 12 | Rà soát artifact sharing, README và clean-machine reproducibility | Trước nghiệm thu | Không commit raw, Parquet, model lớn hoặc row-level score ngoài chính sách |

### Việc Toàn đã có thể dùng

- `src/data.pipeline` với schema/split config và raw checksum manifest.
- Data contract, `trans_num` join key, split manifest/hash và các Parquet local hiện tại.
- Mock synthetic cố định, test fixture, EDA summary và pipeline logs cũ.
- Cross-version Arrow helper/tests để bảo đảm Arrow `string` theo contract.

### Việc Toàn nên làm trong Sprint 2

1. Bắt đầu bằng xác minh LFS/remote và đường chuyển input mà không ghi raw trực tiếp vào lịch sử code; bảo đảm mọi thành viên dùng cùng raw checksums và split hash.
2. Xây bước orchestrator kiểm schema/hash/count/ID ngay giữa data → behavioral features → model/evaluation; không chỉ dựa vào file có tồn tại.
3. Chuyển behavioral artifacts đã validate qua artifact channel được duyệt hoặc tái tạo trên máy consumer bằng cùng input hash và môi trường.
4. Tích hợp CLI/demo offline trên synthetic fixture đã cố định. Output score phải có transaction key, model ID, threshold/version và split context; không đưa identity columns vào model features.
5. Thêm run manifest cho experiments: commit, timestamp, environment, seed, feature set, strategy, train/validation rows, split hash, config và output hashes.
6. Duy trì `README.md` khớp modules/results hiện hành; đợt hardening đã sửa nội dung data-only cũ và thêm run/setup/handoff guidance.
7. Đưa ra đề xuất rõ ràng cho model files, row-level prediction CSVs, local Parquet và raw LFS: nơi lưu, ai được truy cập, retention, cách restore. Không thay đổi history/tracking nếu chưa có quyết định nhóm.

## 16. Hạn chế, rủi ro và kết luận

- **Sparkov là dữ liệu mô phỏng**, không phải dữ liệu ngân hàng thực. Kết quả không chứng minh khả năng phát hiện gian lận ngoài thực tế hoặc độ ổn định trước dịch chuyển phân phối.
- Currency và timezone của nguồn không được xác định; canonical timestamp vì vậy timezone-naive. Không diễn giải `merchant_distance_km` là quãng đường di chuyển thực tế.
- `unix_time` sai lệch bảy năm lịch; không sử dụng làm feature/timestamp.
- Fraud prevalence thấp (~0.52% tổng thể) và thay đổi theo source/split. AP/threshold metrics phụ thuộc prevalence và threshold; validation metric không phải test/generalization result.
- Card ID có các giá trị ngắn khác quy cách phổ biến; giữ nguyên để grouping, loại khỏi model. Normalized table vẫn chứa `cc_num`, `zip`, `city`, `state`; chúng không thuộc baseline feature list. Raw chứa tên/địa chỉ nguồn và tracked bằng LFS.
- Ba output `results/imbalance/sparkov/*_predictions.csv` là dữ liệu theo từng giao dịch; xem xét access/privacy trước khi chia sẻ repository rộng hơn.
- Parquet processed/splits, behavioral Parquet và model artifacts hiện có trên working copy này nhưng đều local/Git-ignored; fresh clone không có chúng và cần đường dẫn artifact được duyệt hoặc tái tạo.
- Dependency snapshot Windows/Python 3.13 đã tạo nhưng clean install chưa xác minh do network restriction. Full suite pass trên Python 3.13; Python 3.11 chỉ xác minh subset 27 tests, không phải full suite.
- GitHub không truy cập được trong audit; remote `main` freshness, LFS object availability phía server và khả năng clone sạch chưa xác nhận.
- Không tìm thấy offline application; chưa có bằng chứng end-to-end demo nhận giao dịch và trả fraud score.
- During hardening, behavioral generation and three baselines were rerun to controlled local output paths. The full data pipeline, imbalance experiments, notebook, validation runner, and holdout test were not run. See `Sprint1_Finalization_Report.md` for provenance.

### Checklist kết thúc Sprint 1 theo snapshot local

- [x] Data audit, canonical time, schema contract, mock dataset và temporal split có code/test/artifact local.
- [x] Baseline LR/RF/LGBM có kết quả validation và config/seed/split hash.
- [x] Behavioral feature source, dictionary, tests và aggregate quality evidence có.
- [x] Imbalance adapters và LGBM validation pilot có.
- [x] Evaluation metrics, threshold records, plots và tests có.
- [x] Full local test suite sau hardening: 94 passed, 0 failed, 0 skipped trên Python 3.13.7.
- [ ] Raw Git/LFS policy và GitHub branch freshness được xác minh/chốt.
- [x] Behavioral Parquet artifacts local được tạo và validator PASS; [ ] chia sẻ qua artifact channel hoặc tái tạo ở consumer.
- [ ] Holdout test evaluation được thực hiện sau khi model/threshold khóa.
- [ ] Offline demo và end-to-end clean-machine reproduction được kiểm chứng.
- [ ] Nhóm reviewer xác nhận nghiệm thu Sprint 1 chính thức.

### Kết luận

Về kỹ thuật local, Sprint 1 có data/contract/split được kiểm chứng, behavioral artifacts validated, ba baseline model artifacts được tái tạo và synthetic integration smoke. Full suite hiện tại đạt 94 passed. Behavioral/model artifacts và processed Parquet chỉ có trên máy, không nằm trong Git. Raw vẫn LFS-tracked; remote chưa xác minh; clean install chưa kiểm chứng; row-level predictions hiện có cần chính sách chia sẻ; offline demo và holdout test protocol còn thiếu. Trạng thái là **PARTIALLY READY FOR SPRINT 2**; chưa phải nghiệm thu chính thức.
