
# BÁO CÁO SPRINT 2 – HUẤN LUYỆN MÔ HÌNH VỚI BEHAVIORAL FEATURES

## 1. Mục tiêu

Đánh giá hiệu quả của việc bổ sung 10 đặc trưng hành vi
(Behavioral Features) vào tập đặc trưng cơ sở của Sprint 1
thông qua ba thí nghiệm E4, E5 và E6 trên bộ dữ liệu Sparkov.

So sánh hiệu năng của ba mô hình trước và sau khi bổ sung
đặc trưng hành vi trong cùng điều kiện thực nghiệm.

## 2. Thiết lập thực nghiệm

- Bộ dữ liệu: Sparkov.
- Tập đặc trưng: behavioral_v1.
- Số đặc trưng cơ sở: 9.
- Số đặc trưng hành vi bổ sung: 10.
- Tổng số đặc trưng đầu vào: 19.
- Đặc trưng dạng số: 17.
- Đặc trưng phân loại: 2.
- Random seed: 42.
- Phương pháp lấy mẫu: none (không tái lấy mẫu).
- Tập đánh giá: Validation.
- Chỉ số đánh giá chính: Average Precision (AP).
- Hyperparameters: giữ nguyên so với Sprint 1.

### 2.1. Phân chia dữ liệu

| Tập dữ liệu | Số giao dịch | Số giao dịch gian lận |
|---|---:|---:|
| Train | 1.037.340 | 5.968 |
| Validation | 259.335 | 1.538 |

Split hash đã được nhóm phê duyệt:

`aabb7d14153b48bc353dc84d25b624cce1b74f321edb74edfc6138ba08faf5b8`

Giữ nguyên cách phân chia dữ liệu theo thời gian của Sprint 1
để đảm bảo tính nhất quán khi so sánh kết quả.

Không sử dụng tập test để huấn luyện, lựa chọn mô hình
hoặc xác định ngưỡng phân loại.

### 2.2. Cấu hình mô hình

| Mô hình | Hyperparameters |
|---|---|
| Logistic Regression | max_iter=1000, random_state=42 |
| Random Forest | n_estimators=100, min_samples_leaf=2, n_jobs=-1, random_state=42 |
| LightGBM | n_estimators=100, learning_rate=0.05, num_leaves=15, n_jobs=4, random_state=42, verbosity=-1 |

## 3. Triển khai

### 3.1. Các file được bổ sung

- `configs/models/behavioral.yaml`: cấu hình thực nghiệm.
- `src/models/run_behavioral.py`: chương trình huấn luyện
  và đánh giá E4–E6.
- `tests/test_behavioral_models.py`: kiểm thử mô hình
  và cấu hình thực nghiệm.

Tái sử dụng các module đã xây dựng trong Sprint 1:

- `src/models/train.py`
- `src/models/preprocessing.py`
- `src/models/predict.py`

Sử dụng hàm `prepare_split()` trong
`src/features/sprint2_integration.py` để tích hợp
các đặc trưng hành vi vào dữ liệu đầu vào của mô hình.

Quá trình tích hợp sử dụng trans_num làm khóa liên kết,
đảm bảo không thiếu, không trùng lặp và giữ nguyên
thứ tự giao dịch.

### 3.2. Quy trình tiền xử lý

Đối với đặc trưng dạng số:

- Xử lý giá trị thiếu bằng SimpleImputer với median.
- Chuẩn hóa dữ liệu bằng StandardScaler.

Đối với đặc trưng phân loại:

- Thay thế giá trị thiếu bằng __MISSING__.
- Mã hóa bằng OneHotEncoder.
- Sử dụng handle_unknown="ignore" để xử lý các giá trị
  phân loại chưa xuất hiện trong tập train.

Toàn bộ bộ tiền xử lý và mô hình chỉ được fit trên
tập train nhằm tránh rò rỉ dữ liệu (Data Leakage).

## 4. Các đặc trưng hành vi

| STT | Tên đặc trưng | Ý nghĩa |
|---:|---|---|
| 1 | txn_count_1h | Số giao dịch trong 1 giờ trước đó |
| 2 | txn_count_24h | Số giao dịch trong 24 giờ trước đó |
| 3 | txn_count_7d | Số giao dịch trong 7 ngày trước đó |
| 4 | hist_amt_mean | Giá trị giao dịch trung bình trong lịch sử |
| 5 | hist_amt_std | Độ lệch chuẩn giá trị giao dịch trong lịch sử |
| 6 | amt_ratio | Tỷ lệ giá trị giao dịch hiện tại so với mức trung bình lịch sử |
| 7 | txn_recency | Khoảng thời gian kể từ giao dịch gần nhất |
| 8 | is_new_merchant | Chỉ báo đơn vị bán hàng mới |
| 9 | is_new_category | Chỉ báo danh mục giao dịch mới |
| 10 | hour_deviation | Độ lệch thời điểm giao dịch so với thói quen lịch sử |

Các đặc trưng hành vi được kết hợp với 9 đặc trưng
cơ sở, tạo thành tập 19 đặc trưng đầu vào.

Những thống kê lịch sử chưa xác định được giữ nguyên
dưới dạng NaN cho đến bước tiền xử lý.

Không sử dụng thông tin giao dịch trong tương lai
để xây dựng đặc trưng cho giao dịch hiện tại.

## 5. Kết quả thực nghiệm

### 5.1. Kết quả Sprint 1 và Sprint 2

| Thí nghiệm | Mô hình | Tập đặc trưng | Validation AP | Thời gian fit (s) |
|---|---|---|---:|---:|
| E1 | Logistic Regression | baseline_v1 | 0.240788 | 3.00 |
| E2 | Random Forest | baseline_v1 | 0.855569 | 179.27 |
| E3 | LightGBM | baseline_v1 | 0.880187 | 3.69 |
| E4 | Logistic Regression | behavioral_v1 | 0.371943 | 5.63 |
| E5 | Random Forest | behavioral_v1 | 0.874862 | 203.80 |
| E6 | LightGBM | behavioral_v1 | 0.895090 | 6.36 |

### 5.2. Mức độ cải thiện

| Mô hình | AP Sprint 1 | AP Sprint 2 | Chênh lệch AP | Cải thiện tương đối |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.240788 | 0.371943 | +0.131155 | +54.47% |
| Random Forest | 0.855569 | 0.874862 | +0.019293 | +2.25% |
| LightGBM | 0.880187 | 0.895090 | +0.014903 | +1.69% |

### 5.3. Nhận xét

Cả ba mô hình đều đạt Average Precision cao hơn
sau khi bổ sung 10 đặc trưng hành vi.

Logistic Regression có mức cải thiện lớn nhất,
với AP tăng từ 0.240788 lên 0.371943, tương ứng
mức tăng tương đối 54.47%.

Random Forest đạt AP 0.874862, cải thiện 2.25%
so với kết quả Sprint 1.

LightGBM đạt AP 0.895090, cao nhất trong sáu
thí nghiệm E1–E6. Đồng thời, thời gian huấn luyện
chỉ khoảng 6.36 giây, nhanh hơn khoảng 32 lần
so với Random Forest trong Sprint 2.

Kết quả cho thấy việc bổ sung các đặc trưng hành vi
giúp cải thiện khả năng xếp hạng giao dịch gian lận
trên tập validation.

Tuy nhiên, cần thực hiện Feature Importance để
xác định mức độ đóng góp của từng đặc trưng.

### 5.4. Chi phí huấn luyện

| Mô hình | Sprint 1 (s) | Sprint 2 (s) |
|---|---:|---:|
| Logistic Regression | 3.00 | 5.63 |
| Random Forest | 179.27 | 203.80 |
| LightGBM | 3.69 | 6.36 |
| Tổng thời gian fit | 185.96 | 215.79 |

Việc bổ sung đặc trưng làm tăng thời gian huấn luyện,
tuy nhiên cả ba mô hình vẫn có thể huấn luyện thành công
trên máy cá nhân bằng CPU.

Thời gian trên chỉ bao gồm quá trình fit pipeline,
không bao gồm toàn bộ thời gian đọc dữ liệu,
kiểm tra dữ liệu và lưu kết quả.

## 6. Kiểm thử và xác minh kết quả

| Hạng mục kiểm tra | Kết quả |
|---|---|
| Kiểm tra cấu hình thực nghiệm | PASS |
| Kiểm tra hyperparameters | PASS |
| Kiểm tra Behavioral Features | PASS |
| Kiểm tra Data Contract | PASS |
| Kiểm tra split hash | PASS |
| Kiểm tra tích hợp dữ liệu | PASS |
| Unit Tests mô hình | 14/14 PASS |
| Regression Tests toàn dự án | 211/211 PASS |
| Kiểm tra checksum mô hình | PASS |
| Kiểm tra checksum predictions | PASS |
| Kiểm tra checksum config và metrics | PASS |
| Load lại mô hình đã lưu | PASS |
| Kiểm tra số lượng đặc trưng | 19/19 |
| Kiểm tra tính duy nhất của transaction ID | PASS |
| Kiểm tra độ bao phủ tập validation | PASS |
| Tính lại Average Precision độc lập | PASS |

Mỗi file predictions chứa đúng 259.335 giao dịch
thuộc tập validation, không thiếu hoặc trùng transaction ID.

Kết quả Average Precision được tính lại độc lập từ
predictions và nhãn thực tế, khớp với metrics.csv.

Toàn bộ 211 test của repository đều thành công.
Có một cảnh báo Pandas deprecation trong bộ kiểm thử
Behavioral Features, không ảnh hưởng đến kết quả.

## 7. Khả năng tái lập thực nghiệm

Source commit:

`8028317f5b6eea78fc48198851df15c81e64d28e`

Working tree không có thay đổi chưa commit tại thời điểm
bắt đầu huấn luyện.

### 7.1. Môi trường thực nghiệm

| Thành phần | Phiên bản |
|---|---|
| Python | 3.11.9 |
| pandas | 3.1.1 |
| NumPy | 2.4.6 |
| PyArrow | 26.0.1 |
| scikit-learn | 1.9.1 |
| LightGBM | 4.7.0 |
| joblib | 1.6.0 |

### 7.2. Lệnh thực thi

Kiểm tra cấu hình và dữ liệu:

    python -m src.models.run_behavioral --check-only

Huấn luyện E4–E6:

    python -m src.models.run_behavioral

Chạy Unit Tests:

    python -m pytest tests/test_behavioral_models.py -v

Chạy toàn bộ Regression Tests:

    python -m pytest -q

Runner từ chối ghi đè lên thư mục kết quả không rỗng.
Khi tái lập thực nghiệm, sử dụng thư mục đầu ra riêng
thông qua --output-dir và --artifact-dir.

## 8. Kết quả đầu ra và bàn giao

### 8.1. Kết quả lưu trên GitHub

- `results/behavioral/sparkov/metrics.csv`
- `results/behavioral/sparkov/run_metadata.json`

### 8.2. Mô hình đã huấn luyện

- `artifacts/models/behavioral/lr.joblib`
- `artifacts/models/behavioral/rf.joblib`
- `artifacts/models/behavioral/lgbm.joblib`

Mỗi file mô hình chứa toàn bộ fitted pipeline,
bao gồm bộ tiền xử lý và bộ phân loại.

### 8.3. Kết quả dự đoán trên tập validation

- `results/behavioral/sparkov/lr_predictions.csv`
- `results/behavioral/sparkov/rf_predictions.csv`
- `results/behavioral/sparkov/lgbm_predictions.csv`

### 8.4. Metadata thực nghiệm

File run_metadata.json lưu các thông tin:

- Experiment ID.
- Random seed.
- Feature order.
- Tên đặc trưng sau tiền xử lý.
- Split hash.
- Source commit.
- Model checksum.
- Prediction checksum.
- Configuration checksum.
- Phiên bản thư viện.
- Thông tin nguồn gốc dữ liệu.

Các file mô hình và predictions có dung lượng lớn,
được loại trừ khỏi Git thông qua .gitignore và sẽ
được bàn giao riêng cho các thành viên trong nhóm.

### 8.5. Nội dung bàn giao

| Thành viên | Nội dung |
|---|---|
| Trung | Fitted models, preprocessing mapping và metadata phục vụ Feature Importance |
| Khoa | Validation predictions, metrics và split hash phục vụ đánh giá mô hình |
| Tùng | Cấu hình và kết quả E4–E6 phục vụ thí nghiệm xử lý mất cân bằng dữ liệu |
| Toàn | Model metadata và cấu trúc đặc trưng đầu vào phục vụ tích hợp hệ thống |

### 8.6. Sprint 2 review handoff

Extract the handoff ZIP at the repository root. Keep the three fitted
pipelines, three validation prediction CSVs, `metrics.csv`, and
`run_metadata.json` together at their archived paths. Resolve relative model
paths from the repository root. The ZIP contains the model artifacts, both
feature and experiment configs, and this report. Obtain Sparkov inputs
separately from the approved team artifacts.

Use the historical model environment from section 7.1 when loading the
joblib pipelines. In particular, match Python 3.11.9, scikit-learn 1.9.1,
LightGBM 4.7.0, joblib 1.6.0, NumPy 2.4.6, pandas 3.1.1, and PyArrow 26.0.1.
Check the active interpreter and package versions against
`run_metadata.json` before loading models. The repository's separate
Python 3.13 Windows lock targets the general project environment.

For the full data check, obtain `data/processed/transactions.parquet`,
`data/splits/{train,validation,test,split_manifest}.parquet`,
`data/splits/split_metadata.json`, and
`data/features/behavioral_v1/{train,validation,test}.parquet` plus its
`metadata.json`. Run `python -m src.models.run_behavioral --check-only`
from the repository root. It checks the physical source SHA-256s against
feature metadata, the approved split hash, and train/validation fraud counts
of 5,968 and 1,538. Keep data inputs read-only during the check and model
runs. Historical metadata retains the original fit commit, working-tree
status, versions, and hashes. New runs record the verified input digests.

- **Trung** should use the three joblib pipelines, `run_metadata.json` and
  its transformed feature names, both configs, and validation predictions
  and metrics. For feature importance that needs validation rows, join the
  processed transactions, split manifest, and behavioral validation
  Parquet via `prepare_split`. Use the 19 inputs in metadata order and
  the fitted preprocessor. Join predictions and labels by `trans_num`.
- **Khoa** should use `data/splits/validation.parquet` for labels and the
  three behavioral prediction files explicitly. Keep the adjacent
  `metrics.csv` for evaluator provenance. Run the command below with a
  fresh results directory. E1–E3 use the same prediction filenames and run
  IDs, so evaluate those in a separate invocation and output directory.
  Select thresholds using validation only.
- **Tung** should use `configs/models/behavioral.yaml`,
  `configs/base_features.yaml`, the full checked data inputs, and the
  E4–E6 metrics and metadata as the no-resampling reference. The existing
  `src.imbalance.run_imbalance` reads baseline train/validation split
  Parquets and uses the nine baseline columns. Its `--feature-set` flag
  changes the metrics label only. A behavioral imbalance run needs an
  integration change in the imbalance module to prepare all 19 features,
  fit or resample on train only, and score untouched validation in a
  separate destination. The current runner emits predictions, metrics, and
  sample counts.
- **Toan** should use the joblib pipeline, metadata, and both configs for
  integration, along with the full checked data inputs for a preflight.
  Prepare features in `feature_order`, keep `trans_num` as a separate
  string join key, and select class `1` via the fitted classifier's
  `classes_` when generating scores. Use `--check-only` for source
  validation and the archived predictions for output checks.

```text
python -m src.evaluation.run_validation --dataset sparkov --labels data/splits/validation.parquet --predictions "results/behavioral/sparkov/*_predictions.csv" --config configs/evaluation.yaml --output-dir results/sprint2/e4-e6-validation
```

For future fits, use disjoint output and model destinations. The runner
holds exclusive ownership of both, generates all files in sibling staging
directories, and publishes the results directory last. Treat the final
`run_metadata.json` with `status: completed` and its checksums as the
publication marker. A forced process or machine stop can leave locks,
staging directories, or a model directory without that marker. Confirm the
writer has stopped before cleaning up its abandoned paths, then retry with
fresh destinations.

**Deferred integration with Khoa.** The validation evaluator currently
accepts prediction CSVs without checking the publication marker. Before
reading behavioral predictions, the evaluator should require an adjacent
`run_metadata.json` with `status: completed`, match each requested file to
its prediction record, and verify its SHA-256. Add regression coverage for
missing or incomplete markers and checksum mismatches. Until this is
integrated, verify the marker and prediction checksums before running the
evaluation command above.

## 9. Hạn chế và hướng phát triển

- Thực nghiệm sử dụng một temporal split và random seed cố định.
- Kết quả cải thiện mới được xác nhận trên tập validation.
- Chưa đánh giá mức độ đóng góp của từng đặc trưng hành vi.
- Chưa áp dụng các phương pháp xử lý mất cân bằng dữ liệu.
- Chưa lựa chọn ngưỡng phân loại tối ưu.
- Chưa đánh giá các chỉ số phụ thuộc ngưỡng như Precision,
  Recall, F1-score và FPR.
- Chưa thực hiện đánh giá cuối cùng trên tập test.
- E6 có AP cao nhất trong E1–E6 nhưng chưa phải mô hình
  cuối cùng được lựa chọn cho dự án.

## 10. Kết luận

Đã hoàn thành triển khai, huấn luyện và xác minh
ba thí nghiệm E4–E6 trong Sprint 2.

Việc bổ sung 10 đặc trưng hành vi giúp cải thiện
Average Precision của cả ba mô hình so với Sprint 1
trên cùng điều kiện thực nghiệm.

Trong đó, Logistic Regression có mức cải thiện
tương đối lớn nhất (54.47%), còn LightGBM đạt
Average Precision cao nhất (0.895090).

Các mô hình, kết quả dự đoán và metadata đã được
kiểm tra tính toàn vẹn, sẵn sàng bàn giao để tiếp tục
phân tích Feature Importance, xử lý mất cân bằng
dữ liệu và đánh giá mô hình trong các giai đoạn tiếp theo.
