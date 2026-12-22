# V-01. Rà soát giao thức đánh giá

Người thực hiện: Khoa (EV) · Ngày: 19/12/2026, cập nhật 21/12/2026 · Commit rà soát: `f03265e`, sau PR #28 của Tùng

## 1. Phạm vi và cách làm

V-01 gồm bảy hạng mục: giao thức E1–E10 và M1–M4, tập test đã khóa, giao thức cho thực nghiệm bổ sung, cách tính metric, cách chọn ngưỡng, nguy cơ rò rỉ dữ liệu và độ nhất quán giữa các file kết quả.

Cách làm có hai phần:

1. **Đọc code** của `src/models/run_baselines.py` (E1–E3), `src/models/run_behavioral.py` (E4–E6), `src/imbalance/` (E7–E10), `src/features/behavioral.py` và `src/evaluation/`.
2. **Kiểm tra tự động** bằng `src/evaluation/audit.py`. Script đọc mọi file kết quả đã commit, so chéo với nhau và với config, rồi ghi `results/evaluation/sparkov/audit/v01_checks.csv`. Nếu có lỗi FAIL thì script trả mã thoát 1, nên dùng được trước mỗi PR.

```bash
python -m src.evaluation.audit              # chỉ dùng file đã commit
python -m src.evaluation.audit --with-data  # thêm D01–D03, cần data/splits trên máy
```

## 2. Kết quả tổng quan

| Trạng thái | C01–C24 (file đã commit) | D01–D03 (dữ liệu thật, `--with-data`) | Tổng |
|---|---:|---:|---:|
| PASS | 18 | 2 | 20 |
| WARN | 5 | 0 | 5 |
| INFO | 1 | 1 | 2 |
| **FAIL** | **0** | **0** | **0** |

Năm cảnh báo là C04, C09, C14, C21 và C24 (phát hiện F3, F4, F1, F2 và F8 ở mục 9). Hai mục INFO là C17 và D03. Số liệu khớp `results/evaluation/sparkov/audit/v01_checks.csv`.

**Kết luận:** giao thức đánh giá được thực hiện đúng như plan. Không phát hiện rò rỉ nhãn hay dùng test để chọn mô hình, và các file kết quả nhất quán với nhau. Năm cảnh báo đều không làm thay đổi kết quả, nhưng cần nhóm quyết định cách xử lý (mục 9).

## 3. Giao thức E1–E10 và M1–M4

| Exp | Model | Feature set | Cân bằng | Train trên | Đánh giá trên | AP validation | Commit |
|---|---|---|---|---|---|---:|---|
| E1 | LR | baseline_v1 | không | train | validation | 0,2408 | `b05980a` |
| E2 | RF | baseline_v1 | không | train | validation | 0,8556 | `b05980a` |
| E3 | LGBM | baseline_v1 | không | train | validation | 0,8802 | `b05980a` |
| E4 | LR | behavioral_v1 | không | train | validation | 0,3719 | `8028317` |
| E5 | RF | behavioral_v1 | không | train | validation | 0,8749 | `8028317` |
| E6 | LGBM | behavioral_v1 | không | train | validation | 0,8951 | `8028317` |
| E7 | LGBM | behavioral_v1 | undersampling | train | validation | 0,8989 | `6d81bc7` |
| E8 | LGBM | behavioral_v1 | oversampling | train | validation | **0,9008** | `6d81bc7` |
| E9 | LGBM | behavioral_v1 | class weight | train | validation | 0,8785 | `6d81bc7` |
| E10 | LGBM | baseline_v1 | oversampling | train | validation | 0,8702 | `6d81bc7` |

Kiểm tra C01–C03 và C05 cho thấy: mọi file dùng split `aabb7d14…`, seed 42, đủ 1.037.340 dòng train và 259.335 dòng validation. Mỗi thí nghiệm E1–E10 có đúng một dòng kết quả, và mọi commit được ghi đều có trong lịch sử `main`.

**Quy tắc chọn.** A là mô hình có AP validation cao nhất trong E4–E6, tức LGBM (E6). B là chiến lược có AP validation cao nhất trong E7–E9, tức oversampling (E8). Kiểm tra C08 xác nhận config dùng đúng hai lựa chọn này. Từ đó M1 = E3, M2 = E6, M3 = E10, M4 = E8, cùng tham số LightGBM, chỉ khác feature set và B.

**Tái lập.** `run_ablation` train lại M1–M4 và cho AP validation trùng với E3/E6/E10/E8 đến từng chữ số (C06, C07, `ap_diff_vs_report = 0`).

## 4. Tập test đã khóa

| Kiểm tra | Kết quả |
|---|---|
| Code E1–E10 và các nghiên cứu LightGBM mới có đọc test không | Không. C23 đọc 9 `run_metadata.json`: 4 file (E4–E10 và IM-03 của Tùng) chấm trên validation, 5 file nghiên cứu LightGBM của Tú (sensitivity, Optuna, feature ablation, temporal window, development holdout) ghi `test_used = false`, `test_allowed = false` |
| Prediction đã commit có dòng test không | Không. 9 file, chỉ có split validation (C19) |
| Khóa trước khi chấm test | Có. Khóa lúc 11:31:52 UTC, chấm test lúc 11:43:05 UTC ngày 18/12 (C12) |
| Test dùng đúng ngưỡng đã khóa | Có. 4 ngưỡng giống hệt nhau ở `lock.json`, threshold JSON, bảng validation và bảng test (C11) |
| Có thể khóa lại sau khi đã xem test | Không. `run_ablation --stage validate` từ chối khi `test_evaluated = true`; mã băm model được kiểm lại trước khi chấm test |
| Mã băm kết quả test | **WARN (C14).** Xem phát hiện F1 |

## 5. Cách tính metric (thống nhất)

| Metric | Định nghĩa dùng chung | Ghi chú |
|---|---|---|
| Quy tắc cảnh báo | `score >= threshold` | Score bằng nhau luôn được cảnh báo cùng nhau |
| AP (PR-AUC) | Average Precision kiểu bậc thang, `sklearn.metrics.average_precision_score` | **Không** dùng `auc(recall, precision)`. C22 quét toàn bộ `src/` |
| Precision | TP / (TP + FP); bằng 0 khi không có cảnh báo | |
| Recall | TP / (TP + FN) | |
| F1 | 2PR / (P + R); bằng 0 khi P + R = 0 | |
| FPR | FP / (FP + TN) | |
| ROC-AUC | Chỉ để tham khảo | ≥ 0,99 ở mọi mô hình cây nên không phân biệt được |

Kiểm tra C15 tính lại Precision/Recall/F1/FPR từ TP/FP/TN/FN ở mọi bảng (S1 validation, ablation validation, ablation test): tất cả khớp, tổng số dòng và số fraud đúng cho từng split. Bootstrap trong `stats.py` dùng AP có trọng số, đã có test so khớp với `sklearn`.

## 6. Cách chọn ngưỡng (thống nhất)

- **Chọn trên validation, khóa trước test.** Ngưỡng là giá trị score **thấp nhất** mà FPR trên validation vẫn ≤ mục tiêu, tức Recall cao nhất trong giới hạn báo nhầm.
- **FPR mục tiêu: 1%** (`configs/evaluation.yaml`). Ngoài ra báo cáo thêm Recall tại FPR 0,5% và 2% để thấy sự đánh đổi.
- **Mỗi mô hình một ngưỡng riêng.** Ngưỡng giữa các mô hình lệch nhau rất xa (M2: 0,011, M4: 0,224) vì resampling làm xác suất bị phồng lên. Không bao giờ dùng 0,5 mặc định.
- **F1 lớn nhất** chỉ là phương án tham khảo trong `threshold.py`, không dùng cho kết quả chính.
- Kết quả: mọi ngưỡng có FPR validation ≤ 1% (C16). Trên test, FPR thực tế tại ngưỡng khóa là 0,87–0,92% (C17), tức ngưỡng chuyển sang test ổn định và không vượt mục tiêu.

## 7. Nguy cơ rò rỉ dữ liệu (data leakage)

| Nguồn rủi ro | Kết luận | Bằng chứng |
|---|---|---|
| Chia theo thời gian | Không rò rỉ | train < validation < test, không chồng lấn (D02 PASS trên dữ liệu thật) |
| Fit imputer/scaler/encoder | Chỉ trên train | `prep.fit_transform(X_train)`; validation và test chỉ `transform` |
| Resample / class weight | Chỉ trên train | C10: trước resample đúng 1.037.340 dòng train, tỷ lệ sau resample 0,1 |
| Feature hành vi | Chỉ dùng quá khứ, không dùng nhãn | `behavioral.py` sắp theo thẻ/thời gian, cập nhật trạng thái **sau** khi tính feature; giao dịch cùng thời điểm xử lý theo lô; không đọc `is_fraud` |
| Lịch sử thẻ xuyên split | Hợp lệ | Feature validation/test dùng giao dịch quá khứ của thẻ (kể cả từ train). Đây là thông tin có sẵn lúc giao dịch xảy ra, không phải nhãn |
| Cột định danh | Đã loại | `trans_num`, `cc_num`, `dob`, `unix_time`, tên, địa chỉ bị loại trong `base_features.yaml` |
| Chọn A/B/ngưỡng bằng test | Không | Mục 4 |
| **Feature gần định danh thẻ** | Không đáng kể (F6 đã đóng) | `age_at_transaction` là số thực tính tới từng giây, nên gần như duy nhất cho mỗi thẻ. D03: chỉ 4/218 thẻ có fraud ở test (1,8%) từng có fraud trước đó, nên mô hình không thể đạt kết quả nhờ nhớ thẻ |

## 8. Độ nhất quán giữa các file kết quả

- **AP (C06, C07):** 15 cặp so chéo đều khớp với sai số ≤ 1e-9. Gồm: S1 `validation_metrics.csv` với E1–E3, ba chiến lược pilot của Tùng, pilot oversampling với E10, M1–M4 train lại với E3/E6/E10/E8, và AP tham chiếu trong config.
- **So sánh RQ (C18):** 20 dòng `rq_comparisons.csv` có chênh lệch quan sát bằng đúng hiệu số trong `ablation_test.csv`, và nằm trong khoảng tin cậy của chính nó.
- **Prediction đã commit (C20, D01):** mỗi file có đủ 259.335 `trans_num` duy nhất, và AP tính lại từ 9 file này trên dữ liệu thật khớp `metrics.csv` (D01 PASS).

## 9. Phát hiện và đề xuất

| # | Mức | Phát hiện | Đề xuất | Ai |
|---|---|---|---|---|
| F1 | WARN | `test_results_sha256` trong `lock.json` là mã băm của file ghi trên Windows (xuống dòng CRLF). Git chuẩn hóa về LF nên mã băm trên GitHub không khớp. **Nội dung không đổi**: khớp hoàn toàn khi đổi lại sang CRLF | **Không sửa `lock.json`**, vì test đã chấm. Ghi nhận ở đây. Đã sửa `run_ablation.py` để từ nay ghi CSV bằng LF và băm theo LF (`test_results_hash_mode`); script audit so sánh có chuẩn hóa | Khoa (đã làm) |
| F2 | WARN | 9 file prediction validation theo dòng đã commit, tổng 156 MB (`results/imbalance/sparkov*/`). Plan ghi không commit dữ liệu theo dòng nếu nhóm chưa cho phép | Nhóm quyết định. Đề xuất: không thêm file mới; chuyển các file này ra ngoài Git hoặc sang LFS trong một PR riêng. Không viết lại lịch sử Git | Tùng + nhóm |
| F3 | WARN | Có kết quả ngoài E1–E10, không có `experiment_id`: `sparkov_lr`, `sparkov_rf` (LR/RF × 3 chiến lược, feature gốc) | Gắn nhãn là thực nghiệm khám phá (ví dụ `X01`–`X06`), ghi rõ không dùng để chọn A/B. Lưu ý RF + oversampling (0,875) cao hơn LGBM + oversampling trên feature gốc (0,870) nhưng **không nằm trong quy trình chọn**, vì A được chọn trước trên E4–E6 | Tùng |
| F4 | WARN | B (oversampling) chỉ hơn undersampling **0,0019 AP**, trên một seed, không có khoảng tin cậy. Trên test, B không cải thiện (RQ2) | Báo cáo trung thực như hiện tại. Với các lựa chọn sau, dùng bootstrap ghép cặp **trên validation** trước khi chốt (mục 10) | Tùng + Khoa |
| F5 | INFO | `validation_metrics.csv` (S1) lấy cột `train_seconds`, `commit_hash` từ lần Khoa chạy lại baseline, khác với `metrics.csv` của Tú. AP trùng khớp | Không cần sửa; ghi chú để người đọc không nhầm | Khoa |
| F7 | INFO | IM-03 (class weight CW0–CW4, Tùng) chấm thẳng trên validation thay vì phần tuning như giao thức lồng. Không chọn lại gì, chỉ mô tả. Bảng `im04_locked_test_reference.csv` của Tùng khớp đúng `ablation_test.csv` và `rq_comparisons.csv` (AP, recall, ngưỡng, TP/FP, CI bootstrap) | Ghi rõ trong báo cáo là kết quả mô tả trên validation, không dùng để đổi B | Tùng |
| F8 | WARN | C24: 5 lần chạy (IM-03 và 4 nghiên cứu LightGBM) có `git_status` không rỗng, tức code chạy chưa được commit. `commit_hash` trong metadata vì vậy không trỏ đúng code đã tạo ra kết quả | Không cần chạy lại; ghi chú trong báo cáo. Từ nay theo quy tắc 6: commit code trước, chạy sau | Tú, Tùng |
| F6 | ĐÃ ĐÓNG | Lo ngại `age_at_transaction` (số thực) giúp mô hình "nhận ra thẻ". Kiểm tra D03 trên dữ liệu thật: chỉ **4/218 thẻ (1,8%)** có fraud ở test từng có fraud ở train/validation | Rủi ro "nhớ thẻ" không đáng kể với split này; không cần thực nghiệm bỏ cột tuổi | Khoa |

## 10. Giao thức cho thực nghiệm bổ sung (đề xuất để nhóm thống nhất)

**Cập nhật 21/12.** Các nghiên cứu LightGBM của Tú (PR #17–#19) đã theo một giao thức **lồng** chặt hơn đề xuất ban đầu, và nhóm nên coi đây là chuẩn cho mọi thực nghiệm bổ sung:

| Phần dữ liệu | Vai trò |
|---|---|
| 80% đầu của train (theo thời gian) | Fit mô hình |
| 20% cuối của train | Tuning: chọn tham số, chọn cấu hình, chọn ngưỡng (FPR 1%) |
| Validation | Development holdout: chấm **một lần** sau khi khóa study (`study_locks/lightgbm_extended_v1.json`) |
| Test | Không dùng (`test_allowed = false`); test chỉ thuộc về M1–M4 đã khóa |

Split con có hash riêng `231fa081…`, AP là metric chính, ngưỡng lấy từ phần tuning. Các quy tắc dưới đây vẫn giữ nguyên, với "validation" ở quy tắc 8–9 hiểu là **phần tuning** khi dùng giao thức lồng.


**Dữ liệu và feature**
1. Giữ split `aabb7d14…`. Không tạo split mới.
2. Feature mới phải chỉ dùng quá khứ, không dùng nhãn, có version riêng (ví dụ `behavioral_v2`) kèm checksum như `behavioral_v1`.

**Huấn luyện**

3. Mọi bước fit (preprocessing, resample, class weight, tuning) chỉ trên train. Tuning siêu tham số chỉ được chấm trên validation.
4. Seed 42. Khi so hai cấu hình chênh nhau < 0,005 AP, chạy thêm các seed 1–5 hoặc dùng bootstrap.

**Đăng ký và ghi kết quả**

5. Mỗi thực nghiệm có mã riêng (`X01`, `X02`, …) và một dòng `metrics.csv` gồm: `experiment_id, model_id, feature_set, strategy, seed, split_hash, commit_hash, train_rows, validation_rows, average_precision`.
6. `commit_hash` phải là commit đã có code chạy thực nghiệm. Commit code trước, chạy sau.
7. CSV ghi bằng xuống dòng LF (`lineterminator="\n"`). Prediction theo dòng không commit (đã có trong `.gitignore`).

**Đánh giá**

8. Chỉ đánh giá trên validation, dùng `src/evaluation`: AP là metric chính, Recall tại FPR 0,5%/1%/2% là metric phụ, ngưỡng theo FPR 1%.
9. Khi so sánh để ra quyết định: bootstrap ghép cặp 500 lần trên validation, báo cáo khoảng tin cậy 95%.

**Tập test**

10. **Không dùng test để chọn hay chỉnh bất cứ thứ gì nữa.** M4 vẫn là cấu hình cuối đã đăng ký trước.
11. Nếu nhóm muốn có số test cho thực nghiệm bổ sung, phải đăng ký trước cấu hình và ngưỡng (khóa như M1–M4), và trình bày là **kết quả bổ sung, không thay đổi kết luận chính**.

**Trước mỗi PR**

12. Chạy `python -m pytest -q` và `python -m src.evaluation.audit`. Không được có FAIL.

## 11. File liên quan

- Script: `src/evaluation/audit.py`; test: `tests/test_evaluation_audit.py`
- Kết quả kiểm tra: `results/evaluation/sparkov/audit/v01_checks.csv`
- Đã sửa: `src/evaluation/run_ablation.py` (ghi CSV bằng LF, băm theo LF)
- Operational metrics: `src/evaluation/operational.py` (Precision@K, Recall@K, số cảnh báo mỗi ngày tại ngưỡng khóa)
