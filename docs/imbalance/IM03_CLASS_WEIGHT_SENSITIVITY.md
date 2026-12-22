# IM-03: Khảo sát độ nhạy `scale_pos_weight` trên LightGBM

Báo cáo này ghi nhận thực nghiệm quét có kiểm soát tham số `scale_pos_weight` (`CW0`–`CW4`) cho LightGBM trên tập đặc trưng `behavioral_v1` (19 đặc trưng), nhằm trả lời phần trọng số lớp của câu hỏi **RQ5** (*"Các phương pháp xử lý mất cân bằng ảnh hưởng thế nào đến LightGBM?"*). Toàn bộ quá trình chỉ huấn luyện trên `train` và đánh giá trên `validation` giữ nguyên phân phối tự nhiên; tập `test` hoàn toàn không được đọc (`test_touched: false`).

- **Cấu hình & mã nguồn:** `configs/imbalance/class_weight_sensitivity.yaml`, `src/imbalance/run_class_weight_sensitivity.py`, `tests/test_class_weight_sensitivity.py`
- **Kết quả CSV & metadata:** `results/imbalance/class_weight_sensitivity/sparkov/` (`class_weight_sensitivity.csv`, `class_weight_operating_points.csv`, `class_weight_feature_importance.csv`, `class_weight_feature_group_summary.csv`, `sanity_checks.csv`, `run_metadata.json`)

---

## 1. Thiết lập thực nghiệm

- **Dữ liệu:** `train = 1,037,340` dòng (`5,968` gian lận, `1,031,372` bình thường), `validation = 259,335` dòng (`1,538` gian lận). Đã xác nhận `data_contract == "PASS"` và `behavioral_checksums == "PASS"`.
- **Mô hình & siêu tham số:** LightGBM `4.7.0`, giữ nguyên cấu hình `configs/models/behavioral.yaml` (`n_estimators=100`, `learning_rate=0.05`, `num_leaves=15`, `n_jobs=4`, `random_state=42`, `verbosity=-1`). Không bật `undersampling`, `oversampling`, `class_weight` hay `is_unbalance`.
- **Tiền xử lý dùng chung:** Fit `SimpleImputer(median) + StandardScaler` (17 numeric) và `SimpleImputer("__MISSING__") + OneHotEncoder(handle_unknown="ignore")` (2 categorical) duy nhất một lần trên `train` gốc (`prep_seconds = 4.64s`), sau đó biến đổi `validation`. Khi báo cáo thời gian huấn luyện, script tách rõ `prep_seconds`, `fit_seconds` và `total_train_seconds = prep_seconds + fit_seconds`.
- **5 mức `scale_pos_weight`:** `CW0 = 1.0`, `CW1 = 10.0`, `CW2 = 50.0`, `CW3 = 100.0`, `CW4 = auto = N_neg / N_pos = 172.817024`.

---

## 2. Kiểm chứng sanity-check đối chiếu E6/M2 và E9

Từ `results/imbalance/class_weight_sensitivity/sparkov/sanity_checks.csv`:

| Thí nghiệm | Đối chứng | Validation AP hiện tại | Validation AP tham chiếu | Chênh lệch tuyệt đối | Khớp số dòng & split hash | Trạng thái |
|---|---|---:|---:|---:|---|---|
| **CW0** (`spw=1.0`) | **E6 / M2** (`results/behavioral/sparkov/metrics.csv`) | `0.8950904427038952` | `0.8950904427038952` | `0.0` | Có / Có | **PASS** |
| **CW4** (`spw=172.82`) | **E9** (`results/imbalance/sparkov/behavioral_v1/metrics.csv`) | `0.8785080647021521` | `0.8785080647021521` | `0.0` | Có / Có | **PASS** |

Cả hai mốc biên khớp tuyệt đối ở mọi chữ số thập phân (ngưỡng cảnh báo `1e-5`), xác nhận pipeline IM-03 tái lập đúng quy trình E6 và E9.

---

## 3. Kết quả chính CW0–CW4 trên tập Validation

Điểm vận hành chính áp dụng đúng quy tắc `target_fpr = 0.01` trong `configs/evaluation.yaml` (dùng lại hàm `src.evaluation.threshold.threshold_for_fpr` và `src.evaluation.metrics.threshold_metrics`):

| ID | `scale_pos_weight` | Fit (s) | Total (s)\* | Train AP | Val AP | Gap (Train−Val) | $\Delta$AP vs CW0 | Thr (`FPR≤1%`) | Recall | Precision | F1 | FP / 10k | `score_mean` | `score_p99` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **CW0** | 1.00 | 4.16 | 8.80 | 0.927169 | 0.895090 | +0.032079 | 0.000000 | 0.0111 | **0.9525** | **0.3624** | **0.5251** | 99.37 | 0.00593 | 0.0234 |
| **CW1** | **10.00** | 4.70 | 9.34 | 0.925449 | **0.896518** | +0.028931 | **+0.001428 (+0.16%)** | 0.1044 | 0.9506 | 0.3620 | 0.5243 | 99.37 | 0.01129 | 0.2877 |
| **CW2** | 50.00 | 4.96 | 9.60 | 0.894507 | 0.878230 | +0.016277 | -0.016861 (-1.88%) | 0.5216 | 0.9389 | 0.3591 | 0.5195 | 99.37 | 0.02263 | 0.7574 |
| **CW3** | 100.00 | 5.05 | 9.69 | 0.885978 | 0.885383 | +0.000595 | -0.009707 (-1.08%) | 0.6904 | 0.9408 | 0.3596 | 0.5203 | 99.37 | 0.03062 | 0.8770 |
| **CW4** | 172.82 | 5.04 | 9.68 | 0.889016 | 0.878508 | +0.010508 | -0.016582 (-1.85%) | 0.7736 | 0.9428 | 0.3601 | 0.5211 | 99.37 | 0.03781 | 0.9157 |

*\*`Total (s)` = `prep_seconds` (`4.64s`) + `fit_seconds`.*

Hai điểm nổi bật từ bảng chính:

1. **Mối quan hệ không đơn điệu, đỉnh nhẹ ở `spw = 10`:** Trong 5 mức khảo sát, `CW1 (spw=10)` đạt Validation AP cao nhất (`0.896518`, tăng `+0.001428` hay `+0.16%` so với `CW0`). Khi tăng tiếp lên `50, 100, 172.82`, Validation AP giảm xuống `0.8782–0.8854` (thấp hơn `CW0` từ `1.08%` đến `1.88%`).
2. **Không phải overfit cổ điển mà là méo mục tiêu học:** Khi tăng `scale_pos_weight` từ `1` lên `50–172.82`, `Train AP` cũng tụt mạnh (`0.9272 → 0.8860–0.8945`), làm khoảng cách `Train AP − Val AP` thu hẹp từ `+0.0321` xuống chỉ còn `+0.0006` (`CW3`) và `+0.0105` (`CW4`). Điều này cho thấy với cấu hình cây nông cố định (`num_leaves=15`, `n_estimators=100`, điều chuẩn mặc định), trọng số quá lớn làm lệch gradient/hessian khi tách nhánh và làm giảm năng lực xếp hạng trên **cả tập huấn luyện lẫn tập đánh giá**.

---

## 4. Đánh đổi phát hiện gian lận và cảnh báo giả (đa ngưỡng)

Từ `results/imbalance/class_weight_sensitivity/sparkov/class_weight_operating_points.csv`:

### 4.1. Ngưỡng kiểm soát FPR (`0.5%`, `1.0%`, `2.0%`)

- **`FPR ≤ 0.5%` (1,288 FP, `49.7 FP / 10k`):** `CW0` dẫn đầu (`Recall = 93.11%`, `Precision = 52.65%`, `F1 = 0.6726`). `CW2` thấp nhất (`Recall = 90.77%`).
- **`FPR ≤ 1.0%` (2,577 FP, `99.4 FP / 10k`):** `CW0` vẫn nhỉnh hơn `CW1` (`Recall = 95.25%` vs `95.06%`) và cao hơn rõ rệt `CW2–CW4` (`93.89%–94.28%`).
- **`FPR ≤ 2.0%` (5,155 FP, `198.8 FP / 10k`):** `CW1` nhỉnh hơn `CW0` đúng 2 ca gian lận (`1,496` vs `1,494`, `Recall = 97.27%` vs `97.14%`), trong khi `CW4` giảm xuống `96.03%` (`1,477` TP).

### 4.2. Ngưỡng cố định mặc định `t = 0.50` (hiệu ứng dịch chuyển log-odds)

Nếu giữ nguyên ngưỡng mặc định `0.50` mà không chọn lại theo `validation`:

| ID | `scale_pos_weight` | Recall | Precision | F1 | FPR | Alert Rate | TP | FP | FP / 10k |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **CW0** | 1.00 | 79.26% | **89.44%** | **0.8404** | 0.056% | 0.53% | 1,219 | 144 | 5.55 |
| **CW1** | 10.00 | 88.88% | 66.52% | 0.7609 | 0.267% | 0.79% | 1,367 | 688 | 26.53 |
| **CW2** | 50.00 | 94.02% | 34.91% | 0.5092 | 1.046% | 1.60% | 1,446 | 2,696 | 103.96 |
| **CW3** | 100.00 | 95.58% | 27.58% | 0.4281 | 1.497% | 2.05% | 1,470 | 3,859 | 148.80 |
| **CW4** | 172.82 | **96.36%** | **21.42%** | **0.3504** | 2.109% | 2.67% | 1,482 | **5,438** | **209.69** |

Từ `CW0` đến `CW4`, trung bình điểm dự đoán (`score_mean`) tăng đơn điệu từ `0.00593` (khớp sát tỷ lệ gian lận Validation `0.00593`) lên `0.03781` (gấp ~`6.4×`), còn `score_p99` tăng từ `0.0234` lên `0.9157`. Sở dĩ ở `CW4 (spw = 172.82)` — dù tỷ lệ tiên nghiệm có trọng số lý thuyết là `0.50` — `score_mean` thực tế trên Validation chỉ là `0.03781` là vì phần lớn giao dịch bình thường vẫn tách tốt về gần `0`; trọng số lớn chủ yếu kéo mạnh điểm ở vùng biên/nghi ngờ và đẩy `score_p99` lên `0.9157`. Tại `t = 0.50`, việc tăng `scale_pos_weight` làm số báo động giả bùng nổ gấp **37.8 lần** (`144 → 5,438` giao dịch), kéo Precision từ `89.44%` xuống `21.42%`. Do đó, mọi cấu hình có trọng số lớp đều bắt buộc phải hiệu chỉnh hoặc chọn lại ngưỡng trên tập `validation` tự nhiên.

---

## 5. Biến động tỷ trọng gain của `amt` và 10 đặc trưng hành vi

Tổng hợp từ `results/imbalance/class_weight_sensitivity/sparkov/class_weight_feature_group_summary.csv` (19 đặc trưng gốc gộp thành 4 nhóm):

| ID | `scale_pos_weight` | `amt` (`gain_share`) | `behavioral_10` (`gain_share`) | `categorical` (`gain_share`) | `base_numeric_other` (`gain_share`) | `behavioral_10` (`split_share`) |
|---|---:|---:|---:|---:|---:|---:|
| **CW0** | 1.00 | 27.50% | 13.30% | **34.87%** | **24.33%** | **39.71%** |
| **CW1** | 10.00 | 61.82% | **14.76%** | 14.47% | 8.95% | 34.50% |
| **CW2** | 50.00 | **74.79%** | 6.24% | 12.47% | 6.50% | 33.79% |
| **CW3** | 100.00 | 74.49% | 6.00% | 10.07% | 9.43% | 31.71% |
| **CW4** | 172.82 | 71.18% | 6.27% | 9.34% | 13.21% | 28.71% |

Kết quả này kiểm chứng trực tiếp phát hiện ở IM-02:
- Ở `CW0 (spw=1)`, gain phân bổ tương đối cân bằng giữa `categorical` (`34.87%`), `amt` (`27.50%`), `base_numeric_other` (`24.33%`) và `behavioral_10` (`13.30%`, nhưng chiếm gần `40%` số lần tách nhánh).
- Tại `CW1 (spw=10)`, `amt` nhảy lên `61.82%` nhưng **`behavioral_10` lại tăng nhẹ lên đỉnh `14.76%`** — tương ứng đúng với cấu hình có Validation AP cao nhất trong cả 5 mức (`0.896518`).
- Khi `spw ≥ 50` (`CW2–CW4`), `amt` áp đảo về mặt tổng gain (`71.2%–74.8%`), còn tỷ trọng gain của 10 đặc trưng hành vi tụt xuống hơn một nửa (chỉ còn `6.0%–6.3%`, dù `split_share` ở `CW4` vẫn giữ `28.71%`). Việc các lá đầu tiên ưu tiên cắt mạnh theo `amt` để giảm hàm mất mát trên cụm gian lận giá trị cao là một **giả thuyết cần kiểm tra trực tiếp trên cấu trúc cây**, vì hiện phân tích mới dựa trên tổng hợp `gain_share` và chưa kiểm tra thứ tự split trong từng cây đầu tiên.

---

## 6. Hạn chế và điểm nối sang IM-04 / EV-03

- **Chưa tuning đồng thời điều chuẩn:** IM-03 giữ cố định toàn bộ siêu tham số LightGBM (`num_leaves=15`, `min_child_weight`, `reg_lambda` mặc định) để cô lập riêng tác động của `scale_pos_weight`.
- **Chỉ chạy trên `seed = 42` và dữ liệu mô phỏng Sparkov:** Chưa đo phương sai theo nhiều seed; chênh lệch nhỏ giữa `CW1` và `CW0` (`+0.001428`) cần thận trọng khi diễn giải và chưa đủ cơ sở để thay thế `M4` đã khóa.
- **Không chạm tập `test`:** Toàn bộ con số trong IM-03 là Validation; không dùng IM-03 để chọn lại cấu hình `M1–M4` đã khóa.
- **Điểm nối sang IM-04 & Khoa (EV-03):** Kết quả CSV sạch (`class_weight_sensitivity.csv`, `class_weight_operating_points.csv`, `class_weight_feature_group_summary.csv`) đã sẵn sàng để IM-04 vẽ biểu đồ tổng hợp so sánh thống nhất `none`, `undersampling` (`E7`), `oversampling` (`E8/M4`) và đường cong `scale_pos_weight` (`CW0–CW4`), cũng như bàn giao đối chiếu đa ngưỡng.

---

## 7. Lệnh tái lập

```powershell
.\.venv\Scripts\python.exe -m src.imbalance.run_class_weight_sensitivity --check-only
.\.venv\Scripts\python.exe -m src.imbalance.run_class_weight_sensitivity
.\.venv\Scripts\python.exe -m pytest tests/test_class_weight_sensitivity.py tests/test_imbalance.py tests/test_imbalance_analysis.py -v
```
