
# Nghiên cứu thực nghiệm LightGBM trong phát hiện gian lận giao dịch tài chính

**Người thực hiện:** Tú
**Dataset:** Sparkov
**Study ID:** `lightgbm_extended_v1`
**Ngày thực hiện:** 19/12/2026

## 1. Mục tiêu nghiên cứu

Nghiên cứu đánh giá khả năng cải thiện mô hình LightGBM
trong bài toán phát hiện gian lận giao dịch tài chính
trên dữ liệu mất cân bằng.

Bốn nội dung thực nghiệm chính bao gồm:

1. Behavioral Feature Ablation.
2. LightGBM Parameter Sensitivity Analysis.
3. Optuna Hyperparameter Optimization.
4. Temporal Window Analysis.

Các thí nghiệm tái sử dụng pipeline tiền xử lý,
huấn luyện và đánh giá hiện có của dự án.

## 2. Giao thức đánh giá

### 2.1. Phân chia dữ liệu

Tập train gốc được chia theo thứ tự thời gian thành
fit (80%) và tuning (20%).

| Tập dữ liệu | Số giao dịch | Số gian lận |
|---|---:|---:|
| Fit | 829872 | 4797 |
| Tuning | 207468 | 1171 |
| Development Holdout | 259335 | 1538 |

Mốc phân chia thời gian:

`2019-12-10T17:40:35`

Tập validation gốc được giữ làm Development Holdout
cho nghiên cứu mở rộng.

Locked test set không được sử dụng trong bất kỳ
bước lựa chọn đặc trưng, tối ưu siêu tham số
hoặc đánh giá nào của nghiên cứu này.

### 2.2. Thiết lập thực nghiệm

- Random seed: 42.
- Sampling: none.
- Preprocessing: pipeline hiện có, fit trên tập fit.
- Primary metric: Average Precision (AP).
- Threshold được lựa chọn trên tuning với target FPR 1%.
- Threshold được giữ nguyên trên Development Holdout.
- Các cấu hình và mô hình được khóa trước khi đánh giá holdout.

Average Precision được lựa chọn vì bài toán có tỷ lệ
gian lận thấp và cần đánh giá chất lượng xếp hạng
các giao dịch có nguy cơ gian lận.

Các kết quả E1–E10 và M1–M4 của dự án không bị ghi đè.

## 3. Behavioral Feature Ablation

### 3.1. Thiết kế thí nghiệm

| ID | Nhóm đặc trưng | Số đặc trưng |
|---|---|---:|
| FA0 | Baseline | 9 |
| FA1 | Baseline + Frequency | 12 |
| FA2 | Baseline + Amount | 12 |
| FA3 | Baseline + Temporal | 11 |
| FA4 | Baseline + Novelty | 11 |
| FA5 | Baseline + Full Behavioral | 19 |

Các nhóm đặc trưng behavioral:

- Frequency: txn_count_1h, txn_count_24h, txn_count_7d.
- Amount: hist_amt_mean, hist_amt_std, amt_ratio.
- Temporal: txn_recency, hour_deviation.
- Novelty: is_new_merchant, is_new_category.

### 3.2. Kết quả

| ID | Tuning AP | Holdout AP | Holdout delta vs FA0 |
|---|---:|---:|---:|
| FA0 | 0.810469 | 0.836983 | 0 |
| FA1 | 0.876555 | 0.885302 | +0.048319 |
| FA2 | 0.842458 | 0.813912 | -0.023071 |
| FA3 | 0.867227 | 0.873949 | +0.036966 |
| FA4 | 0.871749 | 0.883542 | +0.046559 |
| FA5 | 0.887639 | 0.894938 | +0.057955 |

![Behavioral Feature Ablation](../results/lightgbm/sparkov/figures/lightgbm_extended_v1_v2/01_feature_ablation.png)

### 3.3. Nhận xét

Việc kết hợp toàn bộ đặc trưng behavioral giúp tăng
AP từ 0.836983 lên 0.894938 trên holdout, tương ứng
mức tăng khoảng 5.80 điểm phần trăm.

Frequency là nhóm bổ sung riêng lẻ đạt AP cao nhất
trên cả tuning và holdout.

Amount cải thiện kết quả trên tuning nhưng giảm AP
so với baseline trên holdout. Điều này cho thấy
lợi ích của nhóm đặc trưng này khi sử dụng riêng lẻ
không ổn định giữa hai giai đoạn dữ liệu.

Các kết quả ablation phản ánh đóng góp thực nghiệm
của từng nhóm trong phạm vi cấu hình khảo sát,
không chứng minh quan hệ nhân quả.

## 4. LightGBM Parameter Sensitivity Analysis

### 4.1. Phương pháp

Áp dụng phương pháp One Factor At A Time (OFAT).

Mỗi thí nghiệm thay đổi một siêu tham số và giữ
nguyên các siêu tham số còn lại của FA5.

Tổng cộng có 21 cấu hình, gồm một reference
và 20 cấu hình huấn luyện mới.

Reference sử dụng:

| Hyperparameter | Giá trị |
|---|---:|
| num_leaves | 15 |
| max_depth | -1 |
| learning_rate | 0.05 |
| n_estimators | 100 |
| min_child_samples | 20 |
| reg_alpha | 0 |
| reg_lambda | 0 |

### 4.2. Kết quả nổi bật theo tuning

| Hyperparameter | Giá trị tốt nhất trong sweep | Tuning AP | Holdout AP |
|---|---:|---:|---:|
| num_leaves | 127 | 0.928846 | 0.924822 |
| max_depth | 10 | 0.898527 | 0.897048 |
| learning_rate | 0.03 | 0.890862 | 0.888032 |
| n_estimators | 200 | 0.889792 | 0.904469 |
| min_child_samples | 100 | 0.909315 | 0.908436 |
| reg_lambda | 0.1 | 0.912289 | 0.913007 |

![Parameter Sensitivity](../results/lightgbm/sparkov/figures/lightgbm_extended_v1_v2/02_parameter_sensitivity.png)

### 4.3. Nhận xét

Trong các cấu hình OFAT được khảo sát, S04 với
num_leaves = 127 đạt tuning AP cao nhất (0.928846).

Cấu hình này được chọn trước khi mở holdout
và đạt holdout AP 0.924822.

Khi learning_rate tăng lên 0.1, hiệu quả giảm mạnh
ở cả hai tập:

- Tuning AP: 0.533415.
- Holdout AP: 0.508222.

Cấu hình n_estimators = 300 đạt tuning AP 0.844267
nhưng holdout AP 0.905107, cho thấy độ nhạy của
kết quả đối với giai đoạn đánh giá.

OFAT giúp phân tích ảnh hưởng của từng siêu tham số
trong điều kiện các tham số còn lại được giữ cố định.
Phương pháp này không đánh giá đầy đủ tương tác
giữa nhiều siêu tham số.

## 5. Optuna Hyperparameter Optimization

### 5.1. Thiết lập

Optuna được sử dụng để tìm kiếm đồng thời các
siêu tham số LightGBM.

- Objective: maximize Average Precision trên tuning.
- Số trials: 20.
- Completed: 20.
- Failed: 0.
- Seed: 42.
- Feature set: Full Behavioral (19 features).

### 5.2. Cấu hình tốt nhất

| Hyperparameter | Giá trị |
|---|---:|
| max_depth | 6 |
| num_leaves | 62 |
| learning_rate | 0.05395031 |
| n_estimators | 319 |
| min_child_samples | 48 |
| reg_alpha | 1.55994520 |
| reg_lambda | 0.58083612 |

Best trial: 0.

Threshold được cố định từ tuning:

`0.007811157904640403`

![Optuna History](../results/lightgbm/sparkov/figures/lightgbm_extended_v1_v2/03_optuna_history.png)

### 5.3. So sánh với reference

| Metric | FA5 | Optuna Best |
|---|---:|---:|
| Tuning AP | 0.887639 | 0.940211 |
| Holdout AP | 0.894938 | 0.938160 |
| Holdout Precision | 0.341799 | 0.341967 |
| Holdout Recall | 0.953836 | 0.970091 |
| Holdout FPR | 0.010958 | 0.011137 |

### 5.4. Nhận xét

Cấu hình Optuna cải thiện AP so với FA5:

- Tuning: +5.26 điểm phần trăm.
- Holdout: +4.32 điểm phần trăm.

Recall trên holdout tăng từ 95.38% lên 97.01%,
trong khi precision gần như không thay đổi.

FPR trên holdout đạt khoảng 1.11%, cao hơn nhẹ
so với target 1% trên tuning. Threshold không
được điều chỉnh lại trên holdout.

Cấu hình tốt nhất xuất hiện ngay tại trial đầu tiên.
Kết quả cho thấy một cấu hình tốt đã được tìm thấy
trong ngân sách 20 trials, nhưng không đủ bằng chứng
để kết luận quá trình tìm kiếm thích nghi đã cải thiện
objective theo thời gian hoặc tìm được tối ưu toàn cục.

## 6. Temporal Window Analysis

### 6.1. Thiết kế và kết quả

| ID | Cửa sổ quan sát | Tuning AP | Holdout AP |
|---|---|---:|---:|
| TW0 | Baseline | 0.810469 | 0.836983 |
| TW1 | 1 hour | 0.867985 | 0.881148 |
| TW2 | 24 hours | 0.853967 | 0.856616 |
| TW3 | 7 days | 0.856620 | 0.874324 |
| TW4 | All windows | 0.876555 | 0.885302 |

TW0 tái sử dụng FA0 và TW4 tái sử dụng FA1.

Chỉ TW1, TW2 và TW3 cần huấn luyện mới.

![Temporal Window Analysis](../results/lightgbm/sparkov/figures/lightgbm_extended_v1_v2/04_temporal_window.png)

### 6.2. Nhận xét

Cửa sổ 1 giờ đạt AP cao nhất trong các cửa sổ
riêng lẻ được khảo sát.

Kết hợp cả ba cửa sổ đạt holdout AP 0.885302,
cao hơn baseline khoảng 4.83 điểm phần trăm.

Kết quả cho thấy đặc trưng tần suất giao dịch
trong các khoảng thời gian khác nhau có thể
cung cấp thông tin bổ sung cho mô hình.

## 7. Tổng hợp kết quả

| Model | Tuning AP | Holdout AP |
|---|---:|---:|
| FA0 | 0.810469 | 0.836983 |
| FA5 | 0.887639 | 0.894938 |
| S04 | 0.928846 | 0.924822 |
| Optuna Best | 0.940211 | 0.938160 |

![Model Comparison](../results/lightgbm/sparkov/figures/lightgbm_extended_v1_v2/05_model_comparison.png)

So với FA0, cấu hình Optuna cải thiện holdout AP
khoảng 10.12 điểm phần trăm.

Chênh lệch giữa tuning và holdout của Optuna Best
là -0.002050 AP, cho thấy hiệu quả tương đối ổn định
giữa hai tập trong giao thức này.

## 8. Khả năng tái lập và kiểm soát dữ liệu

Study lock:

`results/lightgbm/sparkov/study_locks/lightgbm_extended_v1.json`

SHA-256:

`315120c70709135fa53840aea3c447b347b71ed73a38c66a621fc7b101c04c7d`

- Evaluation rows: 34.
- Unique models: 30.
- Số mô hình huấn luyện thêm trong holdout evaluation: 0.
- Test used: False.
- Development holdout evaluated: True.

Các model, predictions, configs và metrics được xác minh
bằng checksum SHA-256.

### Môi trường thực nghiệm

| Package | Version |
|---|---|
| Python | 3.11.9 |
| LightGBM | 4.7.0 |
| Scikit-learn | 1.9.1 |
| Optuna | 5.1.0 |
| NumPy | 2.4.6 |
| Pandas | 3.1.1 |

### Kết quả thực nghiệm

Thư mục gốc:

`results/lightgbm/sparkov/`

- `feature_ablation/fa_tuning_v1/`
- `sensitivity/sensitivity_tuning_v1/`
- `optimization/optuna_tuning_v1/`
- `temporal_window/tw_tuning_v1/`
- `development_holdout/lightgbm_extended_v1/`
- `figures/lightgbm_extended_v1_v2/`

## 9. Hạn chế nghiên cứu

1. Nghiên cứu thực hiện trên một dataset Sparkov.
2. Chỉ sử dụng một seed chính và một temporal split.
3. Optuna được giới hạn trong 20 trials.
4. OFAT không mô tả đầy đủ tương tác giữa các tham số.
5. Chưa có khoảng tin cậy thống kê cho chênh lệch AP.
6. Validation gốc đã được sử dụng trong Sprint 2, do đó
   Development Holdout không phải tập kiểm thử độc lập
   chưa từng được quan sát trong toàn bộ dự án.
7. FPR thực tế trên holdout có thể khác target FPR
   đã được thiết lập trên tuning.

Các kết quả không được diễn giải là kết quả trên
locked test set hoặc hiệu quả thực tế khi triển khai
tại một tổ chức tài chính.

## 10. Kết luận

Nghiên cứu cho thấy việc bổ sung đặc trưng hành vi
và lựa chọn siêu tham số phù hợp có thể cải thiện
hiệu quả phát hiện gian lận của LightGBM trong phạm vi
dữ liệu và giao thức khảo sát.

Cấu hình Optuna Best đạt AP 0.940211 trên tuning
và 0.938160 trên Development Holdout.

Toàn bộ quá trình được thực hiện mà không sử dụng
locked test set và không thay đổi các kết quả
nghiên cứu đã khóa trước đó của dự án.

Kết quả này là phần nghiên cứu mở rộng, không tự động
thay thế mô hình demo hoặc kết quả M1–M4 của nhóm.
## 11. Kiểm tra tính toàn vẹn khi sử dụng Git

Checksum SHA-256 trong study lock được tính trên các file
local tại thời điểm thực nghiệm.

Git có thể chuẩn hóa ký tự xuống dòng CRLF/LF, dẫn đến
checksum của Git blob khác với file local dù nội dung
không thay đổi.

Đã kiểm tra 22 file được Git theo dõi:
- Local checksum mismatches: 0.
- Content mismatches after newline normalization: 0.

Xác minh checksum byte-level trên máy khác yêu cầu
các file có cùng nội dung và định dạng xuống dòng
với môi trường thực nghiệm ban đầu.