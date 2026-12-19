# Nghiên cứu thực nghiệm LightGBM trong phát hiện gian lận giao dịch tài chính

- **Người thực hiện:** Tú
- **Dataset:** Sparkov
- **Study ID:** `lightgbm_extended_v1`
- **Ngày thực hiện:** 19/12/2026

**Kết quả chính.** Trên 259.335 giao dịch của Development Holdout, cấu hình
Optuna đạt AP 0.938160, cao hơn FA5 khoảng 4,32 điểm phần trăm. Tại ngưỡng
riêng của từng mô hình đã chọn trên tuning, Optuna bỏ sót ít hơn 25 ca
gian lận và tạo thêm 46 cảnh báo nhầm. Xem [ma trận nhầm lẫn](#55-ma-trận-nhầm-lẫn)
và [hướng dẫn kiểm tra kết quả](#81-kiểm-tra-kết-quả-từ-github).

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

![Behavioral Feature Ablation](../results/lightgbm/sparkov/figures/lightgbm_extended_v1_v3/01_feature_ablation.png)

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

![Parameter Sensitivity](../results/lightgbm/sparkov/figures/lightgbm_extended_v1_v3/02_parameter_sensitivity.png)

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

[Cấu hình tìm kiếm](../configs/models/lightgbm_optuna.yaml) sử dụng thuật toán
TPE (Tree-structured Parzen Estimator). Các lượt thử chạy tuần tự, với giới hạn
7.200 giây cho cả quá trình. Mỗi lượt huấn luyện trên fit và trả về AP trên tuning.

| Siêu tham số | Miền tìm kiếm | Cách lấy mẫu |
|---|---|---|
| `max_depth` | 3–12 | Số nguyên |
| `num_leaves` | 7 đến min(127, 2^max_depth) | Số nguyên, phụ thuộc độ sâu |
| `learning_rate` | 0.01–0.1 | Thang logarit |
| `n_estimators` | 50–500 | Số nguyên |
| `min_child_samples` | 20–200 | Số nguyên |
| `reg_alpha` | 0–10 | Thang tuyến tính |
| `reg_lambda` | 0–10 | Thang tuyến tính |

Ví dụ, với độ sâu 6, [hàm lấy mẫu](../src/models/run_optimization.py)
giới hạn số lá ở 64. Trial 0 sử dụng 62 lá.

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

![Optuna History](../results/lightgbm/sparkov/figures/lightgbm_extended_v1_v3/03_optuna_history.png)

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

### 5.5. Ma trận nhầm lẫn

![Confusion Matrices](../results/lightgbm/sparkov/figures/lightgbm_extended_v1_v3/06_confusion_matrices.png)

Hai mô hình dùng cùng 1.538 giao dịch gian lận và 257.797 giao dịch hợp lệ.
Ngưỡng trong bảng được làm tròn để hiển thị. Các số đếm lấy từ hai dòng
`optimization` trong [kết quả holdout](../results/lightgbm/sparkov/development_holdout/lightgbm_extended_v1/holdout_results.csv).

| Mô hình | Ngưỡng | Nhãn thực tế | Cảnh báo | Không cảnh báo |
|---|---:|---|---:|---:|
| FA5 | 0.009447 | Gian lận | 1.467 (TP) | 71 (FN) |
| FA5 | 0.009447 | Hợp lệ | 2.825 (FP) | 254.972 (TN) |
| Optuna Best | 0.007811 | Gian lận | 1.492 (TP) | 46 (FN) |
| Optuna Best | 0.007811 | Hợp lệ | 2.871 (FP) | 254.926 (TN) |

Số ca bỏ sót giảm **35,21%** so với FA5, tính bằng (71 − 46) / 71.
Tổng số cảnh báo tăng từ 4.292 lên 4.363. Nếu mỗi cảnh báo cần một lượt
kiểm tra, nhóm vận hành sẽ phải xử lý thêm 71 lượt, trong đó chênh lệch
ròng là 25 cảnh báo đúng và 46 cảnh báo nhầm.

Hai mô hình có FPR thực tế khác nhau trên holdout. Vì vậy, so sánh trên
mô tả hai ngưỡng đã khóa, chưa xác định lợi ích tại cùng ngân sách cảnh báo.
Muốn kết luận về hiệu quả kinh tế cần biết chi phí kiểm tra và tổn thất
do bỏ sót gian lận.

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

![Temporal Window Analysis](../results/lightgbm/sparkov/figures/lightgbm_extended_v1_v3/04_temporal_window.png)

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

![Model Comparison](../results/lightgbm/sparkov/figures/lightgbm_extended_v1_v3/05_model_comparison.png)

So với FA0, cấu hình Optuna cải thiện holdout AP
khoảng 10.12 điểm phần trăm.

Chênh lệch giữa tuning và holdout của Optuna Best
là -0.002050 AP, cho thấy hiệu quả tương đối ổn định
giữa hai tập trong giao thức này.

### 7.1. Chênh lệch AP giữa fit và tuning

Chênh lệch AP được tính bằng AP trên fit trừ AP trên tuning, trước khi
làm tròn. Số liệu lấy từ [ablation](../results/lightgbm/sparkov/feature_ablation/fa_tuning_v1/feature_ablation.csv),
[OFAT](../results/lightgbm/sparkov/sensitivity/sensitivity_tuning_v1/sensitivity.csv)
và [so sánh Optuna](../results/lightgbm/sparkov/optimization/optuna_tuning_v1/comparison.csv).

| Mô hình | Fit AP | Tuning AP | Chênh lệch AP |
|---|---:|---:|---:|
| FA0 | 0.887136 | 0.810469 | 0.076667 |
| FA5 | 0.946503 | 0.887639 | 0.058864 |
| S04 | 0.999955 | 0.928846 | 0.071110 |
| Optuna Best | 0.989594 | 0.940211 | 0.049383 |

S04 đạt AP gần 1 trên fit nhưng thấp hơn Optuna Best trên tuning.
Chênh lệch của Optuna Best nhỏ hơn S04 khoảng 2,17 điểm phần trăm.
Đây là một dấu hiệu cần xem xét khi đánh giá nguy cơ quá khớp.
Hai tập thuộc các giai đoạn khác nhau và quá trình tìm kiếm đã sử dụng
tuning nhiều lần. Một lần chia dữ liệu chưa đủ để tách riêng ảnh hưởng
của quá khớp, thay đổi hành vi theo thời gian và lựa chọn cấu hình.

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
- `figures/lightgbm_extended_v1_v3/`

### 8.1. Kiểm tra kết quả từ GitHub

Từ thư mục gốc của repo trong môi trường Python có NumPy, pandas và Matplotlib,
chạy các lệnh sau để kiểm tra và vẽ lại từ CSV tổng hợp. Bước này không cần
dữ liệu từng giao dịch, Optuna hay file mô hình.

```shell
python -m src.models.plot_lightgbm_study --check-only
python -m unittest discover -s tests -p "test_lightgbm_figures.py" -v
python -m src.models.plot_lightgbm_study
```

Lệnh đầu kiểm tra bốn CSV với metadata của từng lần chạy và đối chiếu AP
tuning của FA5. Lệnh cuối tái tạo sáu biểu đồ và figure_manifest.json
trong thư mục:

`results/lightgbm/sparkov/figures/lightgbm_extended_v1_reproduced/`

Hình thứ sáu là ma trận nhầm lẫn với tỷ lệ tính theo từng nhãn thực tế.
Script từ chối ghi đè thư mục đầu ra đã tồn tại.

Báo cáo sử dụng đồng bộ sáu biểu đồ phiên bản v3 được lưu tại:

`results/lightgbm/sparkov/figures/lightgbm_extended_v1_v3/`

Việc tách riêng thư mục tái tạo giúp bảo toàn các biểu đồ đã công bố
và hỗ trợ kiểm chứng kết quả thực nghiệm.

### 8.2. Xác minh bản thực nghiệm gốc

Bản clone chỉ chứa kết quả tổng hợp. Để xác minh toàn bộ study lock, cần
các file gốc theo danh sách `locked_files`, gồm dữ liệu đầu vào, cấu hình,
mô hình và dự đoán đã lưu tại máy thực nghiệm. Với đủ file và môi trường
ở mục 8, chạy lệnh chỉ kiểm tra sau từ thư mục gốc.

```shell
python -m src.models.run_development_holdout --study-id lightgbm_extended_v1 --lock-sha256 315120c70709135fa53840aea3c447b347b71ed73a38c66a621fc7b101c04c7d --check-only
```

Lệnh này kiểm tra các đầu vào đã khóa trước đánh giá. Kết quả holdout
được lưu riêng với checksum trong `run_metadata.json`. Checksum của
`data/splits/validation.parquet` được ghi nhận khi đánh giá holdout,
chưa được ràng buộc trực tiếp trong study lock trước đó.

### 8.3. Tái lập phần tuning trong một lần chạy riêng

Chỉ thực hiện khi nhóm phê duyệt một lần huấn luyện mới. Cần môi trường
theo mục 8, `requirements.txt` và các đầu vào đúng phiên bản của nhóm:

- `data/processed/transactions.parquet` để đối chiếu checksum nguồn.
- `data/splits/` gồm `train.parquet`, `split_manifest.parquet` và `split_metadata.json`.
- `data/features/behavioral_v1/` gồm `train.parquet` và `metadata.json`.

Chọn các run ID chưa dùng. Chạy `src.models.run_feature_ablation` trước
với `--run-id` mới. Sau đó chạy `src.models.run_sensitivity`,
`src.models.run_optimization` và `src.models.run_temporal_window`.
Mỗi module sau nhận `--run-id` riêng và `--fa-run-id` trỏ tới lần ablation
vừa tạo. Đối chiếu split hash, số hàng và metric với bản gốc.

Dừng ở cuối tuning. Danh sách `RUNS` trong `freeze_development_study.py`
và đường dẫn của script vẽ hình đang cố định cho v1. Chỉ đổi `--study-id`
sẽ vẫn đọc các lần chạy v1. Một nghiên cứu khác cần cấu hình nguồn riêng
và quy trình phê duyệt riêng trước khi đánh giá. Giữ nguyên lock và kết quả v1.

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

Riêng script vẽ hình kiểm tra SHA-256 của CSV đọc được trước. Nếu khác,
script thử đúng một phép chuyển toàn bộ LF sang CRLF hoặc ngược lại trong
bộ nhớ và yêu cầu checksum khớp metadata. Manifest hình ghi cả hai hash.
Cách xử lý này không thay đổi file gốc hoặc quy tắc xác minh study lock.
