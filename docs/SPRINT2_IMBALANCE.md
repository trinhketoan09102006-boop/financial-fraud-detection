# BÁO CÁO SPRINT 2 – XỬ LÝ MẤT CÂN BẰNG DỮ LIỆU (E7–E10)

## 1. Mục tiêu

Đánh giá và kiểm chứng tác động của ba chiến lược xử lý mất cân bằng dữ liệu (`undersampling`, `oversampling`, `class_weight`) đối với bài toán phát hiện gian lận tài chính trên bộ dữ liệu Sparkov (đóng góp C2), thông qua bốn thí nghiệm E7–E10.

Cụ thể:

- Chọn chiến lược xử lý mất cân bằng tốt nhất (B) trên mô hình nền đã chốt từ E4–E6 (A = `lgbm`) kết hợp tập đặc trưng hành vi (`behavioral_v1`) để tạo mô hình M4.
- Khép kín ma trận ablation M1–M4 bằng thí nghiệm E10 (áp dụng chiến lược B trên tập đặc trưng gốc `baseline_v1`) để tạo mô hình M3.
- Phân tích đánh đổi giữa hiệu năng xếp hạng (PR-AUC / Average Precision), phân bố mẫu huấn luyện và thời gian huấn luyện, sẵn sàng bàn giao cho bước chọn ngưỡng trên tập validation và đánh giá cuối trên tập test khóa.

---

## 2. Thiết lập thực nghiệm

- Bộ dữ liệu: Sparkov.
- Mô hình nền cố định (A): LightGBM (`lgbm`), giữ nguyên toàn bộ hyperparameters từ Sprint 1 (E3) và Sprint 2 (E6):
  - `n_estimators=100`, `learning_rate=0.05`, `num_leaves=15`, `n_jobs=4`, `random_state=42`, `verbosity=-1`.
- Random seed: `42`.
- Tập đánh giá: Validation (giữ nguyên phân phối tự nhiên).
- Chỉ số đánh giá chính: Average Precision (`average_precision` / PR-AUC).

### 2.1. Phân chia dữ liệu và nguyên tắc chống rò rỉ

| Tập dữ liệu | Số giao dịch | Số giao dịch gian lận | Tỷ lệ gian lận |
|---|---:|---:|---:|
| Train | 1.037.340 | 5.968 | 0,5753% |
| Validation | 259.335 | 1.538 | 0,5931% |

Toàn bộ quá trình tiền xử lý (`SimpleImputer`, `StandardScaler`, `OneHotEncoder`) và tái lấy mẫu (`RandomUnderSampler`, `RandomOverSampler`) hoặc tính trọng số lớp (`scale_pos_weight`) chỉ được fit và thực thi duy nhất trên tập `train`. Tập `validation` được giữ nguyên phân phối tự nhiên; tập `test` hoàn toàn không được sử dụng trong bước huấn luyện hay chọn chiến lược B.

### 2.2. Cấu hình các chiến lược mất cân bằng

Theo `configs/imbalance/imbalance.yaml`:

| Thí nghiệm | Chiến lược | Tham số cấu hình | Cơ chế áp dụng trên tập train |
|---|---|---|---|
| E7 | `undersampling` | `RandomUnderSampler(sampling_strategy=0.1, random_state=42)` | Giữ nguyên 5.968 mẫu gian lận, lấy mẫu ngẫu nhiên không lặp lớp bình thường xuống còn 59.680 mẫu (tỷ lệ `pos/neg = 1:10`). |
| E8, E10 | `oversampling` | `RandomOverSampler(sampling_strategy=0.1, random_state=42)` | Giữ nguyên 1.031.372 mẫu bình thường, nhân bản ngẫu nhiên mẫu gian lận lên 103.137 mẫu (tỷ lệ `pos/neg = 1:10`). |
| E9 | `class_weight` | `scale_pos_weight: auto` (`n_neg / n_pos = 172.817024`) | Giữ nguyên số lượng mẫu train, tăng trọng số phạt hàm mất mát cho lớp thiểu số; tự động xóa `class_weight` / `is_unbalance` để tránh xung đột trong LightGBM. |

---

## 3. Kết quả thực nghiệm E7–E10

### 3.1. Bảng 1 – So sánh phân bố mẫu trước và sau xử lý (`sample_counts.csv`)

| Thí nghiệm | Chiến lược | Before Total | Before Neg | Before Pos | Before Pos Rate | After Total | After Neg | After Pos | After Pos Rate | Biến động số dòng train |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| E7 | `undersampling` | 1.037.340 | 1.031.372 | 5.968 | 0,005753 (0,58%) | 65.648 | 59.680 | 5.968 | 0,090909 (9,09%) | -93,67% (còn 6,33%) |
| E8 | `oversampling` | 1.037.340 | 1.031.372 | 5.968 | 0,005753 (0,58%) | 1.134.509 | 1.031.372 | 103.137 | 0,090909 (9,09%) | +9,37% (109,37%) |
| E9 | `class_weight` | 1.037.340 | 1.031.372 | 5.968 | 0,005753 (0,58%) | 1.037.340 | 1.031.372 | 5.968 | 0,005753 (0,58%) | 0,00% (100,00%) |
| E10 | `oversampling` | 1.037.340 | 1.031.372 | 5.968 | 0,005753 (0,58%) | 1.134.509 | 1.031.372 | 103.137 | 0,090909 (9,09%) | +9,37% (109,37%) |

### 3.2. Bảng 2 – Kết quả thực nghiệm E7–E10 và đối chiếu mốc M2 (E6)

Mốc đối chứng không cân bằng trên cùng mô hình `lgbm` và tập đặc trưng `behavioral_v1` là E6 (M2) với `Validation AP = 0.895090` (`0.8950904427038952`, thời gian fit `6.36s`).

| Thí nghiệm | Tập đặc trưng | Chiến lược | Số mẫu train thực tế | Validation AP (PR-AUC) | Chênh lệch AP vs E6 (`0.895090`) | Cải thiện tương đối (%) | Thời gian fit (s) |
|---|---|---|---:|---:|---:|---:|---:|
| E7 | `behavioral_v1` (19 cột) | `undersampling` | 65.648 | 0.898917 | +0.003827 | +0,43% | 4,62 |
| E8 | `behavioral_v1` (19 cột) | `oversampling` | 1.134.509 | 0.900782 | +0.005692 | +0,64% | 8,56 |
| E9 | `behavioral_v1` (19 cột) | `class_weight` | 1.037.340 | 0.878508 | -0.016582 | -1,85% | 8,21 |
| E10 | `baseline_v1` (9 cột) | `oversampling` | 1.134.509 | 0.870198 | -0.024892 | -2,78% | 5,99 |

*(Lưu ý: nếu so trực tiếp với mốc gốc không cân bằng `E3 / M1 = 0.880187` trên `baseline_v1`, `E10 / M3` giảm `-0.009989`, tương đương `-1,13%`.)*

### 3.3. Bảng 3 – Tổng hợp 4 cấu hình Ablation M1–M4 (Validation)

| Cấu hình | Thí nghiệm | Mô hình | Tập đặc trưng | Chiến lược | Validation AP | Thời gian fit (s) | Model Artifact (`.joblib`) | Model SHA-256 |
|---|---|---|---|---|---:|---:|---|---|
| M1 | E3 | `lgbm` | `baseline_v1` (9 cột) | `none` | 0.880187 | 3,69 | *(Không xuất file local ở Sprint 1)* | — |
| M2 | E6 | `lgbm` | `behavioral_v1` (19 cột) | `none` | 0.895090 | 6,36 | `artifacts/models/behavioral/lgbm.joblib` | `9094131d67cbab06e10517a3d6275ef4c7d45ef67adb689476dcca8b78004cc7` |
| M3 | E10 | `lgbm` | `baseline_v1` (9 cột) | `oversampling` | 0.870198 | 5,99 | `artifacts/models/imbalance/sparkov/baseline_v1/lgbm_oversampling.joblib` | `7984e34c271dee42676528bb8ec89fff83ad97d835d6ab9397591392f7af57ef` |
| M4 | E8 | `lgbm` | `behavioral_v1` (19 cột) | `oversampling` | 0.900782 | 8,56 | `artifacts/models/imbalance/sparkov/behavioral_v1/lgbm_oversampling.joblib` | `fd70d15cb96605c0434bc17ea58d64fabe501d1419634d4a7503d83627fb7b4f` |

---

## 4. Phân tích đánh đổi & Lý do chốt `B = oversampling`

### 4.1. Lý do chọn `oversampling` làm chiến lược B (`M4 = E8`, `M3 = E10`)

- Trong ba thí nghiệm E7–E9 trên tập `behavioral_v1`, `oversampling` (E8) đạt Validation AP cao nhất là `0.900782`, vượt qua mốc không cân bằng `E6 (0.895090)` thêm `+0.005692` (`+0,64%`) và vượt mốc `M1 (0.880187)` thêm `+0.020595` (`+2,34%`).
- Dựa theo tiêu chí chọn mô hình/chiến lược đã thống nhất trên tập validation (ưu tiên PR-AUC cao nhất), `oversampling` được chốt làm chiến lược B, từ đó xác định mô hình cuối cùng M4 = E8 và hoàn tất M3 = E10.

### 4.2. Phân tích đánh đổi giữa chất lượng, dữ liệu và chi phí huấn luyện

- `undersampling` (E7): Đạt `AP = 0.898917` (cũng vượt mốc `E6` thêm `+0,43%`) và có thời gian fit nhanh nhất (`4,62s`) vì chỉ sử dụng `65.648` mẫu (`6,33%` tập train gốc). Tuy nhiên, việc loại bỏ `93,67%` mẫu lớp bình thường làm mất một phần thông tin phân bố nền, khiến AP vẫn thấp hơn `oversampling` (`0.898917` vs `0.900782`). Dù vậy, đây là lựa chọn rất hiệu quả nếu bị ràng buộc tài nguyên tính toán.
- `oversampling` (E8): Tăng nhẹ kích thước tập train lên `1.134.509` dòng (`+9,37%`) và thời gian fit tăng lên `8,56s` (chậm hơn E6 khoảng `2,20s`, chậm hơn E7 khoảng `3,94s`). Bù lại, mô hình giữ lại 100% thông tin lớp 0 đồng thời tăng mật độ mẫu gian lận lên mức `9,09%`, giúp đạt PR-AUC cao nhất trong toàn bộ thí nghiệm (`0.900782`). Chi phí `~8,56s` vẫn hoàn toàn nhẹ nhàng trên CPU cá nhân.
- `class_weight` (E9): Giữ nguyên `1.037.340` dòng train nhưng `AP` giảm xuống còn `0.878508` (`-1,85%` so với E6), thời gian fit `8,21s`. Nguyên nhân là trọng số `scale_pos_weight = 172.817024` quá lớn: khi ép phạt cực mạnh trên từng mẫu gian lận đơn lẻ với cấu hình cây nông cố định (`num_leaves=15`, `n_estimators=100`), thuật toán gradient boosting dễ bị lệch ngưỡng tách nhánh và overfit vào các mẫu dương tính nhiễu/biên, làm giảm độ chính xác xếp hạng trên tập validation tự nhiên.

### 4.3. Lý giải kết quả E10 (`M3 = 0.870198 < M1 = 0.880187` và `< M4 = 0.900782`)

- Khi áp dụng cùng chiến lược `oversampling` lên tập đặc trưng gốc `baseline_v1` (E10 / M3), `Validation AP` giảm từ `0.880187` (`M1`) xuống `0.870198` (`-1,13%`), trái ngược hoàn toàn với xu hướng tăng từ `0.895090` (`M2`) lên `0.900782` (`M4`) khi có đặc trưng hành vi.
- Kết quả này cho thấy tác dụng cộng hưởng giữa đặc trưng hành vi và xử lý mất cân bằng:
  - Với 9 đặc trưng gốc (`baseline_v1`), không gian biểu diễn còn sự chồng lấn lớn giữa giao dịch hợp lệ và gian lận; việc nhân bản lặp lại nguyên bản các điểm gian lận (`RandomOverSampler`) vô tình khuếch đại nhiễu ở vùng chồng lấn, khiến mô hình sinh thêm báo động giả.
  - Ngược lại, 10 đặc trưng hành vi (`behavioral_v1`) tách biệt rõ hơn hành vi bất thường theo lịch sử thẻ; khi kết hợp với `oversampling`, mô hình có đủ mật độ mẫu dương tính ở các vùng đặc trưng đặc thù để học ranh giới phân tách hiệu quả hơn.

---

## 5. Kiểm thử & Khả năng tái lập

### 5.1. Kiểm thử mã nguồn

- Unit test module imbalance (`python -m pytest tests/test_imbalance.py -q`): 16/16 PASS (bao gồm luồng `behavioral_v1` 19 cột, làm sạch tham số xung đột LightGBM, lưu/nạp lại `.joblib`, và các trường hợp biên/lỗi).
- Regression test toàn dự án (`python -m pytest -q`): 229 passed, 1 skipped (chỉ có 1 cảnh báo Pandas deprecation từ `tests/test_behavioral_features.py`, không thuộc module imbalance).

### 5.2. Môi trường thực nghiệm

- Phiên bản môi trường:

| Thành phần | Phiên bản |
|---|---|
| Python | `3.13.7` |
| pandas | `3.1.2` |
| NumPy | `2.5.5` |
| PyArrow | `26.0.1` |
| scikit-learn | `1.9.1` |
| LightGBM | `4.7.0` |
| imbalanced-learn | `0.14.2` |
| joblib | `1.6.0` |

### 5.3. Lệnh chạy lại thực nghiệm E7–E10

Kiểm tra hợp đồng dữ liệu và schema trước khi chạy:

```powershell
.\.venv\Scripts\python.exe -m src.imbalance.run_imbalance --dataset sparkov --feature-set behavioral_v1 --check-only
```

Chạy E7–E9 (`behavioral_v1` với `lgbm` qua 3 chiến lược `undersampling`, `oversampling`, `class_weight`):

```powershell
.\.venv\Scripts\python.exe -m src.imbalance.run_imbalance --dataset sparkov --feature-set behavioral_v1 --model-id lgbm
```

Chạy E10 (`baseline_v1` với `lgbm` và chiến lược `oversampling` đã chọn):

```powershell
.\.venv\Scripts\python.exe -m src.imbalance.run_imbalance --dataset sparkov --feature-set baseline_v1 --model-id lgbm --strategies oversampling
```

---

## 6. Kết quả đầu ra

### 7.1. Kết quả và metadata (`results/imbalance/sparkov/`)

- E7–E9 (`behavioral_v1`):
  - `results/imbalance/sparkov/behavioral_v1/metrics.csv`
  - `results/imbalance/sparkov/behavioral_v1/sample_counts.csv`
  - `results/imbalance/sparkov/behavioral_v1/run_metadata.json` 
  - Predictions trên validation:
    - `lgbm_undersampling_predictions.csv`
    - `lgbm_oversampling_predictions.csv` 
    - `lgbm_class_weight_predictions.csv` 
- E10 (`baseline_v1`):
  - `results/imbalance/sparkov/baseline_v1/metrics.csv` 
  - `results/imbalance/sparkov/baseline_v1/sample_counts.csv`
  - `results/imbalance/sparkov/baseline_v1/run_metadata.json`
  - Prediction trên validation:
    - `lgbm_oversampling_predictions.csv`

### 7.2. Model artifacts

- M3 (`E10`): `artifacts/models/imbalance/sparkov/baseline_v1/lgbm_oversampling.joblib`
- M4 (`E8`): `artifacts/models/imbalance/sparkov/behavioral_v1/lgbm_oversampling.joblib`
- Các model tham chiếu thêm: `lgbm_undersampling.joblib` (E7) và `lgbm_class_weight.joblib` (E9) trong `artifacts/models/imbalance/sparkov/behavioral_v1/`.
