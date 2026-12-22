# IM-02: Phân tích các phương pháp xử lý mất cân bằng cho LightGBM (RQ5)

Báo cáo này trả lời câu hỏi nghiên cứu trọng tâm **RQ5**: *"Các phương pháp xử lý mất cân bằng ảnh hưởng thế nào đến LightGBM?"* thông qua việc tổng hợp thực nghiệm E3 (M1), E6 (M2), E7–E9, E10 (M3) và M4, phân tích cơ chế thuật toán trên LightGBM, đối chứng với cấu hình thực tế trong kho mã nguồn và kiểm chứng tác động khác nhau của `oversampling` giữa `baseline_v1` và `behavioral_v1`.

- **Tệp nguồn chính:**
  - Cấu hình & code: `configs/imbalance/imbalance.yaml`, `configs/models/{baseline,behavioral}.yaml`, `src/imbalance/{strategies,trainer,run_imbalance}.py`, `src/models/preprocessing.py`
  - Kết quả E1–E10: `results/baseline/sparkov/metrics.csv`, `results/behavioral/sparkov/{metrics.csv,run_metadata.json}`, `results/imbalance/sparkov/behavioral_v1/{metrics.csv,sample_counts.csv,run_metadata.json}`, `results/imbalance/sparkov/baseline_v1/{metrics.csv,sample_counts.csv,run_metadata.json}`
  - Kết quả legacy/đối chứng phụ (tách riêng): `results/imbalance/sparkov/{metrics.csv,sample_counts.csv}`, `results/evaluation/sparkov/validation/validation_metrics.csv`, `results/imbalance/sparkov_lr/metrics.csv`, `results/imbalance/sparkov_rf/metrics.csv`
  - Ablation & kiểm định: `results/evaluation/sparkov/ablation/lock.json`, `results/evaluation/sparkov/ablation/validation/ablation_validation.csv`, `results/evaluation/sparkov/ablation/test/{ablation_test.csv,rq_comparisons.csv}`, `results/evaluation/sparkov/ablation/error_analysis/{disagreement_m1_m4.csv,feature_importance.csv,segments.csv}`
  - Phân tích đặc trưng hành vi: `results/features/sprint2/{train_class_differences.csv,train_feature_by_class.csv,cold_start_train_fraud.csv}`, `docs/trung/sprint2/{02_BEHAVIORAL_FEATURE_ANALYSIS.md,04_COLD_START_ANALYSIS.md}`
- **Kết quả xuất ra bởi script:** `results/imbalance/analysis/im02_method_comparison.csv`, `results/imbalance/analysis/im02_behavioral_vs_baseline_effect.csv`, `results/imbalance/analysis/03_im02_methods_comparison.png`

---

## 1. Tổng hợp thực nghiệm E3, E6, E7–E10 (Validation và Test đã khóa)

### 1.1. Bảng Validation (LightGBM chính thức, tách riêng khỏi Test)

Tất cả thí nghiệm đều dùng chung split hash, seed `42` và siêu tham số LightGBM cố định (`n_estimators=100`, `learning_rate=0.05`, `num_leaves=15`, `n_jobs=4`). Tập Validation có `259,335` giao dịch (`1,538` gian lận, `0.5931%`).

| Thí nghiệm (Cấu hình) | Tập đặc trưng | Chiến lược | Mẫu trước → sau (Pos / Tổng) | `train_seconds` (tổng, s)\* | AP (PR-AUC) | $\Delta$AP so với mốc | Threshold (`FPR ≤ 1%`) | Recall | Precision | F1 | FPR | Alert Rate |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **E3 (M1)** | `baseline_v1` | `none` | `5,968 / 1,037,340` → không đổi | 3.66 | 0.880187 | mốc E3 | 0.0164 | 0.9428 | 0.3601 | 0.5211 | 0.01000 | 0.01553 |
| **E10 (M3)** | `baseline_v1` | `oversampling` (0.1) | `5,968 / 1,037,340` → `103,137 / 1,134,509` | 5.99 | 0.870198 | -0.009989 (-1.13%) | 0.3076 | 0.9454 | 0.3611 | 0.5226 | 0.00998 | 0.01553 |
| **E6 (M2)** | `behavioral_v1` | `none` | `5,968 / 1,037,340` → không đổi | 5.65 | 0.895090 | mốc E6 | 0.0111 | 0.9525 | 0.3624 | 0.5251 | 0.01000 | 0.01559 |
| **E7** | `behavioral_v1` | `undersampling` (0.1) | `5,968 / 1,037,340` → `5,968 / 65,648` | 4.62 | 0.898917 | +0.003827 (+0.43%) | 0.2302\* | 0.9538 | 0.3628 | 0.5257 | 0.00999 | 0.01559 |
| **E8 (M4)** | `behavioral_v1` | `oversampling` (0.1) | `5,968 / 1,037,340` → `103,137 / 1,134,509` | 8.56 | **0.900782** | **+0.005692 (+0.64%)** | 0.2242 | 0.9525 | 0.3624 | 0.5251 | 0.01000 | 0.01559 |
| **E9** | `behavioral_v1` | `class_weight` (auto) | `5,968 / 1,037,340` → không đổi (`spw=172.82`) | 8.21 | 0.878508 | -0.016582 (-1.85%) | 0.7736\* | 0.9428 | 0.3601 | 0.5211 | 0.01000 | 0.01553 |

*\*Ghi chú:* Ngưỡng của M1–M4 đọc trực tiếp từ `ablation/validation/ablation_validation.csv`. E7 và E9 không nằm trong bộ khóa M1–M4 nên ngưỡng `FPR ≤ 1%` được tính lại chỉ đọc trên tệp dự đoán validation `results/imbalance/sparkov/behavioral_v1/lgbm_{undersampling,class_weight}_predictions.csv` bằng đúng hàm `src.evaluation.threshold.threshold_for_fpr` (không chạm tập Test). Về `train_seconds`: trong `src/models/train.py` (`E3/M1`, `E6/M2`), `train_seconds` gồm **`prep + fit`**; trong `src/imbalance/trainer.py` (`E7`, `E8/M4`, `E9`, `E10/M3`, run cũ `baseline_v1`), `train_seconds` gồm **`prep + resample + fit`**. Chênh lệch giữa các phiên chạy cùng AP — như `E10` (`5.99s`) so với run cũ `baseline_v1 oversampling` (`3.94s`), hoặc `E6` khóa ablation (`5.65s`) so với `results/behavioral/sparkov/metrics.csv` (`6.36s`) — là biến thiên đo lường giữa các phiên chạy và môi trường.

![So sánh E3, E6, E7-E10 trên tập Validation](../../results/imbalance/analysis/03_im02_methods_comparison.png)

### 1.2. Bảng Test đã khóa (`M1–M4`) và kiểm định bootstrap

Tập Test có `555,719` giao dịch (`2,145` gian lận, `0.3860%`). Toàn bộ ngưỡng giữ nguyên từ Validation (`validation (locked)`).

| Cấu hình (Thí nghiệm) | Tập đặc trưng | Chiến lược | AP (PR-AUC) | ROC-AUC (tham chiếu) | Threshold (khóa) | Recall | Precision | F1 | FPR | Alert Rate |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **M1 (E3)** | `baseline_v1` | `none` | 0.830078 | 0.992034 | 0.0164 | 0.9179 | 0.2780 | 0.4267 | 0.00924 | 0.01275 |
| **M3 (E10)** | `baseline_v1` | `oversampling` | 0.821340 | 0.995444 | 0.3076 | 0.9245 | 0.2804 | 0.4303 | 0.00919 | 0.01272 |
| **M2 (E6)** | `behavioral_v1` | `none` | 0.844543 | 0.994126 | 0.0111 | **0.9319** | **0.2932** | **0.4460** | **0.00871** | **0.01227** |
| **M4 (E8)** | `behavioral_v1` | `oversampling` | **0.855711** | **0.995809** | 0.2242 | 0.9296 | 0.2824 | 0.4332 | 0.00915 | 0.01271 |

Kết quả bootstrap trên Test (`n=500`, `seed=42`, đọc từ `results/evaluation/sparkov/ablation/test/rq_comparisons.csv`):

| Mã RQ | So sánh | Chỉ số | Chênh lệch (`B − A`) | KTC 95% | Tỷ lệ mẫu B tốt hơn A\* | Có ý nghĩa 95% |
|---|---|---|---:|---|---:|---|
| RQ1a | M1 → M2 (hành vi, không cân bằng) | AP | +0.014465 | `[-0.001649, +0.031545]` | 0.954 | Không |
| **RQ1b** | **M3 → M4 (hành vi, có oversampling)** | **AP** | **+0.034371** | **`[+0.027922, +0.041520]`** | **1.000** | **Có** |
| RQ2a | M1 → M3 (oversampling trên `baseline_v1`) | AP | -0.008738 | `[-0.017996, +0.000077]` | 0.026 | Không |
| RQ2b | M2 → M4 (oversampling trên `behavioral_v1`) | AP | +0.011168 | `[-0.003242, +0.025453]` | 0.906 | Không |
| RQ2b | M2 → M4 (ở ngưỡng khóa `FPR ≤ 1%`) | Recall | -0.002331 | `[-0.010315, +0.006114]` | 0.268 | Không |
| RQ2b | M2 → M4 (ở ngưỡng khóa `FPR ≤ 1%`) | FPR | +0.000446 | `[+0.000221, +0.000659]` | 0.000 | Có (M4 tệ hơn) |
| RQ2b | M2 → M4 (ở ngưỡng khóa `FPR ≤ 1%`) | Precision | -0.010755 | `[-0.016467, -0.005466]` | 0.000 | Có (M4 tệ hơn) |
| **RQ3** | **M1 → M4 (toàn hệ thống)** | **AP** | **+0.025633** | **`[+0.015588, +0.036221]`** | **1.000** | **Có** |
| **RQ3** | **M1 → M4 (toàn hệ thống)** | **Recall** | **+0.011655** | **`[+0.001873, +0.021498]`** | **0.990** | **Có** |

*\*Trong `src/evaluation/stats.py` (`paired_bootstrap`), với `FPR` giá trị thấp hơn là tốt hơn (`d < 0`), còn với `AP`, `Recall` và `Precision` giá trị cao hơn là tốt hơn (`d > 0`).*

Cần đọc các con số này một cách trung thực: **M4 (oversampling + behavioral_v1) đạt AP cao nhất cả trên Validation (`0.900782`) lẫn Test (`0.855711`), nhưng riêng hiệu ứng biên của `oversampling` (`M2 → M4`, RQ2b) chưa đạt ý nghĩa thống kê ở mức 95% trên Test.** Hơn nữa, cả `M2` và `M4` đều khóa ngưỡng theo `FPR_val ≤ 1%` và đều chịu chung mức giảm tỷ lệ gian lận từ Validation sang Test, nên không thể quy nguyên nhân cho con số ngưỡng `0.2242` cao hơn `0.0111`. Số liệu thực tế trong `ablation_test.csv` cho thấy trên Test, `M4` bắt ít hơn `M2` 5 ca gian lận (`TP = 1,994` vs `1,999`) nhưng sinh thêm **`247` báo động giả** (`FP = 5,067` vs `4,820`), khiến Precision giảm (`0.2824` vs `0.2932`) và FPR tăng (`0.00915` vs `0.00871`) — tức là phân phối/mật độ điểm đuôi quanh ngưỡng cắt trên Test của `M4` kém chặt hơn `M2`.

### 1.3. Đối chứng phụ ngoài E7–E10: run cũ của LightGBM, LR và RF trên `baseline_v1`

Tách riêng để **không trộn lẫn** với chuỗi E7–E10 chính thức (`behavioral_v1` + E10):

| Nhóm nguồn (commit) | Mô hình | Chiến lược | AP Validation | $\Delta$AP vs `none` cùng mô hình | `train_seconds` (tổng, s) |
|---|---|---|---:|---:|---:|
| Run cũ `baseline_v1` (`9dc96074`) | LightGBM | `undersampling` (0.1) | 0.866200 | -0.013987 | 2.28 |
| Run cũ `baseline_v1` (`9dc96074`) | LightGBM | `oversampling` (0.1) | 0.870198 | -0.009989 | 3.94 |
| Run cũ `baseline_v1` (`9dc96074`) | LightGBM | `class_weight` (auto) | **0.788807** | **-0.091380** | 3.65 |
| Phụ `sparkov_lr` (`441144fa`) | LR (mốc E1: `0.240788`) | `undersampling` (0.1) | 0.232772 | -0.008016 | 3.28 |
| Phụ `sparkov_lr` (`441144fa`) | LR (mốc E1: `0.240788`) | `oversampling` (0.1) | 0.233528 | -0.007260 | 10.92 |
| Phụ `sparkov_lr` (`441144fa`) | LR (mốc E1: `0.240788`) | `class_weight="balanced"` | 0.168161 | -0.072627 | 14.75 |
| Phụ `sparkov_rf` (`441144fa`) | RF (mốc E2: `0.855569`) | `undersampling` (0.1) | 0.813701 | -0.041868 | 4.60 |
| Phụ `sparkov_rf` (`441144fa`) | RF (mốc E2: `0.855569`) | `oversampling` (0.1) | **0.875412** | **+0.019843** | 243.04 |
| Phụ `sparkov_rf` (`441144fa`) | RF (mốc E2: `0.855569`) | `class_weight="balanced"` | 0.859731 | +0.004162 | 144.03 |

Điểm đáng chú ý là **ba họ mô hình phản ứng rất khác nhau trên cùng `baseline_v1`**:
- **Logistic Regression** là mô hình tuyến tính, bị giới hạn mạnh bởi tính phi tuyến của gian lận (AP gốc chỉ `0.241`); cả ba chiến lược đều làm giảm AP, nặng nhất là `class_weight="balanced"` (`-0.0726`).
- **Random Forest** chia nhánh theo Gini/entropy với bagging sâu, không dùng gradient/hessian tích lũy. Nhân bản lớp dương (`oversampling`) làm tăng số lượng và tần suất xuất hiện của các mẫu dương hiện có trong từng bootstrap tree (nhân bản nguyên xi không tạo thêm đa dạng thông tin mới) và tăng AP rõ rệt (`+0.0198`), dù chi phí fit vọt lên `243s`. Ngược lại, `undersampling` loại bỏ **`94.21%` lớp âm** (`(1,031,372 − 59,680) / 1,031,372`, tương đương loại `93.67%` tổng số dòng train), khiến phương sai rừng tăng mạnh (`-0.0419`).
- **LightGBM** tối ưu hóa Weighted Binary Cross-Entropy qua boosting cây nông (`num_leaves=15`). Trọng số quá lớn (`scale_pos_weight = 172.82`) làm biến dạng Hessian/gain tách nhánh và gây tụt AP nghiêm trọng trên `baseline_v1` (`-0.0914`), trong khi trên `behavioral_v1` mức tụt nhẹ hơn (`-0.0166`).

---

## 2. Cơ chế 5 phương pháp và tác động trực tiếp đến LightGBM

### 2.1. Random Undersampling

Giữ nguyên toàn bộ `5,968` mẫu gian lận và rút ngẫu nhiên không hoàn lại `59,680` mẫu lớp `0` (tỷ lệ `pos/neg = 0.1`, còn `65,648` dòng = `6.33%` tập train). Với LightGBM, số mẫu mỗi lá giảm mạnh nên thuật toán leaf-wise tìm split nhanh hơn (`4.62s` ở E7, nhanh nhất trong E6–E9), nhưng histogram của lớp `0` bị nhiễu hơn ở các vùng hiếm (merchant ít gặp, giao dịch giá trị cao hợp lệ). Kết quả thực tế: cải thiện nhẹ AP trên `behavioral_v1` (`+0.0038`) nhưng giảm trên `baseline_v1` (`-0.0140`).

### 2.2. Random Oversampling

Giữ nguyên toàn bộ `1,031,372` mẫu lớp `0` và nhân bản ngẫu nhiên có hoàn lại mẫu gian lận từ `5,968` lên `103,137` (tăng gấp `17.28` lần; tổng `1,134,509` dòng = `109.37%` tập train). Không mất thông tin nền của lớp âm, đồng thời tăng tổng Hessian của lớp dương ở các lá chứa mẫu gian lận nên LightGBM dễ tạo nhánh tách sâu hơn cho gian lận (đổi lại threshold tại `FPR ≤ 1%` bị đẩy từ `~0.011–0.016` lên `~0.224–0.308`). Nhược điểm là việc nhân bản nguyên xi dễ khiến mô hình học thuộc các điểm gian lận nhiễu hoặc điểm ngoại lệ trong không gian đặc trưng chồng lấn.

### 2.3. Class Weight (`scale_pos_weight` trong LightGBM vs `class_weight="balanced"` ở LR/RF)

Trong repo (`src/imbalance/strategies.py`), `lr` và `rf` dùng `class_weight="balanced"` với công thức hai lớp cân bằng:

$$w_c = \frac{N}{2 N_c}$$

Trên tập train Sparkov (`N = 1,037,340`, `N_neg = 1,031,372`, `N_pos = 5,968`), công thức này cho `w_1 = 86.9085` và `w_0 = 0.5029`, tức là **tỷ lệ phạt tương đối `w_1 / w_0 = 172.817024`** — giống hệt `scale_pos_weight = auto = N_neg / N_pos` của `lgbm`. Điểm khác biệt duy nhất là hệ số chuẩn hóa tổng thể `~0.5029`: nếu dùng trực tiếp trong boosting có hằng số điều chuẩn `reg_lambda` cố định thì tổng Hessian $H_j$ sẽ giảm xấp xỉ một nửa so với `scale_pos_weight`.

Riêng `lgbm` dùng `scale_pos_weight = N_neg / N_pos = 172.817024` (giữ nguyên trọng số lớp âm bằng `1`, nhân trọng số lớp dương lên `172.82`). So với `oversampling` tỷ lệ `0.1` (tương đương hệ số nhân hiệu dụng chỉ ~`17.28×`), `scale_pos_weight = auto` mạnh gấp **10 lần**. Khi kết hợp với cấu hình `learning_rate=0.05`, `num_leaves=15`, `n_estimators=100` và không điều chỉnh `min_child_weight`/`reg_lambda`, tổng Hessian bị phình ở các vùng gian lận thưa, làm giảm mạnh độ mịn xếp hạng (`E9: 0.8785`, run cũ `baseline_v1: 0.7888`).

### 2.4. Cost-sensitive Learning

Phân biệt hai dạng:
- **Chi phí cố định theo lớp:** đặt chi phí bỏ sót gian lận $C_{\text{FN}}$ lớn hơn chi phí báo động giả $C_{\text{FP}}$. Về mặt tối ưu hóa, điều này tương đương đặt $w_{\text{pos}} = C_{\text{FN}} / C_{\text{FP}}$ trong hàm mất mát có trọng số (đã được mô phỏng gián tiếp qua `scale_pos_weight`).
- **Chi phí theo giao dịch (instance-dependent, ví dụ theo `amt`):** gắn trọng số $c_i$ tỷ lệ với giá trị giao dịch `amt` bị mất nếu bỏ sót gian lận. Dự án hiện **chưa bật** `sample_weight` theo `amt`, nên mô hình coi bỏ sót một giao dịch \$5 và một giao dịch \$1,000 là như nhau. Đây là hướng mở rộng hợp lý nếu có bài toán tối ưu tổn thất tài chính thực tế.

### 2.5. Weighted Binary Cross-Entropy (chứng minh ảnh hưởng lên LightGBM)

Với raw margin $z_i = F(x_i)$ và xác suất dự đoán $p_i = \sigma(z_i) = \frac{1}{1 + e^{-z_i}}$, hàm mất mát Weighted BCE cho mẫu $i$ (trọng số $w_i = w_{\text{pos}}$ nếu $y_i = 1$, $w_i = 1$ nếu $y_i = 0$) là:

$$\mathcal{L}_w(y_i, z_i) = -w_i \big[ y_i \ln p_i + (1 - y_i) \ln(1 - p_i) \big]$$

Lấy đạo hàm bậc nhất (Gradient $g_i$) và bậc hai (Hessian $h_i$) theo raw margin $z_i$:

$$g_i = \frac{\partial \mathcal{L}_w}{\partial z_i} = w_i (p_i - y_i), \qquad h_i = \frac{\partial^2 \mathcal{L}_w}{\partial z_i^2} = w_i\, p_i (1 - p_i)$$

Trong mỗi lá $j$ của cây tăng cường LightGBM (với hệ số điều chuẩn L2 là $\lambda$), giá trị lá tối ưu $v_j^*$ và điểm lợi tách nhánh (split gain) phụ thuộc trực tiếp vào tổng gradient $G_j = \sum_{i \in I_j} g_i$ và tổng hessian $H_j = \sum_{i \in I_j} h_i$:

$$v_j^* = -\frac{G_j}{H_j + \lambda}, \qquad \text{Gain} \approx \frac{1}{2}\left[\frac{G_L^2}{H_L + \lambda} + \frac{G_R^2}{H_R + \lambda} - \frac{(G_L + G_R)^2}{H_L + H_R + \lambda}\right]$$

Khi tăng $w_{\text{pos}}$ (ví dụ từ `1` lên `172.82`), mọi mẫu gian lận kéo tổng gradient âm mạnh hơn và làm tăng $H_j$ ở các lá có mẫu dương:
1. **Dịch chuyển log-odds / xác suất:** Ở điểm cực tiểu kỳ vọng (không có $\lambda$), xác suất dự báo trong một lá thỏa mãn $\sum_{i \in I_j} w_i (p - y_i) = 0$, tức là:
   $$\text{logit}(\hat{p}_j) = \text{logit}(p_j^{\text{thực}}) + \ln(w_{\text{pos}})$$
   Điều này giải thích trực tiếp tại sao ngưỡng ở `FPR ≤ 1%` trên Validation tăng vọt theo đúng thứ tự độ lớn trọng số hiệu dụng: `E6 none` (`0.0111`) → `E8 oversampling 0.1` (`0.2242`, hệ số `~17.3×`) → `E9 class_weight auto` (`0.7736`, hệ số `172.82×`).
2. **Tác động lên cấu trúc cây leaf-wise:** LightGBM luôn chọn lá có Gain lớn nhất để tách tiếp. Khi $w_{\text{pos}}$ quá lớn, một cụm nhỏ mẫu gian lận ở vùng biên cũng tạo Gain rất cao và hút phần lớn ngân sách `num_leaves=15` của cây, bỏ quên việc tinh chỉnh ranh giới ở vùng lớp âm đông đúc. Hệ quả là xác suất xếp hạng bị bóp méo và AP sụt giảm.

---

## 3. Đối chiếu với code và cấu hình thực tế trong repo

Kiểm tra `src/imbalance/trainer.py`, `src/imbalance/strategies.py`, `src/models/preprocessing.py` và `configs/models/*.yaml`:

1. **Thứ tự xử lý:** `trainer.py` dòng `55` gọi `prep.fit_transform(X_train, y_train)` **trước** khi gọi `apply_undersampling` / `apply_oversampling` (dòng `64–74`). Thiết kế này giúp các thống kê tiền xử lý (`SimpleImputer(strategy="median")`, `StandardScaler()`, `OneHotEncoder(handle_unknown="ignore")`) được fit trên phân phối `train` tự nhiên, không bị lệch bởi việc nhân bản/loại bỏ mẫu. Validation và Test hoàn toàn chỉ gọi `transform`.
2. **Xử lý xung đột tham số LightGBM:** Khi `strategy == "class_weight"`, `trainer.py` dòng `79–80` chủ động xóa `class_weight` và `is_unbalance` trước khi gán `scale_pos_weight`.
3. **Tham số LightGBM thực tế đang bật:** Chỉ truyền 6 khóa `n_estimators=100`, `learning_rate=0.05`, `num_leaves=15`, `n_jobs=4`, `random_state=42`, `verbosity=-1`. Toàn bộ tham số điều chuẩn khác (`reg_lambda`, `reg_alpha`, `min_child_samples`, `min_child_weight`, `colsample_bytree`, `subsample`) giữ nguyên mặc định của LightGBM `4.7.0`. Điều này lý giải vì sao khi áp `scale_pos_weight = 172.82` mà không tăng điều chuẩn, mô hình dễ bị quá khớp ở các lá chứa mẫu gian lận hiếm.
4. **Cấu hình `imbalance.yaml`:** `undersampling` và `oversampling` đều đặt `sampling_strategy: 0.1`, `seed: 42`. `class_weight.lgbm.scale_pos_weight: auto`.

---

## 4. Vì sao `oversampling` cải thiện AP trên `behavioral_v1` nhưng giảm AP trên `baseline_v1`?

Tổng hợp từ `results/imbalance/analysis/im02_behavioral_vs_baseline_effect.csv`, `feature_importance.csv`, `train_class_differences.csv`, `disagreement_m1_m4.csv`, `segments.csv` và `cold_start_train_fraud.csv`:

1. **Bằng chứng số liệu trên Validation và Test:**
   - Trên `baseline_v1` (`M1 → M3`): `oversampling` làm AP **giảm** `-0.009989` trên Validation và `-0.008738` trên Test (`RQ2a`, CI `[-0.0180, +0.0001]`, `share_b_better = 0.026`).
   - Trên `behavioral_v1` (`M2 → M4`): `oversampling` làm AP **tăng** `+0.005692` trên Validation và `+0.011168` trên Test (`RQ2b`, CI `[-0.0032, +0.0255]`, `share_b_better = 0.906`, **chưa đạt ý nghĩa 95%**).
   - Khi so chéo `M3 → M4` (`RQ1b`), chênh lệch AP mở rộng lên `+0.0306` (Val) và `+0.0344` (Test, CI `[+0.0279, +0.0415]`, có ý nghĩa 95%). Nguyên nhân đến từ hai chiều cộng lại: `oversampling` kéo `baseline_v1` đi xuống đồng thời đẩy `behavioral_v1` lên nhẹ.

2. **Tín hiệu tách biệt của 10 đặc trưng hành vi (`train_class_differences.csv`):**
   - Trong tập train, giao dịch gian lận có `amt_ratio` trung vị cao hơn `+4.501` lần (`5.16` vs `0.66`), `txn_recency` ngắn hơn `-11,674.5` giây (`4,789.5s` vs `16,464s`), `txn_count_7d` thấp hơn `-6` giao dịch, và `is_new_merchant` cao hơn `+14.73` điểm phần trăm (`57.29%` vs `42.56%`).
   - Khi không gian đặc trưng tách biệt tốt hơn, việc nhân bản mẫu gian lận (`RandomOverSampler`) củng cố mật độ dương ở đúng các vùng hành vi bất thường thay vì khuếch đại nhiễu ở vùng chồng lấn của `baseline_v1`.

3. **Kiểm chứng bằng `feature_importance.csv` (điểm cần báo cáo trung thực):**
   - Giả thuyết đơn giản "sau oversampling, đặc trưng hành vi chiếm tỷ trọng gain lớn hơn" **không được ủng hộ hoàn toàn bởi tỷ trọng gain (`gain_share`)**.
   - Trong `M2` (`behavioral_v1`, `none`), 10 đặc trưng hành vi đóng góp **`13.30%`** tổng gain (`hist_amt_mean` `3.55%`, `hour_deviation` `3.46%`, `amt_ratio` `2.15%`, `txn_count_24h` `1.29%`, `txn_recency` `1.16%`).
   - Trong `M4` (`behavioral_v1`, `oversampling`), `amt` nhảy từ `27.50%` lên **`68.70%`** tổng gain (tương tự ở `M3`, `amt` nhảy từ `31.14%` lên **`72.26%`**), kéo tỷ trọng gain của 10 đặc trưng hành vi giảm xuống còn **`7.13%`**. Theo `feature_importance.csv`, tổng raw gain của 10 đặc trưng hành vi tăng từ `121,308.19` (`M2`) lên `448,567.13` (`M4`), nhưng điều này xuất phát từ việc `RandomOverSampler` nhân bản tần suất mẫu dương và làm thay đổi tổng Hessian (không phải gán trọng số lớp lớn hơn). Đặc trưng hành vi vẫn giữ vai trò lọc tinh ở các nhánh phụ để bù trừ cho sự áp đảo của `amt`.

4. **Phân tích bất đồng và phân khúc (`disagreement_m1_m4.csv`, `segments.csv`, `cold_start_train_fraud.csv`):**
   - Trên Test, M4 bắt thêm **`72`** ca gian lận mà M1 bỏ sót, chỉ bỏ sót lại **`47`** ca M1 bắt được (lợi ròng `+25` ca TP), đồng thời giảm `48` báo động giả (`2,380` chỉ M4 báo nhầm vs `2,428` chỉ M1 báo nhầm).
   - Trong phân khúc `amount >= 1000`, M4 đạt Recall `1.000` (276/276) nhưng FPR tăng mạnh (`0.631` ở M4 vs `0.565` ở M2); ở phân khúc `<10`, M4 đạt Recall `0.776` (M1: `0.633`, M2: `0.803`). Ở nhóm `txn_count_24h >= 6`, M4 giảm FP xuống `1,673` so với `1,774` của M1 (dù cao hơn `1,389` của M2).
   - Về **cold-start** (`cold_start_train_fraud.csv`): trong tập train có `964` giao dịch đầu tiên của thẻ với tỷ lệ gian lận **`5.81%`** (`56/964`, gấp ~10 lần nhóm có lịch sử `0.570%`). Trên tập Test có đúng `16` dòng cold-start — khớp với đúng `16` thẻ mới lần đầu xuất hiện trong `fraudTest` (`917 − 901 = 16`). Cả `16/16` (`100%`) đều là gian lận (trái ngược hẳn mức `5.81%` trên Train; M1/M2/M3 bắt `14/16`, M4 bắt `13/16`), nhiều khả năng là đặc thù của trình mô phỏng Sparkov và quá nhỏ để kết luận thống kê; tuyệt đối không suy rộng sang dữ liệu ngân hàng thực.

---

## 5. Tổng hợp so sánh 5 phương pháp và liên hệ tài liệu tham khảo

| Phương pháp | Thay đổi dữ liệu train | Giữ thông tin lớp `0` | Chi phí fit | Tác động calibration / threshold | Kết quả trên Sparkov (`behavioral_v1`) |
|---|---|---|---|---|---|
| **Random Undersampling** | Giảm mạnh (`6.33%` gốc) | Không | Thấp nhất (`4.62s`) | Dịch chuyển mạnh (`~0.230`) | `AP = 0.8989` (`+0.43%` vs E6) |
| **Random Oversampling** | Tăng nhẹ (`109.37%` gốc) | Có (100%) | Cao hơn nhẹ (`8.56s`) | Dịch chuyển mạnh (`0.2242`) | `AP = 0.9008` (`+0.64%` vs E6; Test `+0.0112`, chưa có ý nghĩa 95%) |
| **Class Weight (`scale_pos_weight`)** | Không đổi | Có (100%) | Trung bình–cao (`8.21s`) | Dịch chuyển rất mạnh (`0.7736`) | `AP = 0.8785` (`-1.85%` vs E6) |
| **Cost-sensitive (theo `amt`)** | Không đổi (dùng `sample_weight`) | Có (100%) | Tương đương CW | Phụ thuộc phân phối chi phí | Chưa triển khai trong repo |
| **Weighted BCE (tổng quát)** | Không đổi | Có (100%) | Tương đương CW | $\text{logit}$ lệch $+\ln(w_{\text{pos}})$ | Cơ sở lý thuyết cho CW/Oversampling |

### Liên hệ tài liệu tham khảo

- **[4]** Salekshahrezaee et al. (2023), *"The Effect of Feature Extraction and Data Sampling on Credit Card Fraud Detection"*, DOI: `https://doi.org/10.1186/s40537-023-00684-w`. Tài liệu này nhấn mạnh rằng hiệu quả của tái lấy mẫu phụ thuộc mạnh vào chất lượng biểu diễn đặc trưng đầu vào, phù hợp với phát hiện trong dự án (oversampling chỉ có lợi trên `behavioral_v1` và bất lợi trên `baseline_v1`). Các bộ dữ liệu, kỹ thuật sampling/extraction và bảng số liệu cụ thể trong bài gốc hiện.
- **[5]** Du et al. (2023), *"AutoEncoder and LightGBM for Credit Card Fraud Detection Problems"*, DOI: `https://doi.org/10.3390/sym15040870`. Tài liệu này đề xuất kết hợp biểu diễn đặc trưng phi tuyến với LightGBM cho dữ liệu gian lận mất cân bằng. Kiến trúc AutoEncoder, hàm mất mát và thông số LightGBM cụ thể trong bài gốc hiện.

---

## 6. Cầu nối sang IM-03 (khảo sát `scale_pos_weight`)

Kết quả E9 (`scale_pos_weight = auto = 172.82`) không chứng minh rằng trọng số lớp vô dụng với LightGBM, mà cho thấy **giá trị mặc định `N_neg / N_pos` quá lớn** so với sức chứa cây nông (`num_leaves=15`, `n_estimators=100`) và mức điều chuẩn mặc định hiện tại. Trong khi đó, `oversampling` với tỷ lệ `0.1` tương đương mức nhân lớp dương hiệu dụng khoảng `17.28×` lại cho AP cao nhất (`0.9008`).

Vì vậy, bước tiếp theo **IM-03** cần quét có hệ thống `scale_pos_weight ∈ {1, 10, 50, 100, N_neg/N_pos}` trên **Validation** (giữ nguyên `behavioral_v1` và split hash) để xác định điểm tối ưu giữa không phạt (`1`), vùng trung gian gần `oversampling` (`10`), vùng phạt vừa–cao (`50, 100`) và mức cực trị (`172.82`), đồng thời theo dõi sự dịch chuyển của threshold và Recall/Precision ở cùng `target_fpr`.

---

## 7. Hạn chế và tái lập

- **Dữ liệu mô phỏng:** Sparkov không phản ánh đầy đủ độ nhiễu, chi phí và biến động khái niệm của giao dịch ngân hàng thực tế.
- **Một seed duy nhất (`seed=42`):** Các so sánh E7–E9 chưa được lặp lại qua nhiều seed để đo phương sai huấn luyện; riêng `M1–M4` có bootstrap `n=500` trên tập Test.
- **Không tái chọn ngưỡng trên Test:** Báo cáo giữ nguyên các ngưỡng khóa từ Validation; các phân tích phụ của E7/E9 chỉ thực hiện trên Validation.
- **Lệnh tái lập:**

```powershell
.\.venv\Scripts\python.exe -m src.imbalance.analyze_im01_im02
.\.venv\Scripts\python.exe -m pytest tests/test_imbalance_analysis.py -q
```
