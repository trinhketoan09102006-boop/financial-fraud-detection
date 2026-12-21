# IM-01: Phân tích dữ liệu mất cân bằng trên bộ dữ liệu Sparkov

Báo cáo này trình bày cấu trúc mất cân bằng nhãn của bộ dữ liệu Sparkov sau khi chia theo thời gian, tác động của sự dịch chuyển tỷ lệ gian lận giữa các tập, chứng minh nghịch lý Accuracy (Accuracy Paradox) và phân tích độ nhạy của các chỉ số đánh giá. Toàn bộ số liệu được đọc trực tiếp từ các tệp nguồn trong kho mã nguồn và đối chiếu chéo với nhãn `is_fraud` trong các tệp Parquet đã khóa.

- **Nhánh / commit phân tích:** `tung/IM` (`1020d80f8e2152fc3c455c08f0177d90e9a4120c`)
- **Split hash:** `aabb7d14153b48bc353dc84d25b624cce1b74f321edb74edfc6138ba08faf5b8`
- **Tệp nguồn chính:** `results/eda/class_distribution.csv`, `results/eda/split_summary.csv`, `data/splits/split_metadata.json`, `data/splits/{train,validation,test}.parquet` (chỉ kiểm tra số dòng và nhãn `is_fraud`), `configs/evaluation.yaml`, `docs/data_audit.md`, `docs/split_report.md`, `docs/DATA_CONTRACT.md`
- **Kết quả xuất ra bởi script:** `results/imbalance/analysis/class_distribution_summary.csv`, `results/imbalance/analysis/metric_sensitivity_illustration.csv`, `results/imbalance/analysis/01_split_class_distribution_and_rate.png`, `results/imbalance/analysis/02_accuracy_vs_recall_and_precision_trap.png`

---

## 1. Phân phối lớp toàn cục và theo từng tập thời gian

Tỷ lệ mất cân bằng được định nghĩa là:

$$\text{IR} = \frac{N_{\text{neg}}}{N_{\text{pos}}}, \qquad \text{Fraud Rate} = \frac{N_{\text{pos}}}{N_{\text{neg}} + N_{\text{pos}}}$$

| Tập dữ liệu | Total | Non-fraud (`0`) | Fraud (`1`) | Fraud Rate (%) | Non-fraud Rate (%) | IR (số) | IR (dạng `1:IR`) | Khoảng thời gian |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Toàn bộ Sparkov | 1,852,394 | 1,842,743 | 9,651 | 0.5210% | 99.4790% | 190.94 | `1:190.94` | 2019-01-01 đến 2020-12-31 |
| `fraudTrain.csv` gốc | 1,296,675 | 1,289,169 | 7,506 | 0.5789% | 99.4211% | 171.75 | `1:171.75` | 2019-01-01 đến 2020-06-21 |
| **Train** (80% đầu của `fraudTrain`) | 1,037,340 | 1,031,372 | 5,968 | 0.5753% | 99.4247% | 172.82 | `1:172.82` | 2019-01-01T00:00:18 đến 2020-03-06T07:15:17 |
| **Validation** (20% sau của `fraudTrain`) | 259,335 | 257,797 | 1,538 | 0.5931% | 99.4069% | 167.62 | `1:167.62` | 2020-03-06T07:16:43 đến 2020-06-21T12:13:37 |
| **Test** (`fraudTest.csv` giữ nguyên) | 555,719 | 553,574 | 2,145 | 0.3860% | 99.6140% | 258.08 | `1:258.08` | 2020-06-21T12:14:25 đến 2020-12-31T23:59:34 |

*Lưu ý đối chiếu:* `train + validation = 1,037,340 + 259,335 = 1,296,675` dòng (`5,968 + 1,538 = 7,506` gian lận), khớp hoàn toàn với `fraudTrain.csv` và kiểm tra trực tiếp trên `data/splits/*.parquet`. `test` chỉ được đọc nhãn `is_fraud` để thống kê mô tả, không dùng để chọn mô hình hay ngưỡng.

![Phân phối lớp và dịch chuyển tỷ lệ gian lận theo tập thời gian](../../results/imbalance/analysis/01_split_class_distribution_and_rate.png)

---

## 2. Dịch chuyển tỷ lệ gian lận (prior shift) giữa Train, Validation và Test

Phân chia dữ liệu tuân theo thứ tự thời gian (`cutoff_timestamp = 2020-03-06T07:16:43`, không xáo trộn ngẫu nhiên, không chia tầng theo nhãn). Tỷ lệ gian lận vì thế biến động tự nhiên giữa các giai đoạn:

- Từ **Train** (`0.5753%`, `1:172.82`) sang **Validation** (`0.5931%`, `1:167.62`), tỷ lệ gian lận tăng nhẹ `+0.0177` điểm phần trăm (khoảng `+3.08%` tương đối).
- Từ **Train** sang **Test** (`0.3860%`, `1:258.08`), tỷ lệ gian lận giảm `-0.1893` điểm phần trăm (giảm khoảng **`32.91%`** tương đối).
- Từ **Validation** sang **Test**, tỷ lệ gian lận giảm `-0.2071` điểm phần trăm (giảm khoảng **`34.92%`** tương đối).

Ba hệ quả trực tiếp đối với quy trình mô hình hóa:

1. **Học mô hình:** Khi lớp dương chỉ chiếm `0.5753%` tập huấn luyện, hàm mất mát Binary Cross-Entropy tiêu chuẩn chịu chi phối chủ yếu bởi lớp `0`. Các cây quyết định dễ ưu tiên tách nhánh theo mật độ lớp âm trừ khi được tái lấy mẫu hoặc gắn trọng số.
2. **Hiệu chỉnh xác suất (calibration):** Theo định lý Bayes, nếu phân phối đặc trưng theo lớp $P(x \mid y)$ giữ nguyên nhưng xác suất tiên nghiệm $\pi = P(y=1)$ giảm từ $\pi_{\text{train}}$ xuống $\pi_{\text{test}}$, xác suất hậu nghiệm dự báo trên tập Test sẽ bị ước lượng cao hơn thực tế (dịch chuyển log-odds xấp xỉ $\ln \frac{\pi_{\text{test}}(1-\pi_{\text{train}})}{\pi_{\text{train}}(1-\pi_{\text{test}})} \approx -0.40$). Ngoài ra, việc dùng `oversampling` hoặc `class_weight` còn cố tình làm lệch $\pi$ trong quá trình huấn luyện, nên xác suất đầu ra không còn đại diện cho tỷ lệ gian lận tự nhiên nếu không hiệu chỉnh lại.
3. **Chọn và khóa ngưỡng:** Trong quy ước dự án (`configs/evaluation.yaml`), ngưỡng được chọn trên Validation theo `target_fpr = 0.01` rồi khóa cố định khi đánh giá Test. Vì Test có tỷ lệ gian lận thấp hơn gần 1/3 so với Validation, cùng một ngưỡng điểm sẽ cho **Precision giảm mạnh** trên Test (thể hiện rõ ở IM-02: M1–M4 đạt Precision ~36.0–36.2% trên Validation nhưng chỉ còn ~27.8–29.3% trên Test) ngay cả khi FPR thực tế trên Test vẫn thấp hơn 1%.

---

## 3. Nghịch lý Accuracy (Accuracy Paradox) trên Sparkov

Xét mô hình tầm thường luôn dự đoán lớp đa số ($\hat{y}_i = 0$ với mọi giao dịch). Khi đó $\text{TP} = 0$, $\text{FP} = 0$, $\text{FN} = N_{\text{pos}}$, $\text{TN} = N_{\text{neg}}$. Công thức tính:

$$\text{Accuracy} = \frac{\text{TN}}{N_{\text{neg}} + N_{\text{pos}}} = 1 - \text{Fraud Rate}, \qquad \text{Recall} = \frac{\text{TP}}{\text{TP} + \text{FN}} = 0\%$$

| Tập dữ liệu | Accuracy (dự đoán toàn `0`) | Recall | Số giao dịch gian lận bỏ sót |
|---|---:|---:|---:|
| Train | **99.4247%** | 0.00% | 5,968 / 5,968 |
| Validation | **99.4069%** | 0.00% | 1,538 / 1,538 |
| Test | **99.6140%** | 0.00% | 2,145 / 2,145 |
| Toàn bộ Sparkov | **99.4790%** | 0.00% | 9,651 / 9,651 |

Một mô hình không phát hiện được bất kỳ giao dịch gian lận nào vẫn đạt Accuracy **99.61%** trên tập Test. Do đó, Accuracy không phân biệt được mô hình hữu ích với bộ phân loại rỗng trên dữ liệu mất cân bằng.

---

## 4. Ảnh hưởng của mất cân bằng lên Recall, Precision, FPR và Alert Rate

Khi cố định năng lực phân biệt của mô hình ở mức Recall = $R$ và tỷ lệ báo động giả = $\text{FPR}$ trên tập có tỷ lệ gian lận $\pi$, các chỉ số phụ thuộc vào base rate được tính bằng:

$$\text{Alert Rate} = \pi R + (1 - \pi)\,\text{FPR}, \qquad \text{Precision} = \frac{\pi R}{\pi R + (1 - \pi)\,\text{FPR}}$$

Bảng dưới quy đổi trên **100,000 giao dịch** ở mức `Recall = 95%` (tương đương vùng hoạt động thực tế của LightGBM trên Validation) với ba mức `FPR = 0.5%, 1.0%, 2.0%` (trích từ `results/imbalance/analysis/metric_sensitivity_illustration.csv`):

| Kịch bản (100,000 giao dịch) | Fraud Rate ($\pi$) | FPR | TP kỳ vọng | FP kỳ vọng | Precision | Alert Rate | Accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|
| Giả định hiếm (`0.1%`) | 0.1000% | 1.0% | 95.0 | 999.0 | **8.68%** | 1.09% | 99.00% |
| **Sparkov Test** | 0.3860% | 0.5% | 366.7 | 498.1 | **42.40%** | 0.86% | 99.48% |
| **Sparkov Test** | 0.3860% | 1.0% | 366.7 | 996.1 | **26.91%** | 1.36% | 98.98% |
| **Sparkov Test** | 0.3860% | 2.0% | 366.7 | 1,992.3 | **15.54%** | 2.36% | 97.99% |
| **Sparkov Train** | 0.5753% | 1.0% | 546.6 | 994.2 | **35.47%** | 1.54% | 98.98% |
| **Sparkov Validation** | 0.5931% | 0.5% | 563.4 | 497.0 | **53.13%** | 1.06% | 99.47% |
| **Sparkov Validation** | 0.5931% | 1.0% | 563.4 | 994.1 | **36.17%** | 1.56% | 98.98% |
| **Sparkov Validation** | 0.5931% | 2.0% | 563.4 | 1,988.1 | **22.08%** | 2.55% | 97.98% |
| Giả định cao (`5.0%`) | 5.0000% | 1.0% | 4,750.0 | 950.0 | **83.33%** | 5.70% | 98.80% |

Ở cùng năng lực phân biệt (`Recall = 95%`, `FPR = 1%`), khi tỷ lệ gian lận giảm từ Validation (`0.5931%`) xuống Test (`0.3860%`), Precision sụt giảm gần **9.3 điểm phần trăm** (`36.17% → 26.91%`). Khi FPR tăng từ `0.5%` lên `2.0%` trên Test, số báo động giả (`FP`) tăng gấp 4 lần (từ ~498 lên ~1,992 giao dịch trên 100k giao dịch), khiến Alert Rate vượt 2.3% và Precision rơi xuống còn `15.54%`. Đây là biểu hiện trực tiếp của **base-rate fallacy**: chỉ nhìn Recall cao và FPR nhỏ dễ tạo cảm giác mô hình hoạt động rất tốt, nhưng phần lớn cảnh báo gửi tới bộ phận vận hành lại là giao dịch hợp lệ.

![Nghịch lý Accuracy và bẫy Precision theo base rate](../../results/imbalance/analysis/02_accuracy_vs_recall_and_precision_trap.png)

### Lý do chọn AP (PR-AUC) làm chỉ số chính thay vì Accuracy và ROC-AUC

- **Accuracy** bị thống trị bởi lớp âm (`99.4%–99.6%`) nên không đo được khả năng bắt gian lận.
- **ROC-AUC** dùng `FPR = FP / (FP + TN)` trên trục hoành. Khi `TN` rất lớn (hơn 257 nghìn ở Validation, hơn 553 nghìn ở Test), hàng nghìn báo động giả chỉ làm `FPR` dịch chuyển vài phần nghìn, khiến ROC-AUC luôn sát ngưỡng `1.0` (trong thực nghiệm của dự án, M1–M4 đều có ROC-AUC `0.992–0.997` dù Precision chỉ `0.28–0.36` và AP chênh lệch đáng kể `0.821–0.856`).
- **AP (Average Precision / PR-AUC)** tập trung trực tiếp vào cặp chỉ số Precision–Recall của lớp dương `1`, phản ánh rõ chi phí báo động giả trên mỗi giao dịch gian lận bắt được. Nguyên lý này phù hợp với tài liệu **[7]** Saito & Rehmsmeier (2015), *"The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets"*, DOI: `https://doi.org/10.1371/journal.pone.0118432` `[CẦN ĐỐI CHIẾU TOÀN VĂN PDF cho các thí nghiệm mô phỏng cụ thể và kết quả định lượng trong bài gốc]`.

---

## 5. Giới hạn của dữ liệu mô phỏng Sparkov

- **Dữ liệu tổng hợp (synthetic/simulated):** Sparkov được sinh bằng trình mô phỏng, không phải giao dịch thẻ ngân hàng thực tế. Phân phối gian lận, mẫu hành vi theo khung giờ/nhóm hàng và mức độ tách biệt giữa hai lớp có thể sắc nét và ổn định hơn nhiều so với môi trường sản xuất. Không được suy rộng trực tiếp con số AP/Recall trên Sparkov sang dữ liệu ngân hàng thực.
- **Số lượng thẻ giới hạn và lặp lại giữa các tập:** Theo `docs/data_audit.md` và `results/eda/split_summary.csv`, `fraudTrain.csv` có 976 thẻ, `fraudTest.csv` có 917 thẻ (901 thẻ giao nhau giữa hai tệp gốc). Giao nhau thẻ theo thời gian là hợp lệ để tính lịch sử quá khứ, nhưng làm hạn chế khả năng khái quát sang tập khách hàng hoàn toàn mới.
- **Trường `unix_time` lệch 7 năm:** Kiểm toán (`docs/data_audit.md`, mã cảnh báo `UNIX_TIME_STALE_BY_7_CALENDAR_YEARS`) cho thấy `unix_time` lệch 7 năm dương lịch so với `trans_date_trans_time` nên đã bị loại khỏi dữ liệu chuẩn hóa và đặc trưng.
- **Không có chi phí nghiệp vụ thực tế:** Dữ liệu không kèm chi phí thẩm định thủ công, chi phí khiếu nại hay tỷ lệ thu hồi tổn thất, nên phân tích IM-01 chỉ phản ánh khía cạnh phân phối nhãn và độ nhạy thống kê.

---

## 6. Tái lập kết quả

Chạy script chỉ đọc (không huấn luyện lại mô hình, không ghi đè dữ liệu cũ):

```powershell
.\.venv\Scripts\python.exe -m src.imbalance.analyze_im01_im02
.\.venv\Scripts\python.exe -m pytest tests/test_imbalance_analysis.py -q
```
