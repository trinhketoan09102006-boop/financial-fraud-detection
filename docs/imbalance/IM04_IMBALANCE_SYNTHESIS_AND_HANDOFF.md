# IM-04: Tổng hợp kết quả xử lý mất cân bằng dữ liệu và trả lời RQ5

Báo cáo này tổng hợp kết quả của **IM-01** (phân tích dữ liệu mất cân bằng), **IM-02** (cơ chế và so sánh các phương pháp xử lý mất cân bằng), **IM-03** (khảo sát độ nhạy `scale_pos_weight`) cùng kết quả ablation đã khóa **M1–M4** để trả lời câu hỏi nghiên cứu **RQ5**: *"Các phương pháp xử lý mất cân bằng ảnh hưởng thế nào đến LightGBM?"*. Toàn bộ bảng biểu được xuất tự động, chỉ đọc từ các tệp CSV/JSON đã có bằng script `src/imbalance/summarize_im04.py`; không huấn luyện lại mô hình và không chạm vào các tệp Parquet của tập `test`.

- **Tài liệu liên quan:** [IM01_IMBALANCE_DATA_ANALYSIS.md](IM01_IMBALANCE_DATA_ANALYSIS.md), [IM02_IMBALANCE_METHODS_ANALYSIS.md](IM02_IMBALANCE_METHODS_ANALYSIS.md), [IM03_CLASS_WEIGHT_SENSITIVITY.md](IM03_CLASS_WEIGHT_SENSITIVITY.md), [KHOA_EV03_HANDOFF.md](KHOA_EV03_HANDOFF.md)
- **Gói kết quả & biểu đồ:** `results/imbalance/im04_summary/`

---

## 1. Bối cảnh dữ liệu mất cân bằng (tóm lược từ IM-01)

Trên bộ dữ liệu mô phỏng Sparkov (`1,852,394` giao dịch, `9,651` gian lận, `0.5210%`, `IR = 1:190.94`), phân chia theo thời gian cho ra tỷ lệ gian lận giảm rõ rệt ở tập Test:

| Tập | Tổng dòng | Gian lận (`1`) | Tỷ lệ gian lận | IR (`1:IR`) | Accuracy đoán toàn `0` |
|---|---:|---:|---:|---:|---:|
| Train | 1,037,340 | 5,968 | 0.5753% | `1:172.82` | 99.4247% |
| Validation | 259,335 | 1,538 | 0.5931% | `1:167.62` | 99.4069% |
| Test (tham chiếu mô tả) | 555,719 | 2,145 | 0.3860% | `1:258.08` | 99.6140% |

Một mô hình luôn dự đoán `0` vẫn đạt Accuracy `99.61%` trên Test nhưng Recall bằng `0%`. Đồng thời, ở cùng mức `Recall = 95%` và `FPR = 1%`, việc tỷ lệ gian lận giảm `34.92%` từ Validation (`0.5931%`) sang Test (`0.3860%`) làm Precision kỳ vọng sụt từ `36.17%` xuống `26.91%`. Do đó, dự án dùng **Average Precision (AP / PR-AUC)** làm chỉ số xếp hạng chính thay vì Accuracy hay ROC-AUC, phù hợp với nguyên lý của **[7]** Saito & Rehmsmeier (2015), DOI: `https://doi.org/10.1371/journal.pone.0118432`.

---

## 2. Ảnh hưởng của `scale_pos_weight` (CW0–CW4) trên LightGBM

Kết quả quét có kiểm soát `scale_pos_weight ∈ {1, 10, 50, 100, 172.82}` trên tập `behavioral_v1` (19 đặc trưng, `n_estimators=100`, `learning_rate=0.05`, `num_leaves=15`, `seed=42`) cho thấy hai hiện tượng rõ rệt:

1. **Méo mục tiêu học khi trọng số quá lớn (không phải overfit cổ điển):** Từ `CW0 (spw=1)` đến `CW1 (spw=10)`, `Val AP` tăng nhẹ từ `0.895090` lên `0.896518` (`+0.001428`, `+0.16%`) và `Train AP` gần như giữ nguyên (`0.927169 → 0.925449`). Từ `spw ≥ 50` (`CW2–CW4`), cả `Train AP` lẫn `Val AP` đều sụt mạnh (`Train AP` rơi xuống `0.885978–0.894507`, `Val AP` rơi xuống `0.878230–0.885383`), làm khoảng cách `Train − Val` thu hẹp từ `+0.0321` xuống chỉ còn `+0.0006` ở `CW3`. Với cây nông và điều chuẩn mặc định, trọng số dương quá lớn làm lệch gradient/hessian ở các lá thưa và giảm chất lượng xếp hạng trên cả hai tập.
2. **Dịch chuyển ngưỡng so với công thức log-odds thuần túy:** Công thức $p' = \sigma(\text{logit}(p_0) + \ln(\text{spw}))$ chỉ đúng ở cực tiểu không giới hạn dung lượng và điều chuẩn. Với mốc `CW0` ($p_0 = 0.011129$), ngưỡng `CW1 (spw=10)` dự kiến là `0.1012` và thực tế là `0.1044` (lệch `+0.0032`). Từ `CW2–CW4`, ngưỡng thực tế (`0.5216`, `0.6904`, `0.7736`) vượt đường lý thuyết từ `+0.113` đến `+0.162`. Tuy nhiên, không thể quy toàn bộ độ lệch này chỉ cho `amt`: các mô hình resampling có trọng số hiệu dụng thấp hơn nhiều (`~17.28×`) cũng lệch đáng kể so với lý thuyết — `E7` (`0.2302` vs `0.1628`, lệch `+0.067`), `E8` (`0.2242` vs `0.1628`, lệch `+0.061`) và `E10/M3` (`0.3076` vs `0.2238`, lệch `+0.084`). Điều này cho thấy độ lệch còn chịu tác động của giới hạn cây nông (`num_leaves=15`), điều chuẩn mặc định và mật độ điểm quanh ngưỡng đuôi `FPR ≤ 1%`.

![Độ nhạy scale_pos_weight: Train/Val AP và dịch chuyển ngưỡng so với lý thuyết](../../results/imbalance/im04_summary/01_class_weight_sensitivity.png)

---

## 3. So sánh trực tiếp Class Weight với Sampling (`behavioral_v1`, Validation)

Bảng dưới gộp nhóm chính trên cùng tập **`behavioral_v1` (19 đặc trưng)** và tách riêng nhóm tham chiếu **`baseline_v1` (9 đặc trưng)** để tránh trộn lẫn thang đo (trích từ `results/imbalance/im04_summary/im04_unified_validation_comparison.csv`):

### 3.1. Nhóm chính: `behavioral_v1` (Validation, 259,335 dòng, 1,538 gian lận)

| ID | Chiến lược | Mẫu train sử dụng | `fit_seconds` (IM-03) | `total` (tham khảo, s)\* | Val AP | $\Delta$AP vs E6/CW0 | Thr (`FPR≤1%`) | Recall | Precision | F1 | FP / 10k |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **CW0 / E6 (M2)** | `none` (`spw=1`) | 1,037,340 | 4.16 | 8.80 | 0.895090 | 0.000000 | 0.0111 | 0.9525 | 0.3624 | 0.5251 | 99.37 |
| **CW1** | `spw=10` | 1,037,340 | 4.70 | 9.34 | 0.896518 | +0.001428 (+0.16%) | 0.1044 | 0.9506 | 0.3620 | 0.5243 | 99.37 |
| **CW2** | `spw=50` | 1,037,340 | 4.96 | 9.60 | 0.878230 | -0.016861 (-1.88%) | 0.5216 | 0.9389 | 0.3591 | 0.5195 | 99.37 |
| **CW3** | `spw=100` | 1,037,340 | 5.05 | 9.69 | 0.885383 | -0.009707 (-1.08%) | 0.6904 | 0.9408 | 0.3596 | 0.5203 | 99.37 |
| **CW4 / E9** | `spw=172.82` (`auto`) | 1,037,340 | 5.04 | 9.68 | 0.878508 | -0.016582 (-1.85%) | 0.7736 | 0.9428 | 0.3601 | 0.5211 | 99.37 |
| **E7** | `undersampling(0.1)` | **65,648** | — | 4.62 *(phiên khác)* | 0.898917 | +0.003827 (+0.43%) | 0.2302 | **0.9538** | **0.3628** | **0.5257** | 99.33 |
| **E8 (M4)** | `oversampling(0.1)` | 1,134,509 | — | 8.56 *(phiên khác)* | **0.900782** | **+0.005692 (+0.64%)** | 0.2242 | 0.9525 | 0.3624 | 0.5251 | 99.37 |

*\*Ghi chú tính tương thích thời gian và `Train AP`:* (1) `CW0–CW4` đo trong phiên chạy IM-03 với `prep_seconds = 4.64s` (dùng chung một lần) cộng `fit_seconds` (`4.16–5.05s`). `E7` và `E8` lấy `train_seconds` từ `src/imbalance/trainer.py` (gồm `prep + resample + fit`) ở phiên chạy trước (`E7 = 4.62s` thấp hơn cả riêng bước `prep` của IM-03, phản ánh sai số đo giữa các phiên chạy). Vì vậy, cột thời gian chỉ mang tính **tham khảo bậc độ lớn**, không so sánh chênh lệch tuyệt đối ngang hàng giữa IM-03 và E7/E8. (2) Artifact khóa cũ của `E7` và `E8` không lưu `Train AP`, nên báo cáo chưa thể vẽ hay so sánh khoảng cách `Train − Val` cho `E7`/`E8`.

### 3.2. Nhóm tham chiếu tách riêng: `baseline_v1` (Validation)

| ID | Chiến lược | Mẫu train sử dụng | Thời gian train (s) | Val AP | $\Delta$AP vs E3/M1 | Thr (`FPR≤1%`) | Recall | Precision |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **E3 (M1)** | `none` | 1,037,340 | 3.66 | 0.880187 | 0.000000 | 0.0164 | 0.9428 | 0.3601 |
| **E10 (M3)** | `oversampling(0.1)` | 1,134,509 | 5.99 | 0.870198 | -0.009989 (-1.13%) | 0.3076 | 0.9454 | 0.3611 |

![So sánh Class Weight sweep với Undersampling và Oversampling trên behavioral_v1](../../results/imbalance/im04_summary/02_weight_vs_sampling_comparison.png)

### 3.3. Tham chiếu hậu nghiệm: Test đã khóa (`M1–M4`, KHÔNG dùng để chọn lại)

Từ `results/imbalance/im04_summary/im04_locked_test_reference.csv` và `rq_comparisons.csv` (Test: `555,719` dòng, `2,145` gian lận, `0.3860%`; ngưỡng khóa cố định từ Validation):

| Cấu hình | Tập đặc trưng / Chiến lược | Val AP | Test AP | Test Recall | Test Precision | Test FPR | Test FP / 10k | Bootstrap 95% CI cho $\Delta$AP | Ý nghĩa 95% |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| **M1 (E3)** | `baseline_v1` / `none` | 0.880187 | 0.830078 | 0.9179 | 0.2780 | 0.00924 | 92.04 | Mốc gốc | — |
| **M2 (E6)** | `behavioral_v1` / `none` | 0.895090 | 0.844543 | **0.9319** | **0.2932** | **0.00871** | **86.73** | RQ1a (M1→M2): `[-0.0016, +0.0315]` | Không |
| **M3 (E10)** | `baseline_v1` / `over(0.1)` | 0.870198 | 0.821340 | 0.9245 | 0.2804 | 0.00919 | 91.56 | RQ2a (M1→M3): `[-0.0180, +0.0001]` | Không |
| **M4 (E8)** | `behavioral_v1` / `over(0.1)` | **0.900782** | **0.855711** | 0.9296 | 0.2824 | 0.00915 | 91.18 | RQ2b (M2→M4): `[-0.0032, +0.0255]` | Không |

*Lưu ý bổ sung:* Trong `rq_comparisons.csv`, so sánh tổng thể **RQ3 (`M1 → M4`)** đạt `+0.025633` (CI `[+0.0156, +0.0362]`, có ý nghĩa 95%) và **RQ1b (`M3 → M4`)** đạt `+0.034371` (CI `[+0.0279, +0.0415]`, có ý nghĩa 95%). Riêng hiệu ứng biên của `oversampling` trên `behavioral_v1` (`RQ2b`) chưa có ý nghĩa 95% trên Test, và tại ngưỡng khóa `M4` có Precision thấp hơn `M2` (`-0.0108`).

---

## 4. Đánh đổi Recall–Precision–FPR và nghịch lý ngưỡng

Từ `results/imbalance/im04_summary/im04_recall_fpr_tradeoff.csv` (Validation):

- **Tại ngưỡng kiểm soát `FPR ≤ 0.5%`, `1.0%`, `2.0%`:** Ở `FPR ≤ 0.5%` (`1,288` FP), `CW0` giữ Recall cao nhất (`93.11%`). Ở `FPR ≤ 1.0%` (`2,577` FP), `E7` (`95.38%`) nhỉnh hơn `CW0`/`E8` (`95.25%`) và `CW1` (`95.06%`), trong khi `CW2–CW4` tụt về `93.89%–94.28%`.
- **Nghịch lý `CW1` vs `CW0`:** `CW1 (spw=10)` có `Val AP` cao hơn `CW0` (`0.896518` vs `0.895090`, `+0.16%`), nhưng tại đúng điểm cắt `FPR ≤ 1.0%` lại bắt ít hơn `CW0` **3 ca gian lận** (`1,462` vs `1,465`, Recall `0.9506` vs `0.9525`). Nguyên nhân là AP tích phân độ chính xác trên toàn dải ngưỡng (trong đó `CW1` nhỉnh hơn ở `FPR ≤ 2.0%`: `1,496` vs `1,494` TP), còn `FPR ≤ 1.0%` khóa tại một điểm cắt duy nhất.
- **Sụp đổ ở ngưỡng mặc định `t = 0.50`:** Khi không chọn lại ngưỡng trên Validation, tăng `scale_pos_weight` từ `1` lên `172.82` làm số báo động giả bùng nổ gấp **37.8 lần** (`144 → 5,438` FP, tương ứng `5.55 → 209.69 FP / 10k`), kéo Precision từ `89.44%` xuống `21.42%`.
- **Không ngoại suy cho E7/E8:** Các mức `0.5%`, `2.0%` và `fixed_0.50` của `E7`/`E8` được ghi `N/A` trong bảng `im04_recall_fpr_tradeoff.csv` vì IM-04 chạy ở chế độ chỉ đọc và không có sẵn trong bảng tóm tắt IM-02.

![Đánh đổi Recall-FPR và bùng nổ báo động giả tại ngưỡng cố định 0.50](../../results/imbalance/im04_summary/03_recall_fpr_tradeoff.png)

---

## 5. Dịch chuyển Feature Gain Share (`amt` vs `behavioral_10`)

Kiểm tra tương thích xác nhận `class_weight_feature_group_summary.csv` (IM-03) và `feature_importance.csv` (ablation M2/M4) có **cùng định nghĩa tuyệt đối** (`sum(gain_share) = 1.0`, tổng số lần tách nhánh = `1,400`, `CW0 == M2` đến chữ số thứ 16).

| Cấu hình | Trọng số dương hiệu dụng | `amt` | `behavioral_10` | `categorical` | `base_numeric_other` |
|---|---:|---:|---:|---:|---:|
| **CW0 / M2** | 1.00 | 27.50% | 13.30% | **34.87%** | **24.33%** |
| **CW1** | 10.00 | 61.82% | **14.76%** | 14.47% | 8.95% |
| **M4 (E8 Over 0.1)** | ~17.28 | 68.70% | 7.13% | 15.87% | 8.30% |
| **CW2** | 50.00 | **74.79%** | 6.24% | 12.47% | 6.50% |
| **CW3** | 100.00 | 74.49% | 6.00% | 10.07% | 9.43% |
| **CW4 (E9)** | 172.82 | 71.18% | 6.27% | 9.34% | 13.21% |

Dữ liệu cho thấy một mẫu nhất quán: dù tăng áp lực lớp dương bằng **`scale_pos_weight`** hay **`oversampling`**, LightGBM đều dồn mạnh tổng split gain vào `amt` (từ `27.5%` lên `61.8%–74.8%`) và thu hẹp tỷ trọng `categorical` lẫn `base_numeric_other`. Riêng nhóm `behavioral_10` đạt đỉnh `14.76%` ở `CW1 (spw=10)`, nhưng tụt xuống còn `7.13%` ở `M4` và `6.0%–6.3%` khi `spw ≥ 50`. Việc các split đầu tiên của từng cây ưu tiên cắt theo `amt` vẫn chỉ là **giả thuyết** (cần kiểm tra cấu trúc cây đầu tiên trực tiếp). *(Lưu ý làm tròn: tổng 4 nhóm của `CW3` là `99.99%` do làm tròn 2 chữ số thập phân.)*

![Dịch chuyển tỷ trọng Feature Gain giữa amt và 10 đặc trưng hành vi](../../results/imbalance/im04_summary/04_feature_gain_shift.png)

---

## 6. Kết luận RQ5 theo 3 mức độ bằng chứng

### (a) Đã kiểm chứng nhất quán
- **Đặt `scale_pos_weight = auto` (`N_neg / N_pos = 172.82`) gây hại cho LightGBM** trong cấu hình cây nông mặc định (`E9/CW4`: `-0.016582` AP trên `behavioral_v1`, tụt `0.091380` AP trên `baseline_v1` cũ).
- **Trọng số lớp và tái lấy mẫu đều dịch chuyển mạnh xác suất dự báo**, đòi hỏi chọn lại ngưỡng trên Validation tự nhiên. Giữ nguyên `t = 0.50` gây bùng nổ báo động giả gấp `37.8×` ở `CW4`.
- **Tăng áp lực lớp dương dồn split gain về `amt`** ở cả `scale_pos_weight` (`61.8%–74.8%`) lẫn `oversampling` (`68.7%`).
- **Hiệu quả của xử lý mất cân bằng phụ thuộc vào không gian đặc trưng**, nhất quán với nguyên lý của **[4]** Salekshahrezaee et al. (2023), DOI: `https://doi.org/10.1186/s40537-023-00684-w`: cùng `oversampling(0.1)` nhưng `baseline_v1` giảm AP (`M1 → M3: -0.009989` Val, `-0.008738` Test) còn `behavioral_v1` tăng nhẹ (`M2 → M4: +0.005692` Val, `+0.011168` Test). Liên hệ thêm **[5]** Du et al. (2023), DOI: `https://doi.org/10.3390/sym15040870` về vai trò biểu diễn đặc trưng kết hợp LightGBM.

### (b) Xu hướng mô tả trên Validation, chưa đủ ý nghĩa 95% trên Test
- `M4` (`behavioral_v1 + oversampling`) đạt AP cao nhất ở cả Validation (`0.900782`) và Test (`0.855711`), nhưng riêng hiệu ứng biên `M2 → M4` (`RQ2b`) có bootstrap 95% CI `[-0.0032, +0.0255]` (`significant_95 = False`) và Precision tại ngưỡng khóa thấp hơn `M2`.
- `CW1 (spw=10)` và `E7 (undersampling 0.1)` nhỉnh hơn `CW0/E6` trên Validation (`+0.001428` và `+0.003827`), nhưng chưa được đánh giá trên nhiều seed hay tập Test khóa (không được dùng để thay `M1–M4`).

### (c) Giả thuyết cần kiểm chứng thêm
- Tuning đồng thời điều chuẩn (`min_child_weight`, `reg_lambda`, `num_leaves`, `learning_rate`) có thể giúp `scale_pos_weight` cao bớt méo Hessian hay không.
- Cost-sensitive learning theo giá trị giao dịch `amt` (`sample_weight`) có tối ưu tổn thất tài chính tốt hơn trọng số lớp cố định hay không.
- Kết hợp tái lấy mẫu + hiệu chỉnh xác suất (Platt scaling / isotonic regression) trên nhiều seed và dữ liệu ngân hàng thực tế.

---

## 7. Hạn chế và khuyến nghị vận hành

- **Hạn chế:** Sparkov là dữ liệu mô phỏng (không suy rộng trực tiếp sang ngân hàng thực); chỉ dùng một temporal split cố định và một `seed = 42`; LightGBM giữ cấu hình cây nông cố định (`num_leaves=15`, `n_estimators=100`); chưa hiệu chỉnh xác suất sau cân bằng; chưa thử cost-sensitive theo `amt` hoặc kết hợp sampling + weighting.
- **Khuyến nghị:** Giữ nguyên **M1–M4** đã khóa cho báo cáo chính. Về mặt kỹ thuật triển khai LightGBM cho bài toán gian lận mất cân bằng, **ưu tiên thiết kế đặc trưng hành vi và kiểm soát ngưỡng theo `FPR`/ngân sách cảnh báo** trên tập validation tự nhiên thay vì đặt mặc định `scale_pos_weight = N_neg / N_pos`. Nếu tài nguyên tính toán hạn chế, `undersampling(0.1)` là phương án thực dụng (`65,648` dòng, fit `4.62s`, `Val AP = 0.898917`).
