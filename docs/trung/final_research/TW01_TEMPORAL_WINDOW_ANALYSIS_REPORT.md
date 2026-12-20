# TW-01 — Phân tích cửa sổ thời gian

## 1. Tóm tắt và câu hỏi nghiên cứu

So sánh AP và metrics theo threshold cho 1h, 24h, 7d và tổ hợp trên Sparkov synthetic. Trong ba cửa sổ đơn, tuning AP cao nhất là TW1; trong năm cấu hình, tuning AP cao nhất là TW4. So sánh không chứng minh nguyên nhân hoặc ý nghĩa thống kê.

## 2. Nguồn và protocol

Split gốc `aabb7d14153b48bc353dc84d25b624cce1b74f321edb74edfc6138ba08faf5b8`; development split `231fa081d3e64218044c5993b8469cdb329e7905ffed6878f9435b9ac155b4d6`; cutoff `2019-12-10T17:40:35`. Fit 829,872/4,797 fraud; tuning 207,468/1,171 fraud; development holdout 259,335/1,538 fraud. Seed 42, sampling none, hyperparameters cố định. Threshold lấy từ tuning với target FPR 1%; FPR holdout không bị ràng buộc bằng 1%. Holdout là validation development, không phải final independent test; không đọc nhãn locked test.

TW0 tái sử dụng FA0, TW4 tái sử dụng FA1; model SHA/path/features và các aggregate metrics khớp ở mức metadata. Đây không phải các lần lặp độc lập. Binary chưa được kiểm chứng. `n` và `n_fraud` trống trong CSV TW0/TW4 được giữ ở các cột `source_n`, `source_n_fraud`; số dùng trong bảng được lấy từ FA0/FA1 và cột `count_source` ghi nguồn.

## 3. Định nghĩa

TW0 baseline 9 source features; TW1 thêm txn_count_1h; TW2 thêm txn_count_24h; TW3 thêm txn_count_7d; TW4 thêm cả ba. Số source features không phải số cột sau encoding. AP là `average_precision_score`, không phải PR-AUC hình thang; precision/recall/F1/FPR phụ thuộc threshold. Thời gian training chỉ có ở nguồn tuning, gồm các model reuse.

| Tập | ID | AP | ROC-AUC | Precision | Recall | F1 | FPR | Alert rate | Threshold | TP | FP | TN | FN | Train giây |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Tuning | TW0 | 0.810469 | 0.989660 | 0.346020 | 0.931682 | 0.504625 | 0.009995 | 0.015198 | 0.022175 | 1091 | 2062 | 204235 | 80 | 2.661 |
| Tuning | TW1 | 0.867985 | 0.996300 | 0.348499 | 0.941930 | 0.508764 | 0.009995 | 0.015255 | 0.020845 | 1103 | 2062 | 204235 | 68 | 2.966 |
| Tuning | TW2 | 0.853967 | 0.989749 | 0.347881 | 0.939368 | 0.507731 | 0.009995 | 0.015241 | 0.019550 | 1100 | 2062 | 204235 | 71 | 2.781 |
| Tuning | TW3 | 0.856620 | 0.995588 | 0.347068 | 0.935098 | 0.506241 | 0.009986 | 0.015207 | 0.015093 | 1095 | 2060 | 204237 | 76 | 2.814 |
| Tuning | TW4 | 0.876555 | 0.994556 | 0.349527 | 0.946200 | 0.510481 | 0.009995 | 0.015279 | 0.013468 | 1108 | 2062 | 204235 | 63 | 3.145 |
| Development holdout | TW0 | 0.836983 | 0.992047 | 0.386163 | 0.936281 | 0.546801 | 0.008879 | 0.014379 | 0.022175 | 1440 | 2289 | 255508 | 98 | — |
| Development holdout | TW1 | 0.881148 | 0.996541 | 0.400717 | 0.944733 | 0.562742 | 0.008429 | 0.013982 | 0.020845 | 1453 | 2173 | 255624 | 85 | — |
| Development holdout | TW2 | 0.856616 | 0.991927 | 0.375524 | 0.931730 | 0.535301 | 0.009244 | 0.014715 | 0.019550 | 1433 | 2383 | 255414 | 105 | — |
| Development holdout | TW3 | 0.874324 | 0.995815 | 0.354359 | 0.946034 | 0.515592 | 0.010283 | 0.015833 | 0.015093 | 1455 | 2651 | 255146 | 83 | — |
| Development holdout | TW4 | 0.885302 | 0.996269 | 0.357702 | 0.951235 | 0.519900 | 0.010190 | 0.015771 | 0.013468 | 1463 | 2627 | 255170 | 75 | — |

## 4. Tuning, holdout và delta

Delta tuyệt đối = AP cấu hình trừ AP tham chiếu trên cùng tập; điểm phần trăm = 100×delta và cải thiện tương đối = 100×delta/AP tham chiếu. Holdout chỉ mô tả, không dùng chọn lại feature hoặc threshold.

| ID | Δ tuning vs TW0 | pp vs TW0 | Tương đối vs TW0 | Δ tuning vs TW1 | pp vs TW1 | Tương đối vs TW1 | Δ holdout vs TW0 | Holdout − tuning |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| TW0 | +0.000000 | +0.000 | +0.00% | -0.057516 | -5.752 | -6.63% | +0.000000 | +0.026514 |
| TW1 | +0.057516 | +5.752 | +7.10% | +0.000000 | +0.000 | +0.00% | +0.044166 | +0.013164 |
| TW2 | +0.043499 | +4.350 | +5.37% | -0.014017 | -1.402 | -1.61% | +0.019634 | +0.002649 |
| TW3 | +0.046151 | +4.615 | +5.69% | -0.011365 | -1.137 | -1.31% | +0.037342 | +0.017704 |
| TW4 | +0.066086 | +6.609 | +8.15% | +0.008571 | +0.857 | +0.99% | +0.048319 | +0.008747 |

Tổ hợp TW4 trừ 1h TW1 là +0.008571 AP trên tuning (+0.857 điểm phần trăm), và +0.004154 trên holdout (+0.415 điểm phần trăm). Chênh lệch không chứng minh synergy. Xếp hạng tuning: TW4 > TW1 > TW3 > TW2 > TW0; holdout mô tả: TW4 > TW1 > TW3 > TW2 > TW0. Gap dương hay âm không đủ chứng minh generalization hay overfitting.

![Hình 1. AP tuning; TW0 làm đường tham chiếu.](../../../results/features/tw01/figures/tw_ap_tuning.png)

*Hình 1. AP tuning; TW0 làm đường tham chiếu.*

![Hình 2. AP development holdout, chỉ mô tả.](../../../results/features/tw01/figures/tw_ap_holdout.png)

*Hình 2. AP development holdout, chỉ mô tả.*

![Hình 3. AP theo tập.](../../../results/features/tw01/figures/tw_ap_across_splits.png)

*Hình 3. AP theo tập.*

![Hình 4. Delta AP so với TW0, điểm phần trăm.](../../../results/features/tw01/figures/tw_delta_vs_baseline.png)

*Hình 4. Delta AP so với TW0, điểm phần trăm.*

![Hình 5. Thứ hạng tuning, 1 là cao nhất.](../../../results/features/tw01/figures/tw_window_ranking.png)

*Hình 5. Thứ hạng tuning, 1 là cao nhất.*

![Hình 6. Holdout AP trừ tuning AP.](../../../results/features/tw01/figures/tw_generalization_gap.png)

*Hình 6. Holdout AP trừ tuning AP.*

![Hình 7. Delta AP so với TW1, điểm phần trăm.](../../../results/features/tw01/figures/tw_incremental_gain_vs_1h.png)

*Hình 7. Delta AP so với TW1, điểm phần trăm.*

## 5. Precision, recall, FPR và alert rate

Bảng trên trình bày metrics tại threshold tuning. Đây là điểm vận hành riêng của mỗi model, không phải PR hay ROC curve. Chênh lệch cần được xem cùng số lượng cảnh báo và FPR; không chọn lại threshold trên holdout.

Trên development holdout, TW4 so với TW1 phát hiện thêm 10 fraud và tạo thêm 454 false positives. TW1 có precision 0.4007, F1 0.5627 và FPR 0.0084, so với 0.3577, 0.5199 và 0.0102 của TW4 tại các threshold đã khóa. Trade-off này chỉ mô tả kết quả holdout; không dùng để chọn lại feature hoặc threshold.

![Hình 8. Precision và recall trên holdout.](../../../results/features/tw01/figures/tw_precision_recall.png)

*Hình 8. Precision và recall trên holdout.*

![Hình 9. Recall và FPR trên holdout.](../../../results/features/tw01/figures/tw_recall_fpr.png)

*Hình 9. Recall và FPR trên holdout.*

## 6. Liên hệ DA-01 và FA-01

DA-01 ghi nhóm 3–5 giao dịch 1h có 3,247 mẫu, 319 fraud và fraud rate 9.824%; các nhóm 24h và 7d không nhất thiết cùng xu hướng. FA-01 xác nhận nhóm frequency FA1 tương ứng TW4 và baseline FA0 tương ứng TW0, không phải independent replication. DA-01 dùng original train bao gồm tuning subset, nên không phải bằng chứng độc lập. Association không bảo đảm đóng góp dự báo hay quan hệ nhân quả.

## 7. Thảo luận, giới hạn và bàn giao

Đây là một temporal split trên dữ liệu mô phỏng; không có repeated seeds, khoảng tin cậy riêng hay kiểm định significance cho TW. Không kết luận cửa sổ 1h luôn tốt nhất ngoài dữ liệu và protocol hiện tại; không tuyên bố model production. DA-02 cần kiểm tra feature importance và mối liên hệ với ablation, không suy ra importance từ AP đơn lẻ.

## 8. Tái lập

Cần các commit DA-01 `c6be9cb0c80a361ebd0b17c1009252c05ff7e535` và FA-01 `f071e18ddb6c79b90934dd9f1ed75452e48cdba1` trong Git object store. Nếu clone chỉ lấy một branch hoặc không có các object này, trước tiên fetch hai branch nghiên cứu từ origin, sau đó kiểm tra sự hiện diện của cả hai commit. Commit SHA được ghim không tự tải object từ GitHub.

```powershell
git fetch origin refs/heads/trung/da01-behavioral-mining:refs/remotes/origin/trung/da01-behavioral-mining refs/heads/trung/fa01-feature-ablation-analysis:refs/remotes/origin/trung/fa01-feature-ablation-analysis
git cat-file -e 'c6be9cb0c80a361ebd0b17c1009252c05ff7e535^{commit}'
git cat-file -e 'f071e18ddb6c79b90934dd9f1ed75452e48cdba1^{commit}'
```

Từ repository root, dùng đường dẫn mới:

```powershell
python -m src.features.temporal_window_analysis --output-dir results/features/tw01_reproduction --report-path docs/trung/final_research/TW01_REPRODUCTION.md
```
