# FA-01 — Phân tích feature ablation trên Sparkov

## 1. Tóm tắt và câu hỏi nghiên cứu

So sánh FA0–FA5 theo average precision (AP) trên tuning và development holdout. Đây là mô tả trên Sparkov mô phỏng, với một protocol theo thời gian; không suy rộng trực tiếp sang ngân hàng thực. Các so sánh không chứng minh quan hệ nhân quả hay ý nghĩa thống kê.

## 2. Nguồn và protocol

Original split `aabb7d14153b48bc353dc84d25b624cce1b74f321edb74edfc6138ba08faf5b8`; development split `231fa081d3e64218044c5993b8469cdb329e7905ffed6878f9435b9ac155b4d6`. Fit 829,872 giao dịch/4,797 fraud; tuning 207,468/1,171; holdout 259,335/1,538. Cutoff fit/tuning: `2019-12-10T17:40:35`. Development holdout là validation đã sử dụng trong Sprint 2, không phải final test độc lập. Không đọc nhãn locked test.

Seed 42, sampling none; threshold được chọn trên tuning tại target FPR 1%. Target trên tuning không bảo đảm FPR holdout bằng 1%. Model identity đối chiếu bằng SHA và đường dẫn trong metadata; binary chưa được kiểm chứng. Các hyperparameters cố định theo metadata: `{"boosting_type": "gbdt", "class_weight": null, "colsample_bytree": 1.0, "importance_type": "split", "learning_rate": 0.05, "max_depth": -1, "min_child_samples": 20, "min_child_weight": 0.001, "min_split_gain": 0.0, "n_estimators": 100, "n_jobs": 4, "num_leaves": 15, "objective": null, "random_state": 42, "reg_alpha": 0.0, "reg_lambda": 0.0, "subsample": 1.0, "subsample_for_bin": 200000, "subsample_freq": 0, "verbosity": -1}`.

## 3. Nhóm feature

Baseline gồm bảy numeric (amt, hour, day_of_week, month, is_weekend, age_at_transaction, merchant_distance_km) và hai categorical (merchant, category) source features; `amt` và `hour` thuộc baseline. Tổng số source features không phải số cột sau encoding. FA1–FA4 lần lượt thêm một nhóm vào baseline; đây là add-one-group, không phải leave-one-group-out từ full model.

| Experiment | Số source features | Features thêm |
| --- | --- | --- |
| FA0 | 9 | Baseline |
| FA1 | 12 | txn_count_1h, txn_count_24h, txn_count_7d |
| FA2 | 12 | hist_amt_mean, hist_amt_std, amt_ratio |
| FA3 | 11 | txn_recency, hour_deviation |
| FA4 | 11 | is_new_merchant, is_new_category |
| FA5 | 19 | txn_count_1h, txn_count_24h, txn_count_7d, hist_amt_mean, hist_amt_std, amt_ratio, txn_recency, is_new_merchant, is_new_category, hour_deviation |

## 4. Metrics và kết quả

AP theo `sklearn.metrics.average_precision_score`, không đồng nhất với diện tích PR tính bằng hình thang; AP tính từ điểm số trên toàn bộ các ngưỡng. Precision, recall, F1 và FPR lấy tại threshold đã chọn trên tuning. Thời gian huấn luyện chỉ có trong tuning CSV, không phải thời gian đánh giá holdout.

| Tập | ID | AP | ROC-AUC | Precision | Recall | F1 | FPR | Threshold | TP | FP | TN | FN | Train giây |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Tuning | FA0 | 0.810469 | 0.989660 | 0.346020 | 0.931682 | 0.504625 | 0.009995 | 0.022175 | 1091 | 2062 | 204235 | 80 | 2.661 |
| Tuning | FA1 | 0.876555 | 0.994556 | 0.349527 | 0.946200 | 0.510481 | 0.009995 | 0.013468 | 1108 | 2062 | 204235 | 63 | 3.145 |
| Tuning | FA2 | 0.842458 | 0.994600 | 0.348793 | 0.937660 | 0.508451 | 0.009937 | 0.018980 | 1098 | 2050 | 204247 | 73 | 3.165 |
| Tuning | FA3 | 0.867227 | 0.995876 | 0.349527 | 0.946200 | 0.510481 | 0.009995 | 0.016924 | 1108 | 2062 | 204235 | 63 | 2.918 |
| Tuning | FA4 | 0.871749 | 0.995842 | 0.347425 | 0.933390 | 0.506370 | 0.009952 | 0.018658 | 1093 | 2053 | 204244 | 78 | 3.047 |
| Tuning | FA5 | 0.887639 | 0.997301 | 0.351164 | 0.953032 | 0.513221 | 0.009995 | 0.009447 | 1116 | 2062 | 204235 | 55 | 5.166 |
| Development holdout | FA0 | 0.836983 | 0.992047 | 0.386163 | 0.936281 | 0.546801 | 0.008879 | 0.022175 | 1440 | 2289 | 255508 | 98 | — |
| Development holdout | FA1 | 0.885302 | 0.996269 | 0.357702 | 0.951235 | 0.519900 | 0.010190 | 0.013468 | 1463 | 2627 | 255170 | 75 | — |
| Development holdout | FA2 | 0.813912 | 0.992573 | 0.372189 | 0.936281 | 0.532643 | 0.009422 | 0.018980 | 1440 | 2429 | 255368 | 98 | — |
| Development holdout | FA3 | 0.873949 | 0.995571 | 0.412253 | 0.936281 | 0.572451 | 0.007964 | 0.016924 | 1440 | 2053 | 255744 | 98 | — |
| Development holdout | FA4 | 0.883542 | 0.996494 | 0.389762 | 0.935631 | 0.550287 | 0.008739 | 0.018658 | 1439 | 2253 | 255544 | 99 | — |
| Development holdout | FA5 | 0.894938 | 0.997072 | 0.341799 | 0.953836 | 0.503259 | 0.010958 | 0.009447 | 1467 | 2825 | 254972 | 71 | — |

![Hình 1. AP tuning; đường gạch là FA0.](../../../results/features/fa01/figures/ap_comparison_tuning.png)

*Hình 1. AP tuning; đường gạch là FA0.*

![Hình 2. AP development holdout, dùng mô tả.](../../../results/features/fa01/figures/ap_comparison_holdout.png)

*Hình 2. AP development holdout, dùng mô tả.*

![Hình 3. So sánh AP theo tập.](../../../results/features/fa01/figures/ap_comparison_across_splits.png)

*Hình 3. So sánh AP theo tập.*

## 5. Chênh lệch so với baseline và gap

Delta tuyệt đối = AP nhóm − AP FA0 trên cùng tập. Điểm phần trăm = 100 × delta; cải thiện tương đối = 100 × delta / AP FA0. Không cộng các delta nhóm đơn để suy ra FA5.

| ID | Δ tuning | Tuning pp | Tuning tương đối | Δ holdout | Holdout pp | Holdout tương đối | Holdout − tuning |
| --- | --- | --- | --- | --- | --- | --- | --- |
| FA0 | 0.000000 | 0.000 | 0.00% | 0.000000 | 0.000 | 0.00% | 0.026514 |
| FA1 | 0.066086 | 6.609 | 8.15% | 0.048319 | 4.832 | 5.77% | 0.008747 |
| FA2 | 0.031990 | 3.199 | 3.95% | -0.023071 | -2.307 | -2.76% | -0.028547 |
| FA3 | 0.056758 | 5.676 | 7.00% | 0.036966 | 3.697 | 4.42% | 0.006722 |
| FA4 | 0.061280 | 6.128 | 7.56% | 0.046560 | 4.656 | 5.56% | 0.011793 |
| FA5 | 0.077170 | 7.717 | 9.52% | 0.057955 | 5.796 | 6.92% | 0.007299 |

Xếp hạng chính theo tuning AP: FA5 > FA1 > FA4 > FA3 > FA2 > FA0. Xếp hạng holdout mô tả: FA5 > FA1 > FA4 > FA3 > FA0 > FA2. Gap dương không tự chứng minh khả năng tổng quát; gap âm không tự chứng minh overfitting. Hai tập có thể khác thời gian, prevalence và độ khó.

![Hình 4. Delta AP theo điểm phần trăm; giá trị âm được giữ.](../../../results/features/fa01/figures/ap_delta_vs_baseline.png)

*Hình 4. Delta AP theo điểm phần trăm; giá trị âm được giữ.*

![Hình 5. Xếp hạng tuning; 1 là cao nhất.](../../../results/features/fa01/figures/feature_group_ranking.png)

*Hình 5. Xếp hạng tuning; 1 là cao nhất.*

![Hình 6. Holdout AP trừ tuning AP.](../../../results/features/fa01/figures/generalization_gap.png)

*Hình 6. Holdout AP trừ tuning AP.*

## 6. Frequency

FA1 là nhóm đơn có AP tuning cao nhất trong thí nghiệm này. DA-01 ghi nhóm 3–5 giao dịch trong 1h có 3,247 mẫu, 319 fraud, rate 9.824%; các cửa sổ 1h, 24h và 7d có thể có xu hướng khác nhau. Không kết luận cửa sổ tốt nhất trước TW-01.

## 7. Amount

FA2 tăng 3.199 điểm phần trăm trên tuning và giảm 2.307 điểm phần trăm trên holdout so với FA0. DA-01 ghi `amt_ratio > 10` có 7,047 mẫu, 1,926 fraud, rate 27.331%. Association đơn biến không bảo đảm incremental predictive contribution. Redundancy với amount baseline, temporal shift và interactions là giả thuyết cần kiểm tra; chưa xác định nguyên nhân.

## 8. Temporal và novelty

Behavioral temporal gồm `txn_recency`, `hour_deviation`; `hour` là baseline. DA-01 median recency fraud/non-fraud là 4,789.5/16,464.0 giây; median hour deviation tương ứng 5.356/4.743 giờ. Đây là mô tả, không chứng minh tác động độc lập.

Merchant mới có fraud rate 0.773% (442,345 mẫu); category mới 2.848% (12,993 mẫu). Cold-start có 964 mẫu và 56 fraud; novelty có thể liên quan lịch sử ngắn và không đồng nghĩa fraud. FA4 chỉ thêm hai source features và đạt AP như bảng trên trong protocol này.

## 9. Full behavioral và liên hệ DA-01

FA5 có AP tuning 0.887639 so với FA0 0.810469; so với các nhóm đơn, chênh lệch tuning lần lượt: FA1: +0.011084, FA2: +0.045181, FA3: +0.020412, FA4: +0.015890. Kết quả không chứng minh synergy, không khẳng định mọi feature đều cần thiết hay FA5 là production model.

| Nhóm | Bằng chứng DA-01 | Δ tuning | Δ holdout | Giới hạn |
| --- | --- | --- | --- | --- |
| frequency | 1h frequency: 3–5 giao dịch trước anchor; 24h frequency: 11–20 giao dịch trước anchor; 7d frequency: không có giao dịch trong 7 ngày; 7d frequency: trên 60 giao dịch | 0.066086 | 0.048319 | Retrospective association; DA-01 train includes tuning; no causal or independent evidence. |
| amount | amt_ratio > 10; amt_ratio thiếu | 0.031990 | -0.023071 | Retrospective association; DA-01 train includes tuning; no causal or independent evidence. |
| temporal | Median recency fraud/non-fraud 4789.5/16464.0 giây; median hour deviation 5.356/4.743 giờ | 0.056758 | 0.036966 | Retrospective association; DA-01 train includes tuning; no causal or independent evidence. |
| novelty | Merchant mới; Category mới | 0.061280 | 0.046560 | Retrospective association; DA-01 train includes tuning; no causal or independent evidence. |
| all | 1h frequency: 3–5 giao dịch trước anchor; 24h frequency: 11–20 giao dịch trước anchor; 7d frequency: không có giao dịch trong 7 ngày; 7d frequency: trên 60 giao dịch; amt_ratio > 10; amt_ratio thiếu; Merchant mới; Category mới; Cold-start: giao dịch đầu tiên theo timestamp của thẻ | 0.077170 | 0.057955 | Retrospective association; DA-01 train includes tuning; no causal or independent evidence. |

DA-01 dùng original train bao gồm tuning subset; bằng chứng này chỉ dùng giải thích hồi cứu và không độc lập với tuning. Không dùng development holdout để chọn lại feature set, hyperparameters hay threshold.

![Hình 7. Precision và recall holdout tại threshold tuning; không phải PR curve.](../../../results/features/fa01/figures/precision_recall_comparison.png)

*Hình 7. Precision và recall holdout tại threshold tuning; không phải PR curve.*

![Hình 8. Recall và FPR holdout tại threshold tuning; không phải ROC curve.](../../../results/features/fa01/figures/recall_fpr_comparison.png)

*Hình 8. Recall và FPR holdout tại threshold tuning; không phải ROC curve.*

## 10. Giới hạn và bàn giao

Không có confidence interval hay kiểm định significance riêng cho FA0–FA5. Add-one-group không đo đóng góp biên từng nhóm trong full model. TW-01 cần hỏi cửa sổ 1h, 24h, 7d nào có AP tuning cao nhất và kết hợp có cải thiện so với từng cửa sổ không. DA-02 cần xem feature importance có phù hợp ablation và tại sao gain thấp vẫn có thể đi cùng cải thiện AP ở cấp nhóm.

## 11. Tái lập

Từ repository root, có DA-01 commit `c6be9cb0c80a361ebd0b17c1009252c05ff7e535` trong Git object store, chạy vào đường dẫn mới:

```powershell
python -m src.features.feature_ablation_analysis --output-dir results/features/fa01_reproduction --report-path docs/trung/final_research/FA01_REPRODUCTION.md
```

CLI từ chối ghi đè. Không cần DA-01 merge và không cần model binary để đọc aggregate. Xem `metadata.json` cùng thư mục output để đối chiếu hash.
