# DA-02 — Feature Importance and Model Interpretation

## 1. Mục tiêu

Mô tả cách M1–M4 sử dụng feature theo Gain và Split; đối chiếu với nghiên cứu DA-01, FA-01 và TW-01. Đây là diễn giải mô tả model, không phải ước lượng quan hệ nhân quả.

## 2. Nguồn và protocol

M1/M3 dùng baseline gồm 9 feature gốc; M2/M4 bổ sung đúng 10 behavioral features. M1/M2 dùng strategy none, M3/M4 dùng oversampling. Cả bốn cấu hình dùng cùng LightGBM hyperparameters: n_estimators=100, learning_rate=0.05, num_leaves=15, n_jobs=4, random_state=42, verbosity=-1; seed 42, model ID lgbm. Study lock và validation summary cùng xác nhận model identity; model binaries không hiện diện nên binary SHA chưa được kiểm tra lại.

Threshold method là target FPR=0.010, được khóa trên validation. Mỗi cấu hình có 259,335 validation rows, trong đó 1,538 fraud. Split hash giữ nguyên aabb7d14153b48bc353dc84d25b624cce1b74f321edb74edfc6138ba08faf5b8. AP (Average Precision) validation lần lượt là 0.880187, 0.895090, 0.870198 và 0.900782; training time lấy từ validation summary đã lưu.

Importance source là results/evaluation/sparkov/ablation/error_analysis/feature_importance.csv. Producer cộng one-hot columns về source feature. Gain là tổng gain reduction của các split dùng feature; Split là số lần feature được dùng. Mỗi metric được chuẩn hóa trong từng model: Gain chia tổng Gain, Split chia tổng Split. Raw Gain giữa models không được so sánh trực tiếp. Group total và mean share per feature được báo riêng để kiểm soát khác biệt số feature.

Source importance được ghi trong một commit có cả test evaluation/error analysis. Tuy nhiên DA-02 chỉ đọc bảng importance, config, lock metadata và validation summary; không mở test result files hay test labels. Hàm producer tính feature importance từ booster statistics, không dùng nhãn.

## 3. Top features

| Model | Top 10 Gain (normalized share) | Top 10 Split (normalized share) |
| --- | --- | --- |
| M1 | category (38.65%), amt (31.14%), hour (19.14%), age_at_transaction (9.95%), merchant_distance_km (0.43%), merchant (0.40%), month (0.24%), day_of_week (0.06%), is_weekend (0.00%) | amt (32.43%), category (27.86%), hour (12.50%), age_at_transaction (10.79%), merchant (9.64%), month (3.21%), merchant_distance_km (2.21%), day_of_week (1.29%), is_weekend (0.07%) |
| M2 | category (34.42%), amt (27.50%), hour (17.12%), age_at_transaction (7.04%), hist_amt_mean (3.55%), hour_deviation (3.46%), amt_ratio (2.15%), txn_count_24h (1.29%), txn_recency (1.16%), txn_count_7d (0.86%) | amt (19.36%), category (17.14%), hour (11.36%), txn_recency (7.93%), hist_amt_mean (7.21%), txn_count_7d (6.64%), merchant (6.29%), txn_count_24h (5.71%), age_at_transaction (4.93%), amt_ratio (3.79%) |
| M3 | amt (72.26%), category (17.67%), hour (8.24%), age_at_transaction (1.55%), month (0.13%), merchant (0.10%), merchant_distance_km (0.05%), day_of_week (0.02%), is_weekend (0.00%) | category (39.86%), amt (34.71%), hour (14.21%), age_at_transaction (7.14%), merchant (1.50%), month (1.36%), merchant_distance_km (0.79%), day_of_week (0.43%), is_weekend (0.00%) |
| M4 | amt (68.70%), category (15.69%), hour (7.54%), hist_amt_mean (1.73%), txn_recency (1.67%), txn_count_7d (1.19%), txn_count_24h (1.13%), age_at_transaction (0.73%), hour_deviation (0.56%), txn_count_1h (0.52%) | category (27.79%), amt (25.64%), hour (13.14%), txn_recency (8.07%), txn_count_7d (5.43%), hist_amt_mean (4.29%), txn_count_24h (4.21%), age_at_transaction (3.21%), hour_deviation (2.29%), merchant (1.93%) |

![Top Gain importance](../../../results/features/da02/figures/importance_top_gain_by_model.png)

![Top Split importance](../../../results/features/da02/figures/importance_top_split_by_model.png)

## 4. Nhóm hành vi

Mapping theo feature contract: Frequency gồm ba txn_count windows; Amount gồm hist_amt_mean, hist_amt_std, amt_ratio; Temporal gồm txn_recency và hour_deviation; Novelty gồm is_new_merchant và is_new_category. Chín feature gốc được giữ thành nhóm Baseline riêng. Mapping chi tiết và checksum nằm trong metadata.

| Model | Group | n | Total Gain | Mean Gain/feature | Total Split | Mean Split/feature |
| --- | --- | --- | --- | --- | --- | --- |
| M2 | Frequency | 3 | 2.42% | 0.81% | 14.64% | 4.88% |
| M2 | Amount | 3 | 6.22% | 2.07% | 13.93% | 4.64% |
| M2 | Temporal | 2 | 4.62% | 2.31% | 11.00% | 5.50% |
| M2 | Novelty | 2 | 0.04% | 0.02% | 0.14% | 0.07% |
| M4 | Frequency | 3 | 2.84% | 0.95% | 11.29% | 3.76% |
| M4 | Amount | 3 | 2.06% | 0.69% | 6.50% | 2.17% |
| M4 | Temporal | 2 | 2.22% | 1.11% | 10.36% | 5.18% |
| M4 | Novelty | 2 | 0.00% | 0.00% | 0.00% | 0.00% |

![Normalized importance by group](../../../results/features/da02/figures/behavioral_group_importance.png)

Mỗi group total là tổng share của các feature trong nhóm. Mean share/feature được tính riêng; các số này mô tả tree usage trong model, không phải đóng góp độc lập vào AP.

## 5. So sánh M1–M4

M2−M1 và M4−M3 so sánh việc thêm behavioral features trong mỗi sampling condition. M3−M1 và M4−M2 so sánh oversampling trong mỗi feature set.

| Pair, right minus left | Group | Delta Gain share (pp) | Delta Split share (pp) |
| --- | --- | --- | --- |
| M2 minus M1 | Baseline | -13.30 pp | -39.71 pp |
| M2 minus M1 | Frequency | +2.42 pp | +14.64 pp |
| M2 minus M1 | Amount | +6.22 pp | +13.93 pp |
| M2 minus M1 | Temporal | +4.62 pp | +11.00 pp |
| M2 minus M1 | Novelty | +0.04 pp | +0.14 pp |
| M4 minus M3 | Baseline | -7.13 pp | -28.14 pp |
| M4 minus M3 | Frequency | +2.84 pp | +11.29 pp |
| M4 minus M3 | Amount | +2.06 pp | +6.50 pp |
| M4 minus M3 | Temporal | +2.22 pp | +10.36 pp |
| M4 minus M3 | Novelty | +0.00 pp | +0.00 pp |
| M3 minus M1 | Baseline | +0.00 pp | +0.00 pp |
| M3 minus M1 | Frequency | +0.00 pp | +0.00 pp |
| M3 minus M1 | Amount | +0.00 pp | +0.00 pp |
| M3 minus M1 | Temporal | +0.00 pp | +0.00 pp |
| M3 minus M1 | Novelty | +0.00 pp | +0.00 pp |
| M4 minus M2 | Baseline | +6.17 pp | +11.57 pp |
| M4 minus M2 | Frequency | +0.42 pp | -3.36 pp |
| M4 minus M2 | Amount | -4.16 pp | -7.43 pp |
| M4 minus M2 | Temporal | -2.39 pp | -0.64 pp |
| M4 minus M2 | Novelty | -0.04 pp | -0.14 pp |

M3−M1 có group-level delta bằng 0 vì cả hai cấu hình chỉ có nhóm Baseline và tổng normalized share của nhóm đó bằng 100%. Điều này không có nghĩa importance của từng feature giống nhau; xem các dòng feature trong model_importance_comparison.csv.

## 6. Liên hệ DA-01 và FA-01

DA-01 association excerpts: Frequency — 1h frequency: 3–5 giao dịch trước anchor: rate=9.8245% | 24h frequency: 11–20 giao dịch trước anchor: rate=0.1798% | 7d frequency: không có giao dịch trong 7 ngày: rate=4.7974%; Amount — amt_ratio > 10: rate=27.3308% | amt_ratio thiếu: rate=5.8091%; Temporal — Median recency fraud/non-fraud 4789.5/16464.0 seconds; median hour deviation 5.356/4.743 hours; Novelty — Merchant mới: rate=0.7729% | Category mới: rate=2.8477%. Đây là các lát cắt mô tả trên train, không phải predictive performance. Trong train cụ thể, toàn bộ 964 giao dịch thiếu amt_ratio thuộc cold-start, gồm 56 fraud và 908 non-fraud. Không khái quát rằng thiếu amt_ratio luôn đồng nghĩa cold-start.

| Group | FA | Tuning AP | Delta tuning AP vs FA0 | Delta holdout AP vs FA0 | M4 Gain share |
| --- | --- | --- | --- | --- | --- |
| Frequency | FA1 | 0.8766 | +0.0661 | +0.0483 | 2.84% |
| Amount | FA2 | 0.8425 | +0.0320 | -0.0231 | 2.06% |
| Temporal | FA3 | 0.8672 | +0.0568 | +0.0370 | 2.22% |
| Novelty | FA4 | 0.8717 | +0.0613 | +0.0466 | 0.00% |

FA2 có tuning delta +0.0320 và development holdout delta -0.0231; behavioral Amount normalized Gain share là 2.06% trong M4. FA1 là nhóm đơn có rank tuning cao nhất trong các nhóm hành vi; FA5 có tuning AP delta +0.0772. Các kết quả không cần ép phải trùng: EDA association, tree importance và ablation AP đo các hiện tượng khác nhau. Feature interaction, sampling và độ ổn định theo development split là giới hạn cần cân nhắc.

![Importance and FA ablation AP](../../../results/features/da02/figures/importance_ablation_relationship.png)

## 7. Liên hệ TW-01

TW1 = baseline + count 1h; TW4 = baseline + count 1h, 24h và 7d. AP tuning / development holdout của TW1 là 0.867985 / 0.881148; TW4 là 0.876555 / 0.885302. AP của TW4 cao hơn TW1 trên cả hai split đã báo cáo. Các holdout numbers chỉ được mô tả, không dùng để chọn lại feature hoặc threshold.

| M4 count feature | Gain share | Split share | In TW1 | In TW4 |
| --- | --- | --- | --- | --- |
| txn_count_1h | 0.52% | 1.64% | True | True |
| txn_count_24h | 1.13% | 4.21% | False | True |
| txn_count_7d | 1.19% | 5.43% | False | True |

Importance của M2/M4 không xác lập đóng góp riêng của từng cửa sổ vào TW1/TW4 AP. Các thí nghiệm có protocol khác nhau.

![Temporal window tree importance](../../../results/features/da02/figures/temporal_window_importance.png)

## 8. Phát hiện và giới hạn

1. Feature gốc chiếm phần lớn tree usage trong các model; một behavioral group có share nhỏ vẫn có thể đi cùng ablation AP tăng.
2. FA5 có tuning AP delta +0.0772; nhóm đơn có rank tuning cao nhất là FA1. FA2 holdout delta là -0.0231, nên tuning result riêng không chứng minh lợi ích ổn định.
3. Cả ba frequency windows được model M4 sử dụng với mức normalized share khác nhau; đây không phải kiểm định độc lập.
4. Không có kiểm định statistical significance, permutation importance, causal attribution hoặc retraining.
5. Model binaries không có; identity chỉ xác nhận ở mức metadata. Importance gốc không được tái sinh trong DA-02.
6. Các bảng DA-01/FA-01/TW-01 cần cho cross-analysis đã được snapshot dưới results/features/da02/inputs. Pinned commits hiện truy cập được, nhưng refs có thể bị xóa theo chính sách repository; snapshot làm đầu vào DA-02 độc lập với tuổi thọ refs đó.
7. Full pytest suite chưa chạy; chỉ targeted DA-02 tests.

## 9. Tái lập

Từ repository root, với dependencies hiện có:

~~~powershell
python -m src.features.da02_reporting
python -m pytest tests/test_feature_importance_analysis.py -q
~~~

CLI chỉ đọc metadata/model configs, study lock, validation summary, feature importance summary và sáu snapshot CSV. CLI chỉ ghi results/features/da02/ cùng báo cáo này; không cần model binaries hoặc raw/split data.

**Test labels accessed:** No
**Models retrained:** No
**Metadata/checksums:** [results/features/da02/metadata.json](../../../results/features/da02/metadata.json)
