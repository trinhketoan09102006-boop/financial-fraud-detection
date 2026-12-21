# DA-01 — Phân tích khám phá hành vi giao dịch

**Trạng thái nghiệm thu:** DA01_DEVELOPMENT_TEST_GATE: `PASS`; FULL_SUITE_STATUS: `NOT_VERIFIED` do không chạy kiểm thử tích hợp đọc nhãn test thật. TEST_LABELS_ACCESSED: `NO`.

## 1. Mục tiêu và phạm vi

Phân tích mô tả 12 biến trên train của bộ dữ liệu Sparkov mô phỏng. Có 1,037,340 giao dịch: 5,968 fraud (0.5753%) và 1,031,372 non-fraud (99.4247%), tương đương xấp xỉ 1 fraud trên 172.8 giao dịch non-fraud. Mọi fraud rate và lift trong báo cáo đều tính từ số đếm nguyên chưa làm tròn. Không huấn luyện mô hình hoặc sử dụng nhãn holdout.

| Nhãn | Giao dịch | Tỷ lệ |
|---|---:|---:|
| Non-fraud | 1,031,372 | 99.425% |
| Fraud | 5,968 | 0.575% |
| Tổng | 1,037,340 | 100.000% |

Split hash: `aabb7d14153b48bc353dc84d25b624cce1b74f321edb74edfc6138ba08faf5b8`. Base commit: `1020d80f8e2152fc3c455c08f0177d90e9a4120c`. Vì DA-01 source đang thay đổi, commit SHA một mình không định danh mã đã chạy; source hashes và trạng thái working tree được ghi trong [../../../results/features/da01/metadata.json](../../../results/features/da01/metadata.json).

## 2. Nguồn dữ liệu, audit và phương pháp

Labels được đọc chỉ từ `data/splits/train.parquet`; từ processed Parquet chỉ đọc `trans_num`, `amt`, `hour`, `cc_num`, `timestamp`, không chọn `is_fraud`. Feature Parquet chỉ đọc 10 behavioral columns và `trans_num`; manifest chỉ dùng ID/split. Kiểm tra checksum input theo runtime metadata, Arrow schema, split hash, ID coverage một-một, nhãn nhị phân, không có ID trùng, join không làm tăng/giảm dòng, và đối chiếu `amt`/`hour` giữa train với processed.

Behavioral feature source dùng các giao dịch cùng thẻ có timestamp nhỏ hơn anchor; count cửa sổ là khoảng thời gian đóng ở dưới, mở ở trên theo source, với giao dịch cùng timestamp không được dùng làm lịch sử lẫn nhau. Historical mean/std là thống kê quá khứ; `hist_amt_std` dùng độ lệch chuẩn tổng thể; `amt_ratio` là amount hiện tại chia historical mean khi mean khác 0. `txn_recency` là giây, `hour_deviation` là khoảng cách tròn theo giờ. Timestamps không kèm timezone và đơn vị tiền không được xác định trong schema.

Missing lịch sử được giữ dưới dạng NaN, không gán 0. Các nhóm phân vị chia khoảng đóng phải và bảo toàn mọi mẫu; `Missing` được báo riêng. Fraud rate = fraud count / tổng mẫu nhóm; lift = fraud rate nhóm / baseline train. Nhóm dưới 100 mẫu được đánh dấu mô tả, không phải kiểm định ý nghĩa thống kê. CSV gốc giữ toàn bộ outlier; biểu đồ density chỉ hiển thị 0–P99 train và loại phần >P99 khỏi khung, ghi số/tỷ lệ bị lược cho từng lớp. Mật độ được chuẩn hóa riêng trong phần hiển thị của mỗi lớp, nên không thể đọc diện tích là tỷ trọng lớp trong toàn bộ train.

## 3. So sánh thống kê 12 biến theo lớp

Bảng dưới đây đối chiếu mean, median và tỷ lệ thiếu; với novelty còn có số lượng/tỷ lệ có giá trị 1 trong từng lớp. Độ lệch chuẩn sample, min/max và P25/P75/P95/P99 nằm đầy đủ trong [`descriptive_statistics_by_class.csv`](../../../results/features/da01/tables/descriptive_statistics_by_class.csv). Các đơn vị không nêu trong source được giữ nguyên.

| Biến | N Normal | Mean Normal | Median Normal | Thiếu Normal | N Fraud | Mean Fraud | Median Fraud | Thiếu Fraud | Binary x=1 (Normal / Fraud) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `txn_count_1h` (Frequency) | 1,031,372 | 0.190 | 0.000 | 0.000% | 5,968 | 0.671 | 0.000 | 0.000% | — |
| `txn_count_24h` (Frequency) | 1,031,372 | 3.939 | 3.000 | 0.000% | 5,968 | 4.258 | 4.000 | 0.000% | — |
| `txn_count_7d` (Frequency) | 1,031,372 | 25.455 | 23.000 | 0.000% | 5,968 | 18.629 | 17.000 | 0.000% | — |
| `amt` (Amount baseline) | 1,031,372 | 67.634 | 47.220 | 0.000% | 5,968 | 531.472 | 397.840 | 0.000% | — |
| `hist_amt_mean` (Amount) | 1,031,372 | 70.135 | 64.986 | 0.088% | 5,968 | 117.339 | 72.127 | 0.938% | — |
| `hist_amt_std` (Amount) | 1,031,372 | 129.444 | 111.553 | 0.088% | 5,968 | 157.000 | 125.168 | 0.938% | — |
| `amt_ratio` (Amount) | 1,031,372 | 0.991 | 0.662 | 0.088% | 5,968 | 6.938 | 5.164 | 0.938% | — |
| `hour` (Temporal baseline) | 1,031,372 | 12.798 | 14.000 | 0.000% | 5,968 | 13.933 | 22.000 | 0.000% | — |
| `txn_recency` (Temporal) | 1,031,372 | 32,536.486 | 16,464.000 | 0.088% | 5,968 | 21,322.925 | 4,789.500 | 0.938% | — |
| `hour_deviation` (Temporal) | 1,031,372 | 5.203 | 4.743 | 0.088% | 5,968 | 5.436 | 5.356 | 0.938% | — |
| `is_new_merchant` (Novelty) | 1,031,372 | 0.426 | 0.000 | 0.000% | 5,968 | 0.573 | 1.000 | 0.000% | x=1: 438,926 (42.557%) / 3,419 (57.289%) |
| `is_new_category` (Novelty) | 1,031,372 | 0.012 | 0.000 | 0.000% | 5,968 | 0.062 | 0.000 | 0.000% | x=1: 12,623 (1.224%) / 370 (6.200%) |

![Hình 1. Phân bố sáu biến hành vi được chọn; mật độ chuẩn hóa riêng theo lớp và giới hạn hiển thị P99.](../../../results/features/da01/figures/behavioral_feature_distribution_by_class.png)

*Hình 1. Phân bố sáu biến hành vi được chọn; mật độ chuẩn hóa riêng theo lớp và giới hạn hiển thị P99.*

Amount hiện tại có median 47.22 ở non-fraud và 397.84 ở fraud; mean tương ứng 67.63 và 531.47. Phân bố lệch phải, vì vậy median/P95 cần xem cùng mean. Bảng mô tả không điều chỉnh các yếu tố khác.

## 4. Phân tích tần suất giao dịch

Các khoảng dưới đây không chồng lấn. Giá trị count bằng 0 nằm trong `(-inf, 0]`; ranh giới 1, 2, 5, 10, 20, 30, 60 thuộc khoảng kết thúc tại đúng giá trị đó. Mỗi feature bảo toàn 1,037,340 giao dịch và 5,968 fraud; hàng Missing rỗng nếu không có giá trị thiếu.

| Cửa sổ / biến | Khoảng (đóng phải) | N | Fraud | Non-fraud | Fraud rate | Lift | N<100 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `txn_count_1h` | (-inf, 0.0] | 865,064 | 3,368 | 861,696 | 0.389% | 0.68× | Không |
| `txn_count_1h` | (0.0, 1.0] | 148,577 | 1,627 | 146,950 | 1.095% | 1.90× | Không |
| `txn_count_1h` | (1.0, 2.0] | 20,440 | 653 | 19,787 | 3.195% | 5.55× | Không |
| `txn_count_1h` | (2.0, 5.0] | 3,247 | 319 | 2,928 | 9.824% | 17.08× | Không |
| `txn_count_1h` | (5.0, inf] | 12 | 1 | 11 | 8.333% | 14.48× | Có |
| `txn_count_1h` | Missing | 0 | 0 | 0 | — | — | — |
| `txn_count_24h` | (-inf, 0.0] | 87,724 | 236 | 87,488 | 0.269% | 0.47× | Không |
| `txn_count_24h` | (0.0, 2.0] | 312,052 | 1,271 | 310,781 | 0.407% | 0.71× | Không |
| `txn_count_24h` | (2.0, 5.0] | 380,544 | 2,768 | 377,776 | 0.727% | 1.26× | Không |
| `txn_count_24h` | (5.0, 10.0] | 214,298 | 1,618 | 212,680 | 0.755% | 1.31× | Không |
| `txn_count_24h` | (10.0, 20.0] | 41,724 | 75 | 41,649 | 0.180% | 0.31× | Không |
| `txn_count_24h` | (20.0, inf] | 998 | 0 | 998 | 0.000% | 0.00× | Không |
| `txn_count_24h` | Missing | 0 | 0 | 0 | — | — | — |
| `txn_count_7d` | (-inf, 0.0] | 1,209 | 58 | 1,151 | 4.797% | 8.34× | Không |
| `txn_count_7d` | (0.0, 5.0] | 39,059 | 452 | 38,607 | 1.157% | 2.01× | Không |
| `txn_count_7d` | (5.0, 15.0] | 234,788 | 2,196 | 232,592 | 0.935% | 1.63× | Không |
| `txn_count_7d` | (15.0, 30.0] | 446,503 | 2,519 | 443,984 | 0.564% | 0.98× | Không |
| `txn_count_7d` | (30.0, 60.0] | 287,473 | 723 | 286,750 | 0.252% | 0.44× | Không |
| `txn_count_7d` | (60.0, inf] | 28,308 | 20 | 28,288 | 0.071% | 0.12× | Không |
| `txn_count_7d` | Missing | 0 | 0 | 0 | — | — | — |

Toàn bộ nhóm, gồm fraud/non-fraud count, rate, lift và cỡ mẫu được lưu ở [`frequency_fraud_rate.csv`](../../../results/features/da01/tables/frequency_fraud_rate.csv); thống kê phân bố giá trị trong từng lớp ở [`descriptive_statistics_by_class.csv`](../../../results/features/da01/tables/descriptive_statistics_by_class.csv).

Ở 1h, nhóm 3–5 có 3,247 mẫu, 319 fraud, rate 9.824% và lift 17.08×. Nhóm trên 5 chỉ có 12 mẫu nên rate nhạy với từng giao dịch. Cửa sổ 24h không tăng đơn điệu: nhóm 11–20 có 41,724 mẫu nhưng rate 0.180% (0.31×), trong khi các nhóm 3–10 ở bảng cao hơn baseline. Với 7d, count bằng 0 có 1,209 mẫu và rate 4.797% (8.34×); nhóm trên 60 có 28,308 mẫu, 20 fraud và rate 0.071% (0.12×). Không thể rút gọn các cửa sổ khác nhau thành giả định “giao dịch nhiều hơn luôn rủi ro hơn”. Count 7d bằng 0 cho phép thẻ có lịch sử cũ hơn 7 ngày, nên không phải cold-start.

![Hình 2. Fraud rate theo tần suất 1 giờ; nhóm N<100 được giữ và đánh dấu trực tiếp trên biểu đồ.](../../../results/features/da01/figures/fraud_rate_by_frequency_1h.png)

*Hình 2. Fraud rate theo tần suất 1 giờ; nhóm N<100 được giữ và đánh dấu trực tiếp trên biểu đồ.*

![Hình 3. Fraud rate theo tần suất 24 giờ.](../../../results/features/da01/figures/fraud_rate_by_frequency_24h.png)

*Hình 3. Fraud rate theo tần suất 24 giờ.*

![Hình 4. Fraud rate theo tần suất 7 ngày; count bằng 0 không đồng nghĩa cold-start.](../../../results/features/da01/figures/fraud_rate_by_frequency_7d.png)

*Hình 4. Fraud rate theo tần suất 7 ngày; count bằng 0 không đồng nghĩa cold-start.*

## 5. Phân tích số tiền giao dịch

`amt`, `hist_amt_mean`, `hist_amt_std` và `amt_ratio` được so sánh ở bảng thống kê trên. Fraud median amount cao hơn non-fraud trong tập này, nhưng đây là mô tả đơn biến và amount phân bố lệch phải. `hist_amt_mean`/`hist_amt_std` mô tả hành vi trước anchor; nhóm thiếu lịch sử không bị gán bằng 0.

| Nhóm amount ratio | N | Fraud | Non-fraud | Fraud rate | Lift |
|---|---:|---:|---:|---:|---:|
| (-inf, 0.5] | 436,381 | 1,262 | 435,119 | 0.289% | 0.50× |
| (0.5, 1.0] | 260,671 | 163 | 260,508 | 0.063% | 0.11× |
| (1.0, 2.0] | 229,754 | 337 | 229,417 | 0.147% | 0.25× |
| (2.0, 5.0] | 89,777 | 1,106 | 88,671 | 1.232% | 2.14× |
| (5.0, 10.0] | 12,746 | 1,118 | 11,628 | 8.771% | 15.25× |
| (10.0, inf] | 7,047 | 1,926 | 5,121 | 27.331% | 47.51× |
| Missing | 964 | 56 | 908 | 5.809% | 10.10× |

Nhóm `amt_ratio > 10` có 7,047 mẫu, 1,926 fraud, rate 27.331% và lift 47.51×. Điều này mô tả amount hiện tại lớn hơn mười lần mean lịch sử theo contract; không phải ngưỡng phát hiện đã được kiểm định. Trong train hiện tại, toàn bộ 964 giao dịch thiếu ratio thuộc cold-start, gồm 56 fraud và 908 non-fraud. Không suy rộng rằng missing ratio luôn đồng nghĩa cold-start.

Biểu đồ histogram biểu diễn `P(amt_ratio | lớp)` và chuẩn hóa mật độ riêng theo fraud/non-fraud; bảng bin ở [`amount_ratio_fraud_rate.csv`](../../../results/features/da01/tables/amount_ratio_fraud_rate.csv) biểu diễn `P(Fraud | bin)`. Hai đại lượng dùng mẫu số khác nhau nên không thể thay thế cho nhau.

Panel A của biểu đồ `amt_ratio` dùng giới hạn P99 train = 7.4877. Phần >P99 bị lược khỏi panel A là 2,392/5,912 fraud (40.460%) và 7,972/1,030,464 non-fraud (0.774%). Panel B gồm toàn bộ giá trị hợp lệ qua phép biến đổi tự nhiên `log1p(x)`, giữ zero tại 0 và loại missing; legend ghi số hợp lệ và số missing trên tổng lớp. Mật độ chuẩn hóa riêng theo lớp và theo phần hiển thị của từng panel. Ratio không có đơn vị. Bảng và fraud rate theo bin không bị cắt. Chi tiết mọi feature/class nằm trong [`distribution_display_limits.csv`](../../../results/features/da01/tables/distribution_display_limits.csv).

![Hình 5. Panel A hiển thị đến P99; panel B hiển thị toàn bộ giá trị hợp lệ trên thang log1p, với zero giữ tại 0 và missing loại riêng.](../../../results/features/da01/figures/amount_ratio_distribution.png)

*Hình 5. Panel A hiển thị đến P99; panel B hiển thị toàn bộ giá trị hợp lệ trên thang log1p, với zero giữ tại 0 và missing loại riêng.*

## 6. Phân tích thời gian

Bảng theo giờ phân biệt fraud count với fraud rate. Giờ 22 có 53,596 giao dịch và 1,519 fraud, rate 2.834% (4.93×); giờ 23 có rate 2.810%. Giờ 6 có 33,984 mẫu nhưng 29 fraud, rate 0.085% (0.15×). Fraud count cao có thể đi cùng sample count cao; vì vậy rate và mẫu số được trình bày cạnh nhau. Không gán timezone hoặc nguyên nhân cho chênh lệch theo giờ.

| Giờ nguồn | Tổng N | Fraud count | Non-fraud count | Fraud rate | Lift |
| --- | --- | --- | --- | --- | --- |
| 0 | 34,034 | 519 | 33,515 | 1.525% | 2.65× |
| 1 | 34,392 | 532 | 33,860 | 1.547% | 2.69× |
| 2 | 34,054 | 502 | 33,552 | 1.474% | 2.56× |
| 3 | 34,219 | 484 | 33,735 | 1.414% | 2.46× |
| 4 | 33,570 | 38 | 33,532 | 0.113% | 0.20× |
| 5 | 33,749 | 48 | 33,701 | 0.142% | 0.25× |
| 6 | 33,984 | 29 | 33,955 | 0.085% | 0.15× |
| 7 | 33,753 | 42 | 33,711 | 0.124% | 0.22× |
| 8 | 33,841 | 44 | 33,797 | 0.130% | 0.23× |
| 9 | 33,572 | 39 | 33,533 | 0.116% | 0.20× |
| 10 | 33,799 | 31 | 33,768 | 0.092% | 0.16× |
| 11 | 33,671 | 29 | 33,642 | 0.086% | 0.15× |
| 12 | 52,043 | 54 | 51,989 | 0.104% | 0.18× |
| 13 | 52,314 | 64 | 52,250 | 0.122% | 0.21× |
| 14 | 51,856 | 75 | 51,781 | 0.145% | 0.25× |
| 15 | 52,343 | 63 | 52,280 | 0.120% | 0.21× |
| 16 | 52,602 | 65 | 52,537 | 0.124% | 0.21× |
| 17 | 52,337 | 63 | 52,274 | 0.120% | 0.21× |
| 18 | 52,885 | 56 | 52,829 | 0.106% | 0.18× |
| 19 | 52,666 | 57 | 52,609 | 0.108% | 0.19× |
| 20 | 52,122 | 50 | 52,072 | 0.096% | 0.17× |
| 21 | 52,350 | 59 | 52,291 | 0.113% | 0.20× |
| 22 | 53,596 | 1,519 | 52,077 | 2.834% | 4.93× |
| 23 | 53,588 | 1,506 | 52,082 | 2.810% | 4.88× |

Đủ 24 giờ nguồn và các mẫu số theo giờ được lưu tại [`hourly_fraud_rate.csv`](../../../results/features/da01/tables/hourly_fraud_rate.csv); thống kê `txn_recency` và `hour_deviation` theo lớp ở [`temporal_statistics.csv`](../../../results/features/da01/tables/temporal_statistics.csv).

`txn_recency` đo giây từ giao dịch cùng thẻ gần nhất theo source; `hour_deviation` là khoảng cách tròn theo giờ. Missing rate theo lớp nằm trong bảng 12 biến; median, percentiles và các thống kê còn lại trong [`temporal_statistics.csv`](../../../results/features/da01/tables/temporal_statistics.csv). Không diễn giải chênh lệch temporal như quan hệ nhân quả.

![Hình 6. Tỷ lệ fraud theo giờ nguồn; trên mỗi cột có tổng mẫu và fraud rate.](../../../results/features/da01/figures/fraud_rate_by_hour.png)

*Hình 6. Tỷ lệ fraud theo giờ nguồn; trên mỗi cột có tổng mẫu và fraud rate.*

![Hình 7. Số lượng giao dịch train theo giờ; nhãn trên cột ghi n.](../../../results/features/da01/figures/transaction_volume_by_hour.png)

*Hình 7. Số lượng giao dịch train theo giờ; không bao gồm nhóm Missing nếu nhóm rỗng.*

## 7. Phân tích tính mới của merchant và category

`P(Fraud | Novelty)` dùng tổng mẫu của nhóm novelty làm mẫu số; `P(Novelty | Fraud)` dùng tổng fraud làm mẫu số. Hai xác suất không thể thay thế cho nhau.

| Biến | Nhóm | N | Fraud | Non-fraud | P(Fraud \| nhóm) | Lift |
| --- | --- | --- | --- | --- | --- | --- |
| `is_new_merchant` | Familiar | 594,995 | 2,549 | 592,446 | 0.428% | 0.74× |
| `is_new_merchant` | New | 442,345 | 3,419 | 438,926 | 0.773% | 1.34× |
| `is_new_merchant` | Missing | 0 | 0 | 0 | — | — |
| `is_new_category` | Familiar | 1,024,347 | 5,598 | 1,018,749 | 0.546% | 0.95× |
| `is_new_category` | New | 12,993 | 370 | 12,623 | 2.848% | 4.95× |
| `is_new_category` | Missing | 0 | 0 | 0 | — | — |

| Novelty | Lớp | Số có novelty | Tổng lớp | P(Novelty \| lớp) |
| --- | --- | --- | --- | --- |
| `is_new_merchant` | Non-fraud | 438,926 | 1,031,372 | 42.557% |
| `is_new_merchant` | Fraud | 3,419 | 5,968 | 57.289% |
| `is_new_category` | Non-fraud | 12,623 | 1,031,372 | 1.224% |
| `is_new_category` | Fraud | 370 | 5,968 | 6.200% |

Các bộ đếm và mẫu số chi tiết có thể đối chiếu tại [`novelty_fraud_rate.csv`](../../../results/features/da01/tables/novelty_fraud_rate.csv) và [`novelty_distribution_by_class.csv`](../../../results/features/da01/tables/novelty_distribution_by_class.csv).

Merchant mới có 442,345 mẫu, 3,419 fraud và P(Fraud | merchant mới) = 0.773%; merchant quen thuộc có rate 0.428%. Trong fraud class, 3,419/5,968 giao dịch có merchant mới (57.289%). Category mới có 12,993 mẫu với rate 2.848%, so với 0.546% ở category quen thuộc; 370/5,968 fraud có category mới (6.200%).

Novelty có thể phát sinh do thẻ chưa tích lũy lịch sử hoặc do merchant/category thay đổi trong khi đã có lịch sử. Phân loại “new” trong feature không tự phân biệt hai cơ chế; phần cold-start bên dưới đối chiếu chúng theo timestamp.

![Hình 8. P(Fraud | novelty) theo merchant/category, có cỡ mẫu và fraud rate.](../../../results/features/da01/figures/fraud_rate_by_novelty.png)

*Hình 8. P(Fraud | novelty) theo merchant/category, có cỡ mẫu và fraud rate.*

![Hình 9. P(Novelty | lớp), với số novelty và tổng số mẫu theo lớp.](../../../results/features/da01/figures/novelty_distribution_by_class.png)

*Hình 9. P(Novelty | lớp), với số novelty và tổng số mẫu theo lớp.*

## 8. Phân tích cold-start theo timestamp

Định nghĩa cold-start là giao dịch tại timestamp sớm nhất quan sát được của thẻ trong tập dữ liệu đã chuẩn hóa. Tính trạng thái từ các cột ID/thẻ/timestamp, manifest và không đọc nhãn holdout; chỉ gắn nhãn train để thống kê fraud. Cách xác định không dựa trên `txn_count_7d == 0` và không coi missing `amt_ratio` là cold-start. Các bảng Sprint 2 đã lưu không có run manifest riêng, vì vậy không được dùng làm nguồn chính. DA-01 tính lại số liệu trực tiếp từ timestamp/card ID toàn corpus, manifest và nhãn train; bảng Sprint 2 chỉ là đối chiếu nhất quán thứ cấp, với checksum được ghi trong metadata.

| Trạng thái | N | Fraud | Non-fraud | Fraud rate | Lift |
| --- | --- | --- | --- | --- | --- |
| Cold-start | 964 | 56 | 908 | 5.809% | 10.10× |
| Có lịch sử trước đó | 1,036,376 | 5,912 | 1,030,464 | 0.570% | 0.99× |

Trong cold-start, 56/964 mẫu là fraud (rate 5.809%, lift 10.10×); nhóm có lịch sử trước đó có rate 0.570%. Đây là nhóm nhỏ trong dữ liệu mô phỏng, nên chênh lệch không phải ước lượng hiệu suất mô hình.

| Behavioral feature | Cold missing | Cold rate | Có lịch sử missing | Có lịch sử rate |
|---|---:|---:|---:|---:|
| `txn_count_1h` | 0 | 0.000% | 0 | 0.000% |
| `txn_count_24h` | 0 | 0.000% | 0 | 0.000% |
| `txn_count_7d` | 0 | 0.000% | 0 | 0.000% |
| `hist_amt_mean` | 964 | 100.000% | 0 | 0.000% |
| `hist_amt_std` | 964 | 100.000% | 0 | 0.000% |
| `amt_ratio` | 964 | 100.000% | 0 | 0.000% |
| `txn_recency` | 964 | 100.000% | 0 | 0.000% |
| `is_new_merchant` | 0 | 0.000% | 0 | 0.000% |
| `is_new_category` | 0 | 0.000% | 0 | 0.000% |
| `hour_deviation` | 964 | 100.000% | 0 | 0.000% |

| Novelty | Cold new | Cold valid | Cold rate | History new | History valid | History rate |
|---|---:|---:|---:|---:|---:|---:|
| `is_new_merchant` | 964 | 964 | 100.000% | 441,381 | 1,036,376 | 42.589% |
| `is_new_category` | 964 | 964 | 100.000% | 12,029 | 1,036,376 | 1.161% |

Trong các giao dịch cold-start của train, merchant/category hợp lệ đều có giá trị novelty bằng 1; các trường historical mean/std, ratio, recency và hour deviation không xác định. Ngược lại, giao dịch có count 7d bằng 0 vẫn có thể có lịch sử cũ. Chi tiết đầy đủ nằm trong [`cold_start_summary.csv`](../../../results/features/da01/tables/cold_start_summary.csv), [`cold_start_feature_missing.csv`](../../../results/features/da01/tables/cold_start_feature_missing.csv), và [`cold_start_novelty.csv`](../../../results/features/da01/tables/cold_start_novelty.csv).

## 9. Tổng hợp phát hiện và liên hệ Feature Ablation

| Pattern | N | Fraud | Rate | Lift | Nhóm | Diễn giải | Giới hạn |
|---|---:|---:|---:|---:|---|---|---|
| 1h frequency: 3–5 giao dịch trước anchor | 3,247 | 319 | 9.824% | 17.08× | Frequency | Rate trong nhóm cao hơn baseline train. | Nhóm nhỏ hơn toàn bộ train; mô tả không chứng minh nguyên nhân. |
| 24h frequency: 11–20 giao dịch trước anchor | 41,724 | 75 | 0.180% | 0.31× | Frequency | Rate thấp hơn baseline; tần suất cao không mặc định đồng nghĩa fraud. | Nhóm có ít fraud; xem cả số đếm và cửa sổ khác. |
| 7d frequency: không có giao dịch trong 7 ngày | 1,209 | 58 | 4.797% | 8.34× | Frequency | Rate tăng nhưng đây không phải định nghĩa cold-start. | Nhóm có thể gồm thẻ có lịch sử xa hơn 7 ngày. |
| 7d frequency: trên 60 giao dịch | 28,308 | 20 | 0.071% | 0.12× | Frequency | Rate thấp hơn baseline trên nhóm hoạt động dày. | Liên hệ trên train không xác lập quan hệ nhân quả. |
| amt_ratio > 10 | 7,047 | 1,926 | 27.331% | 47.51× | Amount | Số tiền hiện tại vượt mười lần trung bình lịch sử được định nghĩa trong feature contract. | Tỷ lệ dựa trên mean lịch sử; nhóm không đo lường hiệu suất dự báo. |
| amt_ratio thiếu | 964 | 56 | 5.809% | 10.10× | Amount | Lịch sử chưa xác định có liên hệ với nhóm rate cao. | Thiếu ratio không đồng nghĩa cold-start; giá trị không được điền. |
| Giờ nguồn 22 | 53,596 | 1,519 | 2.834% | 4.93× | Temporal baseline | Giờ này có fraud count lớn nhất và rate thuộc nhóm cao. | Không có timezone; không suy luận hành vi thực tế. |
| Merchant mới | 442,345 | 3,419 | 0.773% | 1.34× | Novelty | P(Fraud \| merchant mới) cao hơn baseline. | Merchant mới có thể phản ánh lịch sử thẻ ngắn hoặc đổi hành vi. |
| Category mới | 12,993 | 370 | 2.848% | 4.95× | Novelty | P(Fraud \| category mới) cao hơn baseline. | Nhóm nhỏ hơn familiar; novelty không phải bằng chứng gian lận. |
| Cold-start: giao dịch đầu tiên theo timestamp của thẻ | 964 | 56 | 5.809% | 10.10× | Cold-start | Tỷ lệ novelty merchant/category trong cold-start là 100%; fraud rate của nhóm có lịch sử là 0.570%. | Sự kiện sớm nhất phụ thuộc phạm vi dữ liệu; nhóm nhỏ trên dữ liệu mô phỏng. |

Máy đọc bảng gốc của phát hiện tổng hợp nằm tại [`key_findings.csv`](../../../results/features/da01/tables/key_findings.csv).

Theo [`configs/models/lightgbm_optimization.yaml`](../../../configs/models/lightgbm_optimization.yaml), FA0 là baseline; FA1 thêm nhóm frequency (`txn_count_1h`, `txn_count_24h`, `txn_count_7d`); FA2 thêm amount (`hist_amt_mean`, `hist_amt_std`, `amt_ratio`); FA3 thêm temporal (`txn_recency`, `hour_deviation`); FA4 thêm novelty (`is_new_merchant`, `is_new_category`); FA5 thêm cả bốn nhóm. `amt`/`hour` thuộc baseline inputs. DA-01 không tạo kết quả FA0–FA5, không đo feature importance và không lựa chọn feature; bảng EDA chỉ hỗ trợ câu hỏi cần kiểm tra theo protocol ablation đã định trước.

## 10. Hình và phụ lục

Chín biểu đồ chính được nhúng ở các mục liên quan. Năm biểu đồ hỗ trợ:

- [frequency_distribution_by_class.png](../../../results/features/da01/figures/frequency_distribution_by_class.png)
- [amount_distribution_by_class.png](../../../results/features/da01/figures/amount_distribution_by_class.png)
- [historical_amount_distribution.png](../../../results/features/da01/figures/historical_amount_distribution.png)
- [recency_distribution_by_class.png](../../../results/features/da01/figures/recency_distribution_by_class.png)
- [hour_deviation_distribution_by_class.png](../../../results/features/da01/figures/hour_deviation_distribution_by_class.png)

Tất cả 14 PNG đã được kiểm tra ở 300 DPI. Fraud rate charts ghi n và rate; hourly volume ghi n; novelty conditional chart ghi số novelty / tổng lớp. Bảng giữ toàn bộ dữ liệu, còn P99 chỉ áp dụng trực quan hóa. Các cột có `Missing` và nhóm nhỏ không bị xóa khỏi bảng hoặc rate charts.

## 11. Giới hạn nghiên cứu

Sparkov là dữ liệu mô phỏng; kết quả không suy rộng mặc định sang ngân hàng thực. Timestamps không có timezone, currency không xác định. Các so sánh train không điều chỉnh theo thời gian, thẻ hoặc yếu tố khác, không chứng minh nhân quả, khả năng tổng quát hoặc cải thiện PR-AUC/recall. Rate của nhóm nhỏ có bất định lớn; không có khoảng tin cậy hoặc kiểm định giả thuyết trong DA-01. Cold-start là trạng thái first-observed trong corpus và phụ thuộc phạm vi dữ liệu lịch sử có sẵn. Mô hình và dự đoán cho phân tích performance theo cold-start chưa thuộc phạm vi này.

## 12. Kiểm thử, phạm vi nhãn và khả năng tái lập

`DA01_DEVELOPMENT_TEST_GATE: PASS` khi targeted tests, các kiểm tra data/feature contracts liên quan đạt; `FULL_SUITE_STATUS: NOT_VERIFIED`. Không chạy node `tests/test_data_integration.py::test_full_pipeline_artifacts_preserve_rows_time_contract_and_hashes`: mục tiêu của node là kiểm tra dữ liệu Sparkov đã chuẩn hóa, raw-file hashes, split IDs/chronology/schema và manifest; node đọc `data/processed/transactions.parquet` không chiếu cột nên truy cập nhãn test thật. Đây là kiểm thử integration tổng quát, không phải điều kiện DA-01 để tính train-only EDA; không xóa hay sửa bài test. Không có branch-protection/CI acceptance rule được xác minh tại thời điểm báo cáo.

Kết quả các kiểm tra an toàn cuối cùng được ghi trong metadata bàn giao. `optuna` không được import bởi DA-01; nó thuộc dependency/test surface của các thí nghiệm mô hình và `requirements.txt`, không phải dependency trực tiếp để tạo bảng/biểu đồ DA-01. Python hiện tại và các phiên bản thư viện nằm trong [../../../results/features/da01/metadata.json](../../../results/features/da01/metadata.json). `requirements-lock-py313-windows.txt` dành cho Windows/Python 3.13, còn môi trường kiểm chứng DA-01 là Python 3.14.4 nên đó không phải lock đã xác minh cho môi trường hiện tại. Khả năng tái lập trên máy/OS khác chưa được chạy kiểm chứng.

Từ repository root, cài project dependencies phù hợp với hệ điều hành/Python và dùng đường dẫn đầu ra mới:

```powershell
python -m venv .venv-da01
.\.venv-da01\Scripts\python.exe -m pip install -r requirements.txt
.\.venv-da01\Scripts\python.exe -m src.features.behavioral_mining `
  --output-dir results/features/da01_reproduction `
  --report-path docs/trung/final_research/DA01_REPRODUCTION.md
```

CLI kiểm tra checksum, hash split, schema và join coverage, rồi từ chối ghi đè output/report đã tồn tại hoặc ghi vào `data/`. Python module cần giữ sẵn normalized/split/behavioral artifacts đã xác minh. Xem input/source SHA-256, output hashes, base commit, dirty status, feature order, binning và missing policy trong [../../../results/features/da01/metadata.json](../../../results/features/da01/metadata.json).

## Kết luận

DA-01 cung cấp mô tả có thể truy xuất từ CSV cho frequency, amount, temporal, novelty và cold-start trên train. Các kết quả chỉ định hướng câu hỏi nghiên cứu; giá trị dự báo và đóng góp từng nhóm cần được đo trong ablation/validation theo kế hoạch, không dựa vào test.
