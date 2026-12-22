# Khai phá hành vi khách hàng và phát hiện gian lận giao dịch tài chính bằng LightGBM trên dữ liệu mất cân bằng

## Tóm tắt

Nghiên cứu tổng hợp bốn phân tích hành vi giao dịch trên dữ liệu Sparkov mô phỏng: khám phá dữ liệu DA-01, ablation nhóm đặc trưng FA-01, so sánh cửa sổ thời gian TW-01 và diễn giải importance DA-02. Trên tuning, cấu hình FA5 gồm baseline và cả 10 đặc trưng hành vi đạt average precision (AP) 0,887639 so với 0,810469 của baseline FA0; trong các nhóm đơn, Frequency đạt AP cao nhất. Trong TW-01, baseline kết hợp cả ba cửa sổ đạt AP tuning 0,876555, còn cửa sổ đơn 1 giờ đạt 0,867985. Các so sánh này là kết quả của một protocol phát triển, chưa chứng minh quan hệ nhân quả, ý nghĩa thống kê hoặc khả năng áp dụng trực tiếp cho giao dịch thực.

## 1. Cơ sở lý thuyết và mục tiêu

Khai phá hành vi khách hàng trong giao dịch tài chính sử dụng chuỗi giao dịch trước đó để mô tả bối cảnh của giao dịch hiện tại: mức chi tiêu thông thường, nhịp giao dịch, thời điểm và các đối tượng đã gặp. Một giao dịch có thể bất thường so với lịch sử của chính thẻ dù giá trị hiện tại của nó không bất thường đối với toàn bộ khách hàng. Ngược lại, sự khác biệt hành vi không tự xác nhận gian lận.

Chỉ sử dụng thông tin của giao dịch hiện tại làm mất bối cảnh lịch sử. Việc tổng hợp giao dịch theo khoảng thời gian đưa một phần lịch sử vào các đặc trưng có kích thước cố định. Whitrow và cộng sự nghiên cứu tổng hợp giao dịch cho phân loại gian lận và cho thấy hiệu quả phụ thuộc hoàn cảnh và độ dài cửa sổ [1]. Bahnsen và cộng sự nghiên cứu thiết kế đặc trưng, bao gồm tổng hợp giao dịch và đặc trưng thời gian tuần hoàn [2]. Hai nguồn này hỗ trợ hướng tiếp cận tổng quát; không xác nhận trực tiếp kết quả Sparkov trong báo cáo.

Mục tiêu của phạm vi nghiên cứu này là mô tả hành vi trên tập huấn luyện (train), đánh giá các nhóm đặc trưng và cửa sổ trên các tập phát triển, rồi đối chiếu với cách tổ hợp cây LightGBM sử dụng đặc trưng. Các số liệu dưới đây trích từ bốn báo cáo nội bộ ghim commit [3]–[6], không phải kết quả chạy lại.

## 2. Dữ liệu và phân tích khám phá hành vi

DA-01 dùng train của Sparkov: 1.037.340 giao dịch, gồm 5.968 fraud và 1.031.372 non-fraud; tỷ lệ fraud cơ sở là 0,5753% [3]. Dữ liệu mất cân bằng làm cho việc báo cáo mẫu số và số fraud quan trọng khi diễn giải tỷ lệ. Giờ giao dịch là giờ nguồn không kèm múi giờ; đơn vị tiền không được xác định trong schema.

**Bảng 1. Các lát cắt mô tả trên train DA-01.** Nguồn: [3]; fraud rate là fraud chia tổng giao dịch của từng nhóm.

| Nhóm | Lát cắt | Tổng N | Fraud | Fraud rate |
| --- | --- | ---: | ---: | ---: |
| Frequency | 3–5 giao dịch trước anchor trong 1 giờ | 3.247 | 319 | 9,824% |
| Frequency | 11–20 giao dịch trong 24 giờ | 41.724 | 75 | 0,180% |
| Frequency | Không có giao dịch trong 7 ngày | 1.209 | 58 | 4,797% |
| Frequency | Trên 60 giao dịch trong 7 ngày | 28.308 | 20 | 0,071% |
| Amount | `amt_ratio > 10` | 7.047 | 1.926 | 27,331% |
| Temporal | Giao dịch tại giờ nguồn 22 | 53.596 | 1.519 | 2,834% |
| Novelty | Merchant mới | 442.345 | 3.419 | 0,773% |
| Novelty | Category mới | 12.993 | 370 | 2,848% |

Tần suất không có quan hệ đơn điệu với fraud rate trong mọi cửa sổ; chẳng hạn nhóm 1 giờ từ 3–5 giao dịch và nhóm 7 ngày trên 60 giao dịch có tỷ lệ rất khác nhau. Nhóm 1 giờ trên 5 giao dịch chỉ có 12 mẫu, một fraud, nên không đủ để đưa ra kết luận ổn định [3]. Count bằng 0 trong 7 ngày không loại trừ lịch sử cũ hơn 7 ngày.

Trong DA-01, trung vị (median) `amt_ratio` của fraud/non-fraud lần lượt là 5,164/0,662; median `txn_recency` là 4.789,5/16.464 giây và median `hour_deviation` là 5,356/4,743 giờ. Trong tập train cụ thể, cả 964 giao dịch thiếu ratio là cold-start (chưa có lịch sử), gồm 56 fraud và 908 non-fraud; không suy rộng rằng ratio thiếu luôn đồng nghĩa cold-start. Merchant mới xuất hiện trong 3.419/5.968 fraud, trong khi category mới xuất hiện trong 370/5.968 fraud [3]. Các tỷ lệ trong bảng là mối liên hệ mô tả (association) theo lát cắt, không chứng minh nguyên nhân hay hiệu suất dự báo.

![Fraud rate theo tần suất 1 giờ](https://github.com/trinhketoan09102006-boop/financial-fraud-detection/raw/c6be9cb0c80a361ebd0b17c1009252c05ff7e535/results/features/da01/figures/fraud_rate_by_frequency_1h.png)

*Hình 1. Fraud rate theo nhóm tần suất 1 giờ trên train. Nguồn: DA-01 [3]; nhóm mẫu nhỏ được đánh dấu trong hình.*

## 3. Xây dựng mười đặc trưng hành vi

Với giao dịch đang xét (anchor) tại thời điểm `t`, đặt `H(t)` là các giao dịch cùng thẻ có dấu thời gian (timestamp) nhỏ hơn `t`; `a` là số tiền (amount) hiện tại. Các đặc trưng và cách tính trong Bảng 2 được đối chiếu với từ điển đặc trưng và implementation [7]. Vai trò phát hiện là giả thuyết diễn giải, không phải bằng chứng nhân quả.

**Bảng 2. Định nghĩa behavioral features.** Nguồn: contract và implementation [7].

| Feature | Nhóm | Cách tính và ý nghĩa | Vai trò giả định |
| --- | --- | --- | --- |
| `txn_count_1h` | Frequency | Số giao dịch trong `H(t)` thuộc `[t−1h,t)` | Nhận diện nhịp giao dịch ngắn |
| `txn_count_24h` | Frequency | Số giao dịch thuộc `[t−24h,t)` | Mô tả hoạt động trong một ngày trôi qua |
| `txn_count_7d` | Frequency | Số giao dịch thuộc `[t−7d,t)` | Mô tả nhịp giao dịch trong bảy ngày |
| `hist_amt_mean` | Amount | Trung bình amount của toàn bộ `H(t)` | Mô tả mức chi tiêu đã quan sát |
| `hist_amt_std` | Amount | Độ lệch chuẩn tổng thể amount của `H(t)`, `ddof=0` | Mô tả biến động chi tiêu |
| `amt_ratio` | Amount | `a / hist_amt_mean` khi mean hữu hạn và khác 0 | So sánh amount hiện tại với lịch sử |
| `txn_recency` | Temporal | Số giây từ giao dịch gần nhất trong `H(t)` | Mô tả khoảng cách giữa các giao dịch |
| `hour_deviation` | Temporal | Khoảng cách tròn ngắn nhất giữa giờ hiện tại và trung bình tròn giờ trong `H(t)`, từ 0 đến 12 giờ | Mô tả độ lệch so với giờ thường gặp |
| `is_new_merchant` | Novelty | 1 nếu merchant hiện tại hợp lệ chưa xuất hiện trong `H(t)`, ngược lại 0 | Đánh dấu merchant chưa gặp |
| `is_new_category` | Novelty | 1 nếu category hiện tại hợp lệ chưa xuất hiện trong `H(t)`, ngược lại 0 | Đánh dấu category chưa gặp |

Các cửa sổ đóng ở biên dưới và mở tại anchor. Giao dịch cùng thẻ có timestamp bằng nhau dùng cùng trạng thái trước nhóm, không trở thành lịch sử của nhau; nhãn không tham gia tính feature. Lịch sử được phép nối qua ranh giới split khi thời điểm thực sự trước anchor [7]. Cold-start có count bằng 0; mean, std, ratio, recency và hour deviation không xác định được giữ thiếu. Ratio cũng thiếu khi mean lịch sử bằng 0; hour deviation thiếu khi trung bình tròn không ổn định. Với novelty, giá trị hiện tại hợp lệ trên thẻ mới cho 1; contract cho phép giá trị thiếu ở trường hợp robustness, còn production kiểm tra và từ chối merchant/category null. Imputation của model được fit trên train, không fit bằng validation/test [7]. Temporal split và trạng thái chỉ chứa quá khứ hỗ trợ tránh leakage; chúng không thay thế việc kiểm thử mọi điều kiện triển khai trực tuyến.

## 4. Feature ablation FA-01

FA-01 so sánh bộ đặc trưng cơ sở (baseline) gồm bảy biến số: `amt`, `hour`, `day_of_week`, `month`, `is_weekend`, `age_at_transaction`, `merchant_distance_km`; và hai biến phân loại: `merchant`, `category`. FA0 dùng baseline; FA1 thêm Frequency; FA2 thêm Amount; FA3 thêm Temporal; FA4 thêm Novelty; FA5 thêm cả bốn nhóm [4]. TW0 dùng cùng chín feature cơ sở này [5]. Đây là thiết kế thêm từng nhóm, không phải loại từng nhóm khỏi model đầy đủ.

Tập fit dùng để huấn luyện gồm 829.872 giao dịch/4.797 fraud; tập tuning dùng để điều chỉnh gồm 207.468/1.171; tập development holdout dùng đánh giá phát triển gồm 259.335/1.538. Mốc phân chia fit/tuning là `2019-12-10T17:40:35`. Development split hash là `231fa081d3e64218044c5993b8469cdb329e7905ffed6878f9435b9ac155b4d6`, khác original split hash ghi tại Mục 8 [4], [5]. Holdout là tập validation đã dùng trong Sprint 2, không phải final test độc lập. LightGBM dùng seed 42, tham số cố định và không lấy mẫu lại; ngưỡng (threshold) được chọn trên tuning với tỷ lệ dương tính giả (FPR) mục tiêu 1%. Chỉ dùng tuning AP để xếp hạng lựa chọn; holdout dùng mô tả.

Average precision (AP) được chọn làm metric chính vì nó tóm tắt quan hệ precision–recall theo thứ hạng trên nhiều ngưỡng và tập trung vào lớp fraud hiếm. Accuracy đo tỷ lệ dự đoán đúng chung, có thể cao khi phần lớn giao dịch là non-fraud dù phát hiện fraud kém. Precision, recall, F1 và FPR tại một threshold mô tả điểm vận hành cụ thể và vẫn cần được xem cùng AP. AP ở đây dùng `average_precision_score`, không phải diện tích PR theo quy tắc hình thang [4].

**Bảng 3. AP và delta tuyệt đối so với FA0 trên cùng tập.** Nguồn: FA-01 [4].

| ID | Nhóm thêm vào baseline | Tuning AP | Δ tuning | Development holdout AP | Δ holdout |
| --- | --- | ---: | ---: | ---: | ---: |
| FA0 | Không | 0,810469 | 0 | 0,836983 | 0 |
| FA1 | Frequency | 0,876555 | +0,066086 | 0,885302 | +0,048319 |
| FA2 | Amount | 0,842458 | +0,031990 | 0,813912 | −0,023071 |
| FA3 | Temporal | 0,867227 | +0,056758 | 0,873949 | +0,036966 |
| FA4 | Novelty | 0,871749 | +0,061280 | 0,883542 | +0,046560 |
| FA5 | Cả bốn nhóm | 0,887639 | +0,077170 | 0,894938 | +0,057955 |

Các delta được tính từ AP có độ chính xác đầy đủ rồi làm tròn độc lập; do đó chữ số cuối có thể khác khi lấy hiệu các AP đã làm tròn hiển thị trong bảng.

Thứ tự tuning là FA5 > FA1 > FA4 > FA3 > FA2 > FA0. Frequency là nhóm đơn nổi bật theo AP trong protocol này. FA2 tăng 3,199 điểm phần trăm trên tuning nhưng giảm 2,307 điểm phần trăm trên holdout so với FA0. Sự khác biệt cho thấy chưa có bằng chứng ổn định qua hai tập; sự trùng thông tin với amount baseline, dịch chuyển theo thời gian hoặc tương tác chỉ là giả thuyết, chưa xác định nguyên nhân. Không chọn lại đặc trưng hay threshold dựa trên holdout và không cộng delta của các nhóm đơn để suy ra FA5.

![AP tuning theo nhóm feature](https://github.com/trinhketoan09102006-boop/financial-fraud-detection/raw/f071e18ddb6c79b90934dd9f1ed75452e48cdba1/results/features/fa01/figures/ap_comparison_tuning.png)

*Hình 2. AP tuning của FA0–FA5. Nguồn: FA-01 [4].*

## 5. Phân tích cửa sổ thời gian TW-01

TW0 là baseline; TW1 là baseline cộng count 1 giờ; TW2 cộng count 24 giờ; TW3 cộng count 7 ngày; TW4 cộng cả ba count. TW0 tái sử dụng FA0 và TW4 tái sử dụng FA1, vì vậy hai cặp không phải các lần lặp độc lập [5]. Protocol fit/tuning/holdout và threshold tuning giống FA-01.

**Bảng 4. AP và delta tuyệt đối so với TW0 trên cùng tập.** Nguồn: TW-01 [5].

| ID | Feature bổ sung | Tuning AP | Δ tuning | Holdout AP | Δ holdout |
| --- | --- | ---: | ---: | ---: | ---: |
| TW0 | Không | 0,810469 | 0 | 0,836983 | 0 |
| TW1 | Count 1h | 0,867985 | +0,057516 | 0,881148 | +0,044166 |
| TW2 | Count 24h | 0,853967 | +0,043499 | 0,856616 | +0,019634 |
| TW3 | Count 7d | 0,856620 | +0,046151 | 0,874324 | +0,037342 |
| TW4 | Count 1h, 24h, 7d | 0,876555 | +0,066086 | 0,885302 | +0,048319 |

Các delta trong bảng cũng được tính từ giá trị đầy đủ và làm tròn độc lập, theo nguồn TW-01 [5].

Tuning xếp TW4 > TW1 > TW3 > TW2 > TW0; thứ tự holdout mô tả giống vậy. TW1 là cửa sổ đơn có tuning AP cao nhất. TW4 cao hơn TW1 0,008571 AP tuning và 0,004154 AP holdout. Đây là so sánh cấu hình, không chứng minh synergy hay ý nghĩa thống kê.

**Bảng 5. Trade-off TW1 và TW4 trên development holdout tại threshold riêng đã khóa từ tuning.** Nguồn: TW-01 [5].

| ID | AP | Precision | Recall | F1 | FPR | TP | FP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| TW1 | 0,881148 | 0,400717 | 0,944733 | 0,562742 | 0,008429 | 1.453 | 2.173 |
| TW4 | 0,885302 | 0,357702 | 0,951235 | 0,519900 | 0,010190 | 1.463 | 2.627 |

TW4 phát hiện thêm 10 fraud và tạo thêm 454 false positives so với TW1. TW1 có precision, F1 tốt hơn và FPR thấp hơn ở các threshold đã khóa; AP là chỉ số toàn ngưỡng, khác với các chỉ số tại threshold. Các số holdout được mô tả, không dùng để chọn lại feature hoặc threshold.

![So sánh AP các cửa sổ](https://github.com/trinhketoan09102006-boop/financial-fraud-detection/raw/8680bb62d06504652ea6df3497fe96a2565a2c6c/results/features/tw01/figures/tw_ap_tuning.png)

*Hình 3. AP tuning của các cấu hình cửa sổ. Nguồn: TW-01 [5].*

## 6. Feature importance và diễn giải DA-02

DA-02 dùng bảng mức độ quan trọng đặc trưng (feature importance) đã có của bốn model: M1 baseline không tăng mẫu (oversampling); M2 baseline và behavioral không oversampling; M3 baseline có oversampling; M4 baseline và behavioral có oversampling. Gain là tổng gain tại các nút chia dùng feature; Split là số lần feature được dùng để chia trong toàn bộ tổ hợp cây đã huấn luyện. Mỗi đại lượng được chia cho tổng của chính model để thu tỷ trọng (share); raw Gain không được so sánh trực tiếp giữa các model. Các cột mã hóa one-hot đã được cộng về feature nguồn [6].

**Bảng 6. Normalized Gain share và Split share theo nhóm, đơn vị %.** Nguồn: DA-02 [6]; tổng nhóm và trung bình mỗi feature trả lời các câu hỏi khác nhau.

| Model | Baseline Gain / Split | Frequency | Amount | Temporal | Novelty |
| --- | ---: | ---: | ---: | ---: | ---: |
| M2 | 86,70 / 60,29 | 2,42 / 14,64 | 6,22 / 13,93 | 4,62 / 11,00 | 0,04 / 0,14 |
| M4 | 92,87 / 71,86 | 2,84 / 11,29 | 2,06 / 6,50 | 2,22 / 10,36 | 0,00 / 0,00 |

Baseline chiếm phần lớn Gain trong M2/M4. M1 có `category`, `amt`, `hour` lần lượt chiếm 38,65%, 31,14%, 19,14% Gain; M3 tương ứng 17,67%, 72,26%, 8,24%. Oversampling đi cùng thay đổi phân bổ trong cấu hình khảo sát. M3−M1 có delta ở cấp nhóm bằng 0 vì cả hai chỉ chứa nhóm baseline; importance của từng feature vẫn khác nhau. Tương tự, M4 so với M2 có baseline Gain share cao hơn khoảng 6,17 điểm phần trăm [6].

Trong M4, count 1h/24h/7d có Gain share lần lượt 0,52%/1,13%/1,19% và Split share 1,64%/4,21%/5,43% [6]. Điều này không chứng minh đóng góp độc lập của từng cửa sổ vào AP của TW-01. Novelty có Gain và Split bằng 0 trong M4 nhưng FA4 đạt tuning AP 0,871749 trong một cấu hình khác; importance thấp hay bằng 0 trong một model không chứng minh feature vô dụng trong mọi cấu hình.

![Importance theo nhóm](https://github.com/trinhketoan09102006-boop/financial-fraud-detection/raw/492a6415bb5fd1d1b97306449b6185d5ed498886/results/features/da02/figures/behavioral_group_importance.png)

*Hình 4. Gain và Split chuẩn hóa theo model và nhóm. Nguồn: DA-02 [6].*

## 7. Thảo luận tổng hợp

DA-01 cho thấy lịch sử làm lộ các lát cắt có phân bố fraud khác nhau, chẳng hạn tần suất 1 giờ và tỷ lệ amount so với lịch sử. FA-01 cung cấp bằng chứng dự báo trong protocol cụ thể: Frequency là nhóm đơn có tuning AP cao nhất, còn tổ hợp tất cả nhóm cao hơn baseline. TW-01 cho thấy cửa sổ 1 giờ đơn và tổ hợp ba cửa sổ đều cải thiện AP so với baseline; tổ hợp có thể bổ sung thông tin nhưng sự chênh lệch không xác lập synergy. Amount có kết quả trái chiều giữa tuning và holdout. Novelty có association ở DA-01 và kết quả FA4 dương, dù hai feature novelty không được dùng trong các split của M4.

Ba góc nhìn đo các đại lượng khác nhau: phân tích khám phá dữ liệu (EDA) mô tả quan hệ trong dữ liệu; tree importance mô tả mức sử dụng feature trong tổ hợp cây đã huấn luyện; ablation AP so sánh hiệu suất các cấu hình. Không thể coi một trong ba đại lượng là nguyên nhân hay đóng góp độc lập của feature. DA-01 dùng original train bao gồm tuning subset nên không phải bằng chứng độc lập với tuning FA/TW [4], [5].

## 8. Giới hạn và trạng thái bằng chứng

- Sparkov là dữ liệu mô phỏng và có mất cân bằng lớp; khả năng khái quát sang dữ liệu giao dịch thực chưa được xác minh.
- Một temporal development split, không có kiểm định significance riêng hoặc các lần lặp độc lập cho FA/TW. FPR target áp dụng khi chọn threshold trên tuning; FPR holdout có thể khác.
- EDA không phải causal inference; tree importance không đo đóng góp độc lập và có thể phụ thuộc feature set, sampling và tương tác. Permutation importance chưa thực hiện.
- Identity của model trong các nguồn FA/TW/DA-02 được đối chiếu ở mức metadata; binary model chưa được xác minh. Nguồn DA-02 được tạo trong quy trình có test evaluation, nhưng phân tích DA-02 chỉ đọc importance và metadata, không đọc nhãn locked test [6].
- Các integration tests truy cập nhãn test thật chưa được thực thi trong DA-01; full pytest riêng cho DA-02 chưa chạy [3], [6]. Đây là hạng mục chưa xác minh, không phải lỗi đã chứng minh.
- Bốn nguồn được ghim theo commit tại các branch nghiên cứu riêng; ở lần kiểm tra worktree báo cáo, chưa xác nhận chúng được tích hợp vào main. Liên kết ảnh tới commit GitHub phụ thuộc object/ref còn được lưu giữ. DA-02 đã lưu snapshot các bảng liên quan, nhưng không thay thế chính sách lưu giữ nguồn lâu dài.
- Original split hash được ghi nhận là `aabb7d14153b48bc353dc84d25b624cce1b74f321edb74edfc6138ba08faf5b8`. Báo cáo này không chạy lại pipeline, không huấn luyện lại và không truy cập locked test labels.

## 9. Kết luận

Behavioral mining bổ sung bối cảnh về nhịp giao dịch, số tiền so với lịch sử, thời điểm và đối tượng mới. Frequency là nhóm đơn nổi bật theo tuning ablation; count 1 giờ là cửa sổ đơn tốt nhất và tổ hợp 1 giờ, 24 giờ, 7 ngày đạt AP cao nhất trong các cấu hình TW đã xét. Importance bổ sung góc nhìn về cách model dùng feature, nhưng cần đọc cùng EDA và ablation. Kết luận chỉ áp dụng cho dữ liệu mô phỏng và protocol được báo cáo; cần bằng chứng trên dữ liệu thực và quy trình đánh giá độc lập trước khi áp dụng.

## 10. Tài liệu tham khảo

[1] C. Whitrow, D. J. Hand, P. Juszczak, D. Weston và N. M. Adams, “Transaction aggregation as a strategy for credit card fraud detection,” *Data Mining and Knowledge Discovery*, vol. 18, pp. 30–55, 2009, [doi:10.1007/s10618-008-0116-z](https://doi.org/10.1007/s10618-008-0116-z).

[2] A. Correa Bahnsen, D. Aouada, A. Stojanovic và B. Ottersten, “Feature engineering strategies for credit card fraud detection,” *Expert Systems with Applications*, vol. 51, pp. 134–142, 2016, [doi:10.1016/j.eswa.2015.12.030](https://doi.org/10.1016/j.eswa.2015.12.030).

[3] Trung, [DA-01: Behavioral Data Analysis](https://github.com/trinhketoan09102006-boop/financial-fraud-detection/blob/c6be9cb0c80a361ebd0b17c1009252c05ff7e535/docs/trung/final_research/DA01_BEHAVIORAL_DATA_ANALYSIS_REPORT.md), commit `c6be9cb0c80a361ebd0b17c1009252c05ff7e535`.

[4] Trung, [FA-01: Feature Ablation Analysis](https://github.com/trinhketoan09102006-boop/financial-fraud-detection/blob/f071e18ddb6c79b90934dd9f1ed75452e48cdba1/docs/trung/final_research/FA01_FEATURE_ABLATION_ANALYSIS_REPORT.md), commit `f071e18ddb6c79b90934dd9f1ed75452e48cdba1`.

[5] Trung, [TW-01: Temporal Window Analysis](https://github.com/trinhketoan09102006-boop/financial-fraud-detection/blob/8680bb62d06504652ea6df3497fe96a2565a2c6c/docs/trung/final_research/TW01_TEMPORAL_WINDOW_ANALYSIS_REPORT.md), commit `8680bb62d06504652ea6df3497fe96a2565a2c6c`.

[6] Trung, [DA-02: Feature Importance](https://github.com/trinhketoan09102006-boop/financial-fraud-detection/blob/492a6415bb5fd1d1b97306449b6185d5ed498886/docs/trung/final_research/DA02_FEATURE_IMPORTANCE_REPORT.md), commit `492a6415bb5fd1d1b97306449b6185d5ed498886`.

[7] Trung, [Behavioral feature dictionary](https://github.com/trinhketoan09102006-boop/financial-fraud-detection/blob/8680bb62d06504652ea6df3497fe96a2565a2c6c/docs/trung/S1_T01_FEATURE_DICTIONARY.md) và [implementation](https://github.com/trinhketoan09102006-boop/financial-fraud-detection/blob/8680bb62d06504652ea6df3497fe96a2565a2c6c/src/features/behavioral.py), commit `8680bb62d06504652ea6df3497fe96a2565a2c6c`.
