# Financial Fraud Detection

**Financial Fraud Detection** nghiên cứu bài toán phân lớp giao dịch thẻ tín dụng trên dữ liệu mất cân bằng. Trong 1.852.394 giao dịch mô phỏng của Sparkov, chỉ 0,52% được gắn nhãn gian lận. Nhóm khai phá lịch sử giao dịch theo thẻ để kiểm tra hai yếu tố ảnh hưởng đến khả năng phát hiện gian lận — đặc trưng hành vi và cách xử lý mất cân bằng lớp.

> **Kết quả chính.** Khi bổ sung 10 đặc trưng hành vi, LightGBM phát hiện thêm **30 giao dịch gian lận** và giảm **295 cảnh báo nhầm** trên [tập test đã khóa](results/evaluation/sparkov/ablation/test/ablation_test.csv). Hai cấu hình M1 và M2 cùng giữ nguyên phân bố lớp khi huấn luyện và dùng ngưỡng riêng đã chọn trên validation.
>
> [Xem kết quả](#kết-quả-hiện-có) · [Vẽ lại biểu đồ từ CSV](#tái-lập-nghiên-cứu-lightgbm) · [Chạy demo ngoại tuyến](#sử-dụng)

---

## Mục lục

- [Kiến trúc](#kiến-trúc)
- [Trạng thái dự án](#trạng-thái-dự-án)
- [Cấu trúc thư mục](#cấu-trúc-thư-mục)
- [Cài đặt](#cài-đặt)
- [Khởi chạy pipeline](#khởi-chạy-pipeline)
- [Sử dụng](#sử-dụng)
- [Quy ước dữ liệu](#quy-ước-dữ-liệu)
- [Kiểm thử](#kiểm-thử)
- [Quy trình đóng góp](#quy-trình-đóng-góp)
- [Tài liệu](#tài-liệu)
- [Tái lập nghiên cứu LightGBM](#tái-lập-nghiên-cứu-lightgbm)
- [Hướng nâng cấp](#hướng-nâng-cấp)

---

## Kiến trúc

Dự án áp dụng **phân lớp nâng cao (Advanced Data Classification)** để phát hiện giao dịch gian lận. Nhóm so sánh Logistic Regression, Random Forest và LightGBM trên hai bộ đầu vào gồm 9 đặc trưng cơ sở hoặc đủ 19 đặc trưng sau khi bổ sung lịch sử theo thẻ.

[![Sơ đồ hệ thống gồm dữ liệu Sparkov, đánh giá chính, nghiên cứu LightGBM mở rộng và hai chế độ demo](docs/architecture.svg)](docs/architecture.svg)

**Cách đọc sơ đồ.** Hai nhánh nghiên cứu dùng chung dữ liệu đã chuẩn hóa. Các đặc trưng hành vi chỉ dùng giao dịch có thời điểm trước giao dịch đang xét. Mũi tên nét đứt thể hiện bước bàn giao còn chờ phê duyệt.

| Quy trình | Huấn luyện | Chọn cấu hình và ngưỡng | Đánh giá sau khi khóa |
|---|---|---|---|
| [M1–M4](results/evaluation/sparkov/ablation/lock.json) | Train · 1.037.340 dòng | Validation · 259.335 dòng | Test · 555.719 dòng |
| [LightGBM mở rộng](docs/lightgbm_optimization_report.md) | Fit · 829.872 dòng | Tuning · 207.468 dòng | Validation gốc · 259.335 dòng |

<details>
<summary>Xem luồng xử lý chi tiết từ dữ liệu đến đánh giá và demo</summary>

```mermaid
flowchart LR
    subgraph DATA["Sparkov · Chuẩn bị dữ liệu"]
        A[("fraudTrain.csv")] --> B["Kiểm tra và chuẩn hóa<br/>Chia theo thời gian"]
        B --> C["9 biến cơ sở<br/>+ 10 biến hành vi"]
        T[("fraudTest.csv<br/>Test đã khóa")]
    end

    subgraph MAIN["Đánh giá chính · E1–E10"]
        M["Train · E1–E6<br/>LR · RF · LightGBM"]
        S["E7–E10<br/>Lấy mẫu và trọng số lớp"]
        L["Validation · M1–M4<br/>Khóa ngưỡng theo FPR 1%"]
        R["Đánh giá test<br/>AP · Bootstrap · FP/FN"]
        M --> S --> L --> R
    end

    subgraph STUDY["LightGBM mở rộng · Chỉ dùng train và validation gốc"]
        F["Chia train theo thời gian<br/>Fit 80% · Tuning 20%"]
        FA["FA0–FA5 · Nhóm đặc trưng<br/>TW0–TW4 · Cửa sổ"]
        HP["S00–S20 · Độ nhạy<br/>Optuna · 20 lượt"]
        K["Khóa trên tuning<br/>Cấu hình và ngưỡng"]
        H["Holdout · Validation gốc<br/>34 dòng · 30 mô hình"]
        F --> FA --> K
        F --> HP --> K
        K --> H
    end

    subgraph DEMO["Demo ngoại tuyến"]
        DEV["Development<br/>Baseline + mẫu mô phỏng"]
        FIN["Final · Chờ duyệt<br/>Mẫu test cố định"]
        CHECK["Kiểm tra mô hình<br/>Đặc trưng và ngưỡng"]
        OUT["Chấm điểm<br/>Cảnh báo"]
        DEV --> CHECK --> OUT
        FIN -.-> CHECK
    end

    C --> M
    C --> F
    T -->|"Cùng quy tắc tạo đặc trưng"| R
    L -.->|"Sau khi nhóm duyệt"| FIN
```

- **E1–E6** so sánh ba thuật toán trên hai bộ đặc trưng. AP trên validation quyết định thuật toán dùng tiếp ở E7–E10.
- **E7–E10** so sánh undersampling, oversampling và trọng số lớp. Nhóm áp dụng chiến lược được chọn cho cả bộ cơ sở để hoàn thành phép so sánh M1–M4.
- **FA, TW, S và Optuna** khảo sát nhóm đặc trưng, cửa sổ thời gian và siêu tham số. Nghiên cứu mở rộng không truy cập tập test đã khóa.
- **Demo** chấm điểm từng giao dịch theo ngưỡng đã lưu. Chế độ final cần bộ bàn giao và danh sách mẫu được nhóm phê duyệt.

</details>

## Trạng thái dự án

**Cập nhật ngày 21/12/2026**

| Mảng | Đã triển khai | Còn cần hoàn thiện hoặc kiểm chứng |
|---|---|---|
| Dữ liệu và đặc trưng | Kiểm tra dữ liệu, chia theo thời gian, tạo 9 đặc trưng cơ sở và 10 đặc trưng hành vi | Xác minh khả năng tải dữ liệu và tạo lại Parquet trên máy mới |
| Phân lớp | E1–E6 so sánh ba thuật toán. E7–E10 khảo sát cách xử lý mất cân bằng lớp | Đối chiếu các tệp mô hình và metadata khi bàn giao |
| Đánh giá | Khóa M1–M4, đánh giá test, bootstrap theo cặp và phân tích lỗi | Kiểm tra khả năng tái lập từ các tệp dự đoán gốc |
| LightGBM mở rộng | Phân tích nhóm đặc trưng, cửa sổ thời gian, độ nhạy và tối ưu bằng Optuna | Có thể vẽ lại từ CSV. Kiểm tra toàn bộ nghiên cứu cần thêm mô hình và dự đoán |
| Demo ngoại tuyến | CLI kiểm tra môi trường và chấm điểm mẫu mô phỏng | [Cấu hình final](configs/demo.yaml) đang ở trạng thái `pending` |

### Kết quả hiện có

**Thuật toán nào tận dụng tốt đặc trưng hành vi?**

Nhóm so sánh ba thuật toán trên cùng tập validation, giữ nguyên phân bố lớp. Chỉ số chính là Average Precision (AP), được [tính bằng `average_precision_score`](src/evaluation/metrics.py) và lưu ở cột `pr_auc`. AP đánh giá cách mô hình xếp hạng giao dịch theo rủi ro trên nhiều ngưỡng.

| Thuật toán | AP với 9 đặc trưng cơ sở | AP với đủ 19 đặc trưng | Thay đổi AP |
|---|---:|---:|---:|
| Logistic Regression | E1 · 0,240788 | E4 · 0,371943 | +0,131155 |
| Random Forest | E2 · 0,855569 | E5 · 0,874862 | +0,019293 |
| LightGBM | E3 · 0,880187 | E6 · **0,895090** | +0,014903 |

Cả ba thuật toán đều tăng AP sau khi thêm đặc trưng hành vi. Logistic Regression tăng nhiều nhất, còn LightGBM đạt AP cao nhất ở cả hai bộ đặc trưng. Nhóm chọn LightGBM cho bước [so sánh các chiến lược xử lý mất cân bằng](docs/SPRINT2_IMBALANCE.md).

**Xử lý mất cân bằng có giúp ích thêm?**

Trên validation với đủ 19 đặc trưng, oversampling (E8) đạt AP 0,900782, tiếp theo là undersampling (E7) 0,898917 và điều chỉnh trọng số lớp (E9) 0,878508. Nhóm áp dụng oversampling cho cả bộ đặc trưng cơ sở (E10) để tách tác động của việc lấy mẫu khỏi tác động của đặc trưng.

Bốn cấu hình dưới đây dùng cùng tham số LightGBM. Nhóm chọn ngưỡng riêng cho từng cấu hình trên validation với mục tiêu tỷ lệ cảnh báo nhầm (FPR) 1%, rồi [khóa cấu hình và ngưỡng](results/evaluation/sparkov/ablation/lock.json) trước khi đánh giá test.

| Cấu hình | Đặc trưng | Oversampling | AP validation | AP test | Precision test | Recall test | FPR test |
|---|---|---|---:|---:|---:|---:|---:|
| M1 · E3 | Cơ sở | Không | 0,8802 | 0,8301 | 27,80% | 91,79% | 0,924% |
| M2 · E6 | Hành vi | Không | 0,8951 | 0,8445 | 29,32% | 93,19% | 0,871% |
| M3 · E10 | Cơ sở | Có | 0,8702 | 0,8213 | 28,04% | 92,45% | 0,919% |
| M4 · E8 | Hành vi | Có | **0,9008** | **0,8557** | 28,24% | 92,96% | 0,915% |

- **Đặc trưng hành vi.** M2 phát hiện 1.999 trong 2.145 giao dịch gian lận, so với 1.969 của M1. Số cảnh báo nhầm giảm từ 5.115 xuống 4.820 tại các ngưỡng đã khóa.
- **Oversampling.** M4 có AP cao nhất trên validation. Trên test, chênh lệch AP giữa M4 và M2 là +0,0112. [Khoảng tin cậy bootstrap 95%](results/evaluation/sparkov/ablation/test/rq_comparisons.csv) từ −0,0032 đến +0,0255 chứa 0, nên chưa đủ bằng chứng kết luận oversampling cải thiện AP khi đã có đặc trưng hành vi.
- **Kết hợp cả hai thay đổi.** M4 tăng 0,0256 AP so với M1, với khoảng tin cậy bootstrap 95% từ +0,0156 đến +0,0362. So với M4 ở các ngưỡng đã khóa, M2 phát hiện thêm 5 giao dịch gian lận và giảm 247 cảnh báo nhầm. AP cao nhất và số cảnh báo nhầm thấp nhất thuộc về hai cấu hình khác nhau.

### Nghiên cứu LightGBM mở rộng

Nhóm chia tiếp tập train theo thời gian thành fit (829.872 dòng) và tuning (207.468 dòng). Cấu hình và ngưỡng được chọn trên tuning. Validation gốc đóng vai trò development holdout và đã được dùng trong đánh giá chính. Nghiên cứu này không dùng tập test đã khóa.

| Cấu hình | AP tuning | AP development holdout |
|---|---:|---:|
| FA0 · 9 đặc trưng cơ sở | 0,8105 | 0,8370 |
| FA5 · Đủ 19 đặc trưng | 0,8876 | 0,8949 |
| S04 · Chỉ đổi `num_leaves` thành 127 | 0,9288 | 0,9248 |
| Optuna · Trial 0 trong 20 lượt | **0,9402** | **0,9382** |

Khi thêm riêng từng nhóm đặc trưng vào FA0, **tần suất giao dịch** đạt AP holdout cao nhất (0,8853). Trong các cửa sổ đơn, số giao dịch trong 1 giờ đạt 0,8811, so với 0,8566 cho 24 giờ và 0,8743 cho 7 ngày. Kết hợp cả ba cửa sổ đạt 0,8853. Hai thí nghiệm dùng lại cùng cấu hình cho kết quả này.

Ở ngưỡng đã chọn trên tuning, Optuna phát hiện thêm 25 giao dịch gian lận và tạo thêm 46 cảnh báo nhầm so với FA5 trên [development holdout](results/lightgbm/sparkov/development_holdout/lightgbm_extended_v1/holdout_results.csv). Không dùng AP 0,9382 để xếp hạng trực tiếp với AP test của M1–M4.

![So sánh AP trên tuning và development holdout của FA0, FA5, S04 và Optuna](results/lightgbm/sparkov/figures/lightgbm_extended_v1_v3/05_model_comparison.png)

## Cấu trúc thư mục

```text
financial-fraud-detection/
├── app/                 CLI và demo chấm điểm ngoại tuyến
├── configs/             Cấu hình dữ liệu, mô hình, đánh giá và demo
├── data/                CSV nguồn, Parquet cục bộ và mẫu mô phỏng
├── src/
│   ├── data/            Kiểm tra, chuẩn hóa và chia dữ liệu
│   ├── features/        Tạo và kiểm tra đặc trưng hành vi
│   ├── models/          Huấn luyện, dự đoán và nghiên cứu LightGBM
│   ├── imbalance/       Lấy mẫu và điều chỉnh trọng số lớp
│   └── evaluation/      Chọn ngưỡng, tính chỉ số và phân tích lỗi
├── artifacts/           Mô hình và dự đoán lưu cục bộ
├── results/             Bảng kết quả, biểu đồ và cấu hình đã khóa
├── notebooks/           Khám phá dữ liệu
├── tests/               Kiểm thử đơn vị và tích hợp
└── docs/                Quy ước dữ liệu, báo cáo và hướng dẫn bàn giao
```

## Cài đặt

### Yêu cầu

- Git và Python. Các lệnh dưới đây dùng Python 3.11 trong Windows CMD.
- Git LFS nếu cần tải CSV nguồn qua Git.
- Tệp mô hình và metadata tương ứng nếu muốn chạy demo.

### Các bước

Nếu đã có repository, mở CMD tại thư mục gốc và bỏ qua bước clone. Để chỉ xem kết quả, có thể bỏ qua tải dữ liệu lớn khi clone.

```bat
set "GIT_LFS_SKIP_SMUDGE=1"
git clone https://github.com/trinhketoan09102006-boop/financial-fraud-detection.git
set "GIT_LFS_SKIP_SMUDGE="
cd financial-fraud-detection
```

Tạo môi trường ảo và kích hoạt trong cửa sổ CMD hiện tại.

```bat
py -3.11 -m venv .venv
.venv\Scripts\activate.bat
```

**Chỉ xem kết quả và vẽ biểu đồ**

Cài ba thư viện dưới đây rồi chuyển đến [Tái lập nghiên cứu LightGBM](#tái-lập-nghiên-cứu-lightgbm).

```bat
python -m pip install numpy pandas matplotlib
python -m src.models.plot_lightgbm_study --check-only
```

**Dùng toàn bộ pipeline và CLI**

Cài các phụ thuộc của dự án.

```bat
python -m pip install -r requirements.txt
python -m pip check
python -m app.cli verify-environment
```

[Danh sách phiên bản Windows/Python 3.13](requirements-lock-py313-windows.txt) ghi lại môi trường kiểm thử trước đây. Khi chạy nghiên cứu mở rộng, kiểm tra thêm phiên bản Optuna trong [requirements.txt](requirements.txt).

## Khởi chạy pipeline

### Dữ liệu đầu vào

Bỏ qua mục này nếu chỉ đọc báo cáo hoặc vẽ lại biểu đồ. Với bản clone mới có quyền truy cập Git LFS, tải hai CSV và tính SHA-256.

```bat
git lfs pull --include="data/raw/*.csv"
certutil -hashfile data\raw\fraudTrain.csv SHA256
certutil -hashfile data\raw\fraudTest.csv SHA256
```

Đối chiếu cả hai mã với [data_manifest.json](docs/data_manifest.json). Nếu không tải được qua LFS, lấy đúng phiên bản từ nơi lưu trữ của nhóm. Dừng khi mã khác hoặc tệp vẫn chỉ là con trỏ LFS.

| Tập | Giao dịch | Gian lận | Nguồn |
|---|---:|---:|---|
| Train | 1.037.340 | 5.968 | Phần đầu của `fraudTrain.csv` |
| Validation | 259.335 | 1.538 | Phần cuối của `fraudTrain.csv` |
| Test đã khóa | 555.719 | 2.145 | Toàn bộ `fraudTest.csv` |
| **Tổng** | **1.852.394** | **9.651** | **0,521% giao dịch gian lận** |

### Tạo dữ liệu và đặc trưng

Chỉ tạo lại dữ liệu trên bản làm việc có thư mục đầu ra trống. Các lệnh này tạo Parquet trong `data/processed/`, `data/splits/` và `data/features/behavioral_v1/`. Kiểm tra cả thư mục kết quả EDA trước khi chạy.

```bat
python -m src.data.pipeline --stage all
python -m src.features.behavioral
python -m src.features.validate_behavioral
python -m src.models.run_behavioral --check-only
```

## Sử dụng

### Kiểm tra nhanh

```bat
python -m app.cli --help
python -m app.cli status
python -m app.cli smoke-test
```

`status` liệt kê các tệp đang có và các trường bàn giao còn thiếu. `smoke-test` kiểm tra luồng tích hợp với dữ liệu mô phỏng nhỏ. Muốn xác nhận mô hình khớp cấu hình, chạy bước kiểm tra demo bên dưới.

### Demo development

Demo dùng LightGBM baseline với 9 đặc trưng và tối đa 20 giao dịch từ mẫu validation mô phỏng. Đối chiếu [cấu hình demo](configs/demo.yaml) với các tệp nhận từ nhóm hoặc [GitHub Releases](https://github.com/trinhketoan09102006-boop/financial-fraud-detection/releases).

| Thành phần | Đường dẫn mặc định |
|---|---|
| Mô hình | `artifacts/models/lgbm.joblib` |
| Metadata | `data/processed/.sprint1_finalization/baseline/run_metadata.json` |
| Ngưỡng | `results/evaluation/sparkov/validation/thresholds/lgbm.json` |
| Mẫu và danh sách giao dịch | `data/samples/mock_transactions.csv`, `data/samples/mock_split_manifest.csv` |

Chỉ nạp tệp `.joblib` từ nguồn tin cậy. Nếu thiếu metadata hoặc SHA-256 khác cấu hình, yêu cầu bộ bàn giao tương ứng. Hai mô hình có cùng AP vẫn có thể khác checksum.

```bat
python -m app.cli validate --mode development
python -m app.cli demo --config configs/demo.yaml --mode development
```

Kết quả nằm trong `results/sprint2/development/`. Điểm số dùng để xếp hạng rủi ro và chưa được hiệu chỉnh thành xác suất gian lận.

### Demo final

Chế độ final chỉ chạy sau khi nhóm phê duyệt giao thức và khóa mô hình, cấu hình, thứ tự đặc trưng, ngưỡng cùng danh sách mẫu test cố định.

Khi đã đủ điều kiện, kiểm tra cấu hình trước khi chạy demo.

```bat
python -m app.cli validate --mode final
python -m app.cli demo --config configs/demo.yaml --mode final
```

Demo chỉ chấm điểm các mẫu đã khóa và không tự chuyển sang baseline.

## Quy ước dữ liệu

- **Khóa giao dịch.** Ghép bảng theo `trans_num` với quan hệ một-một. Loại mã định danh và nhãn `is_fraud` khỏi đầu vào mô hình.
- **Thời gian.** Dùng `trans_date_trans_time` để tạo `timestamp`. Các giao dịch trùng thời điểm được xử lý cùng nhau, tránh để một giao dịch nhìn thấy giao dịch khác cùng thời điểm.
- **Lịch sử.** Với mỗi thẻ, chỉ dùng giao dịch trước thời điểm đang xét. Cửa sổ độ dài `w` tại thời điểm `t` là `[t-w, t)`.
- **Tiền xử lý.** Học tham số điền giá trị thiếu, mã hóa và chuẩn hóa trên phần huấn luyện. Chỉ lấy mẫu lại trên phần này.
- **Đánh giá.** Cảnh báo khi `score >= threshold`. FPR thực tế có thể khác 1% trên dữ liệu mới. Không dùng test để chọn mô hình, đặc trưng, chiến lược lấy mẫu, siêu tham số hoặc ngưỡng.

| Nhóm đặc trưng hành vi | Biến bổ sung |
|---|---|
| Tần suất | `txn_count_1h`, `txn_count_24h`, `txn_count_7d` |
| Số tiền | `hist_amt_mean`, `hist_amt_std`, `amt_ratio` |
| Thời gian | `txn_recency`, `hour_deviation` |
| Tính mới | `is_new_merchant`, `is_new_category` |

Bảng trên nhóm biến theo ý nghĩa. Khi chấm điểm, dùng đúng thứ tự đặc trưng của mô hình đã lưu.

## Kiểm thử

Trong môi trường đầy đủ, chạy các kiểm thử không yêu cầu bộ dữ liệu Sparkov cục bộ.

```bat
python -m pytest -q -rs -m "not integration"
```

Để kiểm tra riêng phần nghiên cứu LightGBM và biểu đồ, chạy hai lệnh sau.

```bat
python -m pytest -q tests/test_lightgbm_optimization.py tests/test_development_holdout.py
python -m unittest discover -s tests -p "test_lightgbm_figures.py" -v
```

Kiểm thử tích hợp dữ liệu yêu cầu đủ CSV, báo cáo kiểm tra, Parquet và đặc trưng.

```bat
python -m pytest -q -rs -m integration
```

Ghi lại lý do các bài kiểm thử bị bỏ qua.

## Quy trình đóng góp

1. Tạo nhánh từ `origin/main` mới nhất và giới hạn thay đổi theo nhiệm vụ.
2. Dùng mã lần chạy mới cho thí nghiệm được phê duyệt. Giữ nguyên kết quả và tệp khóa đã công bố.
3. Chạy kiểm thử liên quan, kiểm tra `git diff --cached --check` và danh sách tệp đã chọn. Không đưa thêm CSV gốc, Parquet, mô hình hoặc dự đoán từng giao dịch vào commit.
4. Mở pull request kèm mục tiêu, lệnh kiểm tra, phiên bản môi trường, kết quả và giới hạn tái lập. Nhờ ít nhất một thành viên duyệt trước khi hợp nhất vào `main`.

| Thành viên | Phụ trách | Thư mục chính |
|---|---|---|
| Toàn | Dữ liệu, tích hợp hệ thống và demo | `src/data/`, `app/` |
| Trung | Đặc trưng hành vi và phân tích dữ liệu | `src/features/`, `docs/trung/` |
| Tú | Mô hình học máy và nghiên cứu LightGBM | `src/models/` |
| Tùng | Xử lý mất cân bằng lớp | `src/imbalance/` |
| Khoa | Giao thức đánh giá, bootstrap và phân tích lỗi | `src/evaluation/` |

## Tài liệu

| Mục đích | Tài liệu |
|---|---|
| Chuẩn bị dữ liệu | [Quy ước dữ liệu](docs/DATA_CONTRACT.md) · [Bàn giao dữ liệu Sprint 1](docs/SPRINT1_DATA_HANDOFF.md) |
| Hiểu hành vi khách hàng | [Phân tích đặc trưng hành vi](docs/trung/final_research/TRUNG_FINAL_RESEARCH_REPORT.md) |
| So sánh thuật toán | [Mô hình cơ sở E1–E3](docs/SPRINT1_ML_BASELINE.md) · [Mô hình hành vi E4–E6](docs/SPRINT2_ML_BEHAVIORAL.md) |
| So sánh chiến lược | [Xử lý mất cân bằng E7–E10](docs/SPRINT2_IMBALANCE.md) |
| Kiểm chứng kết quả | [Kết quả M1–M4](results/evaluation/sparkov/ablation/test/ablation_test.csv) · [So sánh theo câu hỏi nghiên cứu](results/evaluation/sparkov/ablation/test/rq_comparisons.csv) |
| Tái lập nghiên cứu | [Báo cáo tối ưu LightGBM](docs/lightgbm_optimization_report.md) · [Cấu hình nghiên cứu đã khóa](results/lightgbm/sparkov/study_locks/lightgbm_extended_v1.json) |

## Tái lập nghiên cứu LightGBM

### Vẽ lại sáu biểu đồ từ kết quả có sẵn

Chạy từ thư mục gốc với môi trường tối giản. Bước này chỉ đọc kết quả đã lưu, không huấn luyện lại mô hình.

```bat
python -m src.models.plot_lightgbm_study --check-only
python -m unittest discover -s tests -p "test_lightgbm_figures.py" -v
python -m src.models.plot_lightgbm_study
```

Lệnh đầu xác minh 4 CSV và in `FA5 tuning AP = 0.887638987`. Lệnh cuối tạo sáu biểu đồ trong `results/lightgbm/sparkov/figures/lightgbm_extended_v1_reproduced/`.

Nếu thư mục đã có kết quả, giữ lại bản cũ và dùng bản làm việc riêng. Đối chiếu với [danh sách biểu đồ v3](results/lightgbm/sparkov/figures/lightgbm_extended_v1_v3/figure_manifest.json).

### Kiểm tra bộ mô hình đã khóa

Nghiên cứu gồm 6 cấu hình đặc trưng, 21 cấu hình phân tích độ nhạy kể cả tham chiếu, 20 lượt Optuna và 5 cấu hình cửa sổ thời gian. Bảng holdout chỉ đưa vào mô hình Optuna đã chọn cùng tham chiếu cho phần tối ưu. Một số cấu hình dùng chung mô hình, nên có 34 dòng đánh giá cho 30 mô hình riêng biệt.

Khi đã có đủ tệp mô hình, dự đoán và cấu hình gốc, dùng lệnh sau để kiểm tra tính toàn vẹn mà không tạo dự đoán mới.

```bat
python -m src.models.run_development_holdout --study-id lightgbm_extended_v1 --lock-sha256 315120c70709135fa53840aea3c447b347b71ed73a38c66a621fc7b101c04c7d --check-only
```

SHA-256 phụ thuộc vào từng byte. Chuyển đổi xuống dòng giữa LF và CRLF có thể làm thay đổi mã kiểm tra. Khi có sai khác, đối chiếu với bản gốc trước khi tiếp tục và giữ nguyên tệp khóa.

## Hướng nâng cấp

- Hoàn tất bộ bàn giao demo final và kiểm tra trên máy mới từ một bản clone sạch.
- Bổ sung hướng dẫn khôi phục mô hình, dự đoán và phiên bản môi trường cho từng thí nghiệm.
- Đánh giá độ ổn định theo nhiều giai đoạn thời gian và chi phí xử lý cảnh báo nhầm theo một giao thức mới được phê duyệt.

Sparkov là dữ liệu mô phỏng. Cần kiểm chứng trên dữ liệu thực trước khi suy rộng kết quả sang hoạt động ngân hàng.