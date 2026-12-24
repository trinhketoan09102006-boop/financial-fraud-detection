
# Financial Fraud Detection

**Khai phá hành vi khách hàng và phát hiện giao dịch tài chính gian lận bằng thuật toán LightGBM trên dữ liệu mất cân bằng**

![Python](https://img.shields.io/badge/Python-3.13-blue)
![LightGBM](https://img.shields.io/badge/Model-LightGBM-green)
![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit-red)
![Dataset](https://img.shields.io/badge/Dataset-Sparkov-orange)

Dự án nghiên cứu phát hiện giao dịch tài chính gian lận trên bộ dữ liệu Sparkov, kết hợp khai phá đặc trưng hành vi khách hàng, xử lý mất cân bằng dữ liệu và học máy.

Hệ thống xây dựng quy trình từ tiền xử lý dữ liệu, huấn luyện và đánh giá mô hình đến ứng dụng Streamlit hỗ trợ phân tích giao dịch, quản lý cảnh báo và giải thích kết quả dự đoán bằng TreeSHAP.

---

## Mục lục

- [Kiến trúc](#kiến-trúc)
- [Trạng thái dự án](#trạng-thái-dự-án)
- [Cấu trúc thư mục](#cấu-trúc-thư-mục)
- [Cài đặt](#cài-đặt)
- [Khởi chạy hệ thống](#khởi-chạy-hệ-thống)
- [Sử dụng](#sử-dụng)
- [Quy ước dữ liệu](#quy-ước-dữ-liệu)
- [Kiểm thử](#kiểm-thử)
- [Quy trình đóng góp](#quy-trình-đóng-góp)
- [Tài liệu](#tài-liệu)
- [Tái lập thực nghiệm](#tái-lập-thực-nghiệm)
- [Hướng nâng cấp](#hướng-nâng-cấp)

---

## Kiến trúc

```mermaid
flowchart TD
    A["Sparkov Dataset"] --> B["Tiền xử lý và kiểm tra dữ liệu"]
    B --> C["Phân chia theo thời gian"]
    C --> D["9 đặc trưng cơ sở"]
    C --> E["19 đặc trưng cơ sở và hành vi"]
    D --> F["Xử lý mất cân bằng trên Train"]
    E --> F
    F --> G["Huấn luyện và thực nghiệm mô hình"]
    G --> H["Lựa chọn mô hình và ngưỡng trên Validation"]
    H --> I["Khóa mô hình và ngưỡng"]
    I --> J["Đánh giá trên Test"]
    I --> K["Artifact mô hình"]
    K --> L["Streamlit Dashboard"]
    J --> L
    L --> M["Chế độ chính thức M4"]
    L --> N["Chế độ phát triển E3"]
    M --> O["Phân tích và quản lý cảnh báo"]
    N --> P["Dự đoán giao dịch mô phỏng"]
    O --> Q["Giải thích bằng TreeSHAP"]
    P --> Q
```

### Công nghệ sử dụng

| Thành phần | Công nghệ |
|---|---|
| Ngôn ngữ | Python |
| Xử lý dữ liệu | pandas, NumPy, PyArrow |
| Học máy | LightGBM, scikit-learn |
| Xử lý mất cân bằng | imbalanced-learn |
| Tối ưu siêu tham số | Optuna |
| Giải thích mô hình | TreeSHAP |
| Giao diện | Streamlit |
| Trực quan hóa | Altair, Matplotlib |
| Lưu trạng thái rà soát | SQLite |
| Kiểm thử | Pytest |
| Quản lý mã nguồn | Git, GitHub |

---

## Trạng thái dự án

| Thành phần | Đã triển khai | Hướng hoàn thiện |
|---|---|---|
| Data Engineering | Kiểm tra, chuẩn hóa và phân chia dữ liệu theo thời gian | Mở rộng sang dữ liệu thực tế |
| Feature Engineering | 9 đặc trưng cơ sở và 10 đặc trưng hành vi | Xử lý đặc trưng theo thời gian thực |
| Machine Learning | Logistic Regression, Random Forest, LightGBM | Cải thiện hiệu quả dự đoán |
| Imbalanced Learning | Undersampling, Oversampling, Class Weight | Tối ưu theo chi phí tài chính |
| Evaluation | AP, Recall, Precision, FPR, Bootstrap và phân tích sai số | Đánh giá khả năng tổng quát hóa |
| Optimization | Phân tích đặc trưng, độ nhạy siêu tham số, Optuna | Mở rộng không gian tìm kiếm |
| Dashboard | Phân tích giao dịch, cảnh báo, dự đoán mô phỏng | Mở rộng triển khai thực tế |

### Kết quả thực nghiệm

So sánh bốn cấu hình LightGBM trên tập kiểm thử:

| Mô hình | Đặc trưng | Lấy mẫu lại | AP | Precision | Recall | F1 |
|---|---:|---|---:|---:|---:|---:|
| M1 – E3 | 9 | Không | 0,8301 | 27,80% | 91,79% | 42,67% |
| M2 – E6 | 19 | Không | 0,8445 | 29,32% | 93,19% | 44,60% |
| M3 – E10 | 9 | Oversampling | 0,8213 | 28,04% | 92,45% | 43,03% |
| **M4 – E8** | **19** | **Oversampling** | **0,8557** | **28,24%** | **92,96%** | **43,32%** |

M4/E8 được lựa chọn làm mô hình chính thức dựa trên Average Precision (AP) cao nhất trên tập Validation (0,9008).

M4 đạt AP cao nhất trên Test, trong khi M2 đạt Precision, Recall và F1 cao hơn tại các ngưỡng vận hành đã khóa.

### Kết quả mô hình chính thức M4

| Chỉ số | Kết quả |
|---|---:|
| Tổng số giao dịch kiểm thử | 555.719 |
| Giao dịch gian lận thực tế | 2.145 |
| Average Precision | 0,8557 |
| ROC-AUC | 0,9958 |
| Precision | 28,24% |
| Recall | 92,96% |
| False Positive Rate | 0,915% |
| True Positive | 1.994 |
| False Positive | 5.067 |
| True Negative | 548.507 |
| False Negative | 151 |
| Tổng cảnh báo | 7.061 |
| Ngưỡng cảnh báo | 0,22420934 |

Các kết quả trên được đánh giá trên tập Test với mô hình và ngưỡng đã khóa trước đó.

---

## Cấu trúc thư mục

```text
financial-fraud-detection/
├── app/
│   ├── cli.py
│   ├── streamlit_app.py
│   ├── streamlit_helpers.py
│   ├── offline_demo.py
│   ├── dashboard.py
│   ├── alert_management.py
│   ├── demo_insights.py
│   ├── sample_view.py
│   └── tieng_viet.py
├── src/
│   ├── data/              # Tiền xử lý dữ liệu
│   ├── features/          # Khai phá đặc trưng
│   ├── models/            # Huấn luyện và tối ưu
│   ├── imbalance/         # Xử lý mất cân bằng
│   └── evaluation/        # Đánh giá mô hình
├── configs/               # Cấu hình thực nghiệm
├── data/
│   ├── raw/               # Dữ liệu gốc
│   ├── processed/         # Dữ liệu đã xử lý
│   ├── splits/            # Train, Validation, Test
│   ├── features/          # Dữ liệu đặc trưng
│   └── samples/           # Dữ liệu mô phỏng
├── artifacts/             # Mô hình và metadata
├── results/               # Kết quả thực nghiệm
├── notebooks/             # Phân tích khám phá dữ liệu
├── tests/                 # Kiểm thử tự động
├── docs/                  # Tài liệu kỹ thuật
├── requirements.txt
├── requirements-demo-e3.txt
├── requirements-demo-final.txt
├── run_dashboard.cmd
├── run_dashboard.ps1
├── run_development.cmd
└── README.md
```

Các artifact mô hình và dữ liệu lớn được bàn giao riêng, không lưu trực tiếp trong mã nguồn Git.

---

## Cài đặt

### Yêu cầu hệ thống

- Windows 10 hoặc Windows 11.
- Python 3.13.
- Git.
- Kết nối Internet để cài đặt thư viện.
- Gói artifact tương ứng với chế độ demo.

Kiểm tra môi trường:

```powershell
git --version
py -3.13 --version
```

### Bước 1. Clone repository

Mở PowerShell:

```powershell
$env:GIT_LFS_SKIP_SMUDGE = "1"

git clone --branch main https://github.com/trinhketoan09102006-boop/financial-fraud-detection.git

Remove-Item Env:GIT_LFS_SKIP_SMUDGE

cd financial-fraud-detection
```

Không cần tải toàn bộ dữ liệu Sparkov nếu chỉ sử dụng ứng dụng demo.

### Bước 2. Bổ sung artifact

Xem các gói bàn giao tại:

[**GitHub Releases**](https://github.com/trinhketoan09102006-boop/financial-fraud-detection/releases)

| Gói artifact | Phạm vi |
|---|---|
| `E3_Demo_Runtime.zip` | Chạy chế độ phát triển |
| `DP02_Demo_Runtime_Handoff_v1.0.zip` | E3 và giao thức demo M4 trên 200 giao dịch |
| `DP03_QUICK_START.md` | Hướng dẫn khôi phục và xác minh artifact |

Các gói có dữ liệu hoặc model bị giới hạn quyền chia sẻ cần được nhận qua kênh bàn giao được nhóm phê duyệt.

#### Khôi phục gói E3

Sau khi nhận gói E3 đã được xác minh, đặt file ZIP bên cạnh thư mục repository và chạy từ gốc repository mới clone:

```powershell
Expand-Archive `
    -LiteralPath "..\E3_Demo_Runtime.zip" `
    -DestinationPath "."
```

#### Khôi phục gói DP02

Xác minh SHA-256 theo thông tin bàn giao:

```powershell
Get-FileHash `
    -Algorithm SHA256 `
    "..\DP02_Demo_Runtime_Handoff_v1.0.zip"
```

Giá trị SHA-256 của gói DP02 v1.0:

```text
341817135765cd80cb4cd51b9e0501d377a7699804c184ae9c38f324cf72e7e1
```

Thực hiện khôi phục và xác minh các file bên trong theo `DP03_QUICK_START.md`.

Không ghi đè artifact đã tồn tại nếu checksum khác với gói bàn giao.

Gói DP02 v1.0 ban đầu được xác minh với phiên bản bàn giao DP-02. Cần kiểm tra lại khả năng tương thích với phiên bản `main` đang sử dụng.

### Bước 3. Tạo môi trường Python

Hai chế độ sử dụng môi trường độc lập để bảo đảm tương thích với mô hình đã huấn luyện.

**Development – E3**

```powershell
py -3.13 -m venv .venv-e3

.\.venv-e3\Scripts\python.exe -m pip install -r requirements-demo-e3.txt

.\.venv-e3\Scripts\python.exe -m pip check
```

**Final – M4/E8**

```powershell
py -3.13 -m venv .venv-final

.\.venv-final\Scripts\python.exe -m pip install -r requirements-demo-final.txt

.\.venv-final\Scripts\python.exe -m pip check
```

### Phiên bản thư viện

| Thành phần | Development | Final |
|---|---|---|
| Python | 3.13 | 3.13 |
| scikit-learn | 1.8.0 | 1.9.1 |
| LightGBM | 4.7.0 | 4.7.0 |
| Streamlit | 1.52.2 | 1.68.0 |

Không sử dụng chung môi trường Python cho hai model.

---

## Khởi chạy hệ thống

### Development – E3

```powershell
.\run_development.cmd
```

Truy cập: http://localhost:8502/

Chọn **Phát triển** trong thanh điều hướng.

### Final – M4/E8

```powershell
.\run_dashboard.cmd
```

Truy cập: http://localhost:8501/

Chọn **Chính thức** trong thanh điều hướng.

### Dịch vụ và cổng

| Dịch vụ | Địa chỉ | Chức năng |
|---|---|---|
| Development | http://localhost:8502/ | Dự đoán giao dịch mô phỏng |
| Final | http://localhost:8501/ | Trình bày mô hình chính thức |

Hai ứng dụng có thể chạy đồng thời trên hai terminal độc lập.

Nhấn `Ctrl+C` trong terminal tương ứng để dừng ứng dụng.

### Sử dụng môi trường Python có sẵn

Nếu môi trường Python nằm ngoài repository, khai báo đường dẫn tương ứng trước khi chạy:

```powershell
$env:FRAUD_DEMO_E3_PYTHON = "C:\path\to\.venv-e3\Scripts\python.exe"

.\run_development.cmd
```

Hoặc:

```powershell
$env:FRAUD_DEMO_FINAL_PYTHON = "C:\path\to\.venv-final\Scripts\python.exe"

.\run_dashboard.cmd
```

Thay đường dẫn ví dụ bằng vị trí môi trường Python thực tế.

---

## Sử dụng

### Chế độ chính thức – M4

Sử dụng mô hình M4/E8 với 19 đặc trưng, được lựa chọn và khóa trước khi đánh giá trên Test.

| Chức năng | Mô tả |
|---|---|
| Tổng quan | Thống kê kết quả kiểm thử và ma trận nhầm lẫn |
| Phân tích giao dịch | Tra cứu điểm rủi ro và giải thích dự đoán |
| Quản lý cảnh báo | Tìm kiếm, lọc và rà soát cảnh báo |
| Hiệu quả mô hình | So sánh kết quả M1–M4 |
| Thông tin mô hình | Đặc trưng, ngưỡng và cấu hình |

Gói DP02 hỗ trợ giao thức demo cố định gồm 200 giao dịch. Các chức năng rà soát toàn bộ tập kiểm thử và truy cập dữ liệu cấp giao dịch cần thêm artifact và quyền truy cập tương ứng.

### Chế độ phát triển – E3

Sử dụng 9 đặc trưng cơ sở, hỗ trợ dự đoán trên dữ liệu mô phỏng.

| Chức năng | Mô tả |
|---|---|
| Tổng quan | Thống kê giao dịch minh họa |
| Phân tích giao dịch | Nhập giao dịch thủ công hoặc chọn mẫu có sẵn |
| Kiểm tra hàng loạt | Dự đoán từ tệp CSV |
| Tình huống mô phỏng | Minh họa các trường hợp giao dịch |
| Thông tin mô hình | Hiển thị cấu hình E3 |

### Đặc trưng đầu vào E3

| Đặc trưng | Ý nghĩa |
|---|---|
| `amt` | Số tiền giao dịch |
| `hour` | Giờ giao dịch |
| `day_of_week` | Ngày trong tuần |
| `month` | Tháng |
| `is_weekend` | Có phải cuối tuần hay không |
| `age_at_transaction` | Tuổi khách hàng |
| `merchant_distance_km` | Khoảng cách đến điểm bán |
| `merchant` | Điểm bán |
| `category` | Danh mục giao dịch |

### Cơ chế cảnh báo

Mô hình tính điểm rủi ro của từng giao dịch và so sánh với ngưỡng tương ứng.

- Điểm lớn hơn hoặc bằng ngưỡng: tạo cảnh báo.
- Điểm nhỏ hơn ngưỡng: không tạo cảnh báo.

| Mô hình | Ngưỡng |
|---|---:|
| E3 | 0,01640928 |
| M4/E8 | 0,22420934 |

Điểm mô hình chưa được hiệu chỉnh thành xác suất gian lận thực tế. Cảnh báo phục vụ rà soát và không phải kết luận chắc chắn về gian lận.

---

## Quy ước dữ liệu

Dự án sử dụng bộ dữ liệu Sparkov gồm 1.852.394 giao dịch mô phỏng, trong đó có 9.651 giao dịch gian lận.

### Phân chia dữ liệu

| Tập dữ liệu | Số giao dịch | Gian lận |
|---|---:|---:|
| Train | 1.037.340 | 5.968 |
| Validation | 259.335 | 1.538 |
| Test | 555.719 | 2.145 |
| Tổng cộng | 1.852.394 | 9.651 |

### Nguyên tắc

- `trans_num` là khóa định danh giao dịch.
- `is_fraud = 0`: giao dịch bình thường.
- `is_fraud = 1`: giao dịch gian lận.
- Chia dữ liệu theo thứ tự thời gian.
- Đặc trưng hành vi chỉ sử dụng lịch sử trước thời điểm giao dịch.
- Các phương pháp lấy mẫu lại chỉ áp dụng trên Train.
- Lựa chọn mô hình và ngưỡng trên Validation.
- Không sử dụng Test để điều chỉnh mô hình.
- Không công bố dữ liệu cấp giao dịch khi chưa được phê duyệt.
- Không thay đổi artifact, threshold hoặc manifest đã khóa tùy ý.

---

## Kiểm thử

Dự án sử dụng Pytest để kiểm tra các thành phần dữ liệu, đặc trưng, mô hình, đánh giá và ứng dụng.

### Kiểm thử Development

```powershell
.\.venv-e3\Scripts\python.exe -m pytest tests/test_streamlit_dashboard.py tests/test_dashboard_m4.py tests/test_dp_runtime.py tests/test_replay_review.py tests/test_sprint2_offline_demo.py -q
```

### Kiểm thử Final

```powershell
.\.venv-final\Scripts\python.exe -m pytest tests/test_dashboard_m4.py tests/test_dp_runtime.py tests/test_replay_review.py -q -rs
```

### Kết quả kiểm thử trước khi tích hợp bản cập nhật demo

| Môi trường | Passed | Skipped | Failed |
|---|---:|---:|---:|
| Development | 98 | 3 | 0 |
| Final | 5 | 4 | 0 |

Các trường hợp skipped liên quan đến artifact cục bộ, khả năng khôi phục dữ liệu hoặc quyền rà soát chưa được cấp.

Kết quả này không đại diện cho việc chạy lại toàn bộ bộ kiểm thử nghiên cứu trên phiên bản main.

---

## Quy trình đóng góp

### Phân công thành viên

| Thành viên | Thành phần phụ trách |
|---|---|
| Toàn | Data Engineering và System Integration |
| Trung | Feature Engineering |
| Tú | Machine Learning và Optimization |
| Tùng | Imbalanced Learning |
| Lê Anh Khoa | Evaluation |

### Quy trình phát triển

1. Tạo nhánh riêng cho chức năng cần phát triển.
2. Thực hiện thay đổi trong module phụ trách.
3. Bổ sung và chạy kiểm thử.
4. Commit với nội dung rõ ràng.
5. Tạo Pull Request để review.
6. Tích hợp vào main sau khi nhóm thống nhất.

Không commit môi trường ảo, thông tin xác thực, mô hình hoặc dữ liệu được quản lý riêng.

---

## Tài liệu

| Nội dung | Tài liệu |
|---|---|
| Quy ước dữ liệu | [Data Contract](docs/DATA_CONTRACT.md) |
| Tiền xử lý | [Data Preprocessing](docs/data_preprocessing_report.md) |
| Phân chia dữ liệu | [Split Report](docs/split_report.md) |
| Mô hình cơ sở | [ML Baseline](docs/SPRINT1_ML_BASELINE.md) |
| Đặc trưng hành vi | [Behavioral Features](docs/SPRINT2_ML_BEHAVIORAL.md) |
| Xử lý mất cân bằng | [Imbalanced Learning](docs/SPRINT2_IMBALANCE.md) |
| Tối ưu LightGBM | [Optimization Report](docs/lightgbm_optimization_report.md) |
| Giao thức demo | [Final Demo Protocol](docs/sprint2/DP02_FINAL_DEMO_PROTOCOL_V1_REPORT.md) |
| Bàn giao artifact | [Artifact Handoff](docs/sprint2/DP02_ARTIFACT_HANDOFF.md) |
| Kết quả thực nghiệm | [Evaluation Results](results/evaluation/sparkov/ablation/) |

---

## Tái lập thực nghiệm

Quy trình nghiên cứu đầy đủ yêu cầu dữ liệu Sparkov và môi trường nghiên cứu tương ứng, độc lập với gói demo.

| Giai đoạn | Mục đích |
|---|---|
| Data preprocessing | Kiểm tra và chuẩn hóa dữ liệu |
| Temporal split | Phân chia Train, Validation và Test |
| Feature engineering | Xây dựng baseline và behavioral features |
| Model training | Huấn luyện và so sánh các mô hình |
| Imbalanced learning | Đánh giá các chiến lược xử lý mất cân bằng |
| Model evaluation | So sánh M1–M4 và lựa chọn mô hình |
| Statistical analysis | Bootstrap, phân tích sai số và độ ổn định |
| Optimization | Feature ablation, sensitivity analysis và Optuna |

### Dữ liệu gốc

```text
data/raw/
├── fraudTrain.csv
└── fraudTest.csv
```

Dữ liệu cần được nhận từ nguồn hoặc kho lưu trữ đã được nhóm phê duyệt.

### Chạy thử pipeline demo bằng CLI

Development:

```powershell
.\.venv-e3\Scripts\python.exe -m app.cli demo --config configs/demo.yaml
```

Final:

```powershell
.\.venv-final\Scripts\python.exe -m app.cli demo --config configs/demo.yaml --mode final
```

Gói bàn giao DP02 chỉ cung cấp artifact cần cho demo. Các lệnh `app.cli validate` yêu cầu đầy đủ dữ liệu nghiên cứu và có thể bị BLOCKED khi chỉ cài gói demo.

Các cấu hình nghiên cứu được lưu tại `configs/`, báo cáo tại `docs/` và kết quả tại `results/`.

---

## Hướng nâng cấp

- Đánh giá mô hình trên dữ liệu giao dịch thực tế.
- Giảm cảnh báo sai và cải thiện khả năng phát hiện gian lận giá trị nhỏ.
- Hiệu chỉnh xác suất dự đoán.
- Lựa chọn ngưỡng dựa trên chi phí tài chính.
- Khai phá và cập nhật đặc trưng hành vi theo thời gian thực.
- Mở rộng khả năng dự đoán giao dịch mới bằng M4.
- Đánh giá hiệu năng và khả năng mở rộng hệ thống.

---

**Financial Fraud Detection — LightGBM · Behavioral Feature Engineering · Imbalanced Learning · Explainable AI**
