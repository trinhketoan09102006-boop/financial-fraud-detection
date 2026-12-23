# Khai phá hành vi khách hàng và phát hiện giao dịch tài chính gian lận bằng thuật toán LightGBM trên dữ liệu mất cân bằng

![Python](https://img.shields.io/badge/Python-3.13-blue)
![LightGBM](https://img.shields.io/badge/Model-LightGBM-green)
![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit-red)
![Dataset](https://img.shields.io/badge/Dataset-Sparkov-orange)
![Tests](https://img.shields.io/badge/Tests-326%20passed-brightgreen)

Dự án nghiên cứu phát hiện giao dịch tài chính gian lận bằng LightGBM, kết hợp khai phá đặc trưng hành vi khách hàng và các phương pháp xử lý mất cân bằng dữ liệu trên bộ dữ liệu Sparkov.

Hệ thống bao gồm quy trình xử lý dữ liệu, xây dựng đặc trưng, huấn luyện, đánh giá mô hình và ứng dụng Streamlit hỗ trợ phân tích giao dịch, quản lý cảnh báo và giải thích dự đoán bằng TreeSHAP.

## Mục lục

- [Kiến trúc](#kiến-trúc)
- [Trạng thái dự án](#trạng-thái-dự-án)
- [Cấu trúc thư mục](#cấu-trúc-thư-mục)
- [Cài đặt](#cài-đặt)
- [Khởi chạy hệ thống](#khởi-chạy-hệ-thống)
- [Sử dụng](#sử-dụng)
- [Quy ước dữ liệu](#quy-ước-dữ-liệu)
- [Kiểm thử và CI](#kiểm-thử-và-ci)
- [Quy trình đóng góp](#quy-trình-đóng-góp)
- [Tài liệu](#tài-liệu)
- [Tái lập thực nghiệm](#tái-lập-thực-nghiệm)
- [Hướng nâng cấp](#hướng-nâng-cấp)

## Kiến trúc

```mermaid
flowchart TD
    A[Sparkov Dataset] --> B[Tiền xử lý dữ liệu]
    B --> C[Phân chia theo thời gian]
    C --> D[Đặc trưng cơ sở]
    C --> E[Đặc trưng hành vi]
    D --> F[Huấn luyện mô hình]
    E --> F
    F --> G[Xử lý mất cân bằng trên Train và thực nghiệm]
    G --> H[Lựa chọn mô hình và ngưỡng]
    H --> I[Đánh giá trên Test]
    I --> J[Ứng dụng Streamlit]
    J --> K[Phân tích giao dịch]
    J --> L[Quản lý cảnh báo]
    J --> M[Giải thích TreeSHAP]
```

### Công nghệ sử dụng

| Thành phần | Công nghệ |
|---|---|
| Ngôn ngữ lập trình | Python |
| Xử lý dữ liệu | pandas, NumPy, PyArrow |
| Học máy | scikit-learn, LightGBM |
| Xử lý mất cân bằng | imbalanced-learn |
| Tối ưu siêu tham số | Optuna |
| Giải thích mô hình | TreeSHAP |
| Giao diện | Streamlit |
| Trực quan hóa | Altair, Matplotlib |
| Lưu trạng thái rà soát | SQLite |
| Kiểm thử | Pytest |
| Quản lý mã nguồn | Git, GitHub |

## Trạng thái dự án

- [x] Kiểm tra và tiền xử lý dữ liệu Sparkov.
- [x] Phân chia dữ liệu theo thứ tự thời gian.
- [x] Xây dựng 9 đặc trưng cơ sở và 10 đặc trưng hành vi.
- [x] Thực nghiệm Logistic Regression, Random Forest và LightGBM.
- [x] Nghiên cứu các phương pháp xử lý mất cân bằng dữ liệu.
- [x] Đánh giá và so sánh bốn cấu hình M1–M4.
- [x] Lựa chọn và khóa mô hình chính thức M4/E8.
- [x] Nghiên cứu mở rộng và tối ưu LightGBM bằng Optuna.
- [x] Triển khai ứng dụng Streamlit.
- [x] Phân tích giao dịch và giải thích TreeSHAP trong phạm vi được phê duyệt.
- [x] Quản lý cảnh báo, tìm kiếm, lọc và xuất CSV.
- [x] Lưu trạng thái rà soát bằng SQLite.
- [x] Kiểm thử và nghiệm thu hệ thống.

### Kết quả thực nghiệm

| Mô hình | Cấu hình | PR-AUC (AP) | Precision | Recall | F1-score |
|---|---|---:|---:|---:|---:|
| M1 – E3 | Baseline | 0,8301 | 27,80% | 91,79% | 42,67% |
| M2 – E6 | Behavioral | 0,8445 | **29,32%** | **93,19%** | **44,60%** |
| M3 – E10 | Baseline + Oversampling | 0,8213 | 28,04% | 92,45% | 43,03% |
| **M4 – E8** | **Behavioral + Oversampling** | **0,8557** | 28,24% | 92,96% | 43,32% |

M4/E8 là mô hình chính thức được lựa chọn trên tập Validation, sử dụng 19 đặc trưng và phương pháp Oversampling.

Kết quả M4 trên 555.719 giao dịch kiểm thử:

| Chỉ số | Kết quả |
|---|---:|
| Giao dịch gian lận thực tế | 2.145 |
| Tổng cảnh báo | 7.061 |
| Phát hiện đúng (TP) | 1.994 |
| Cảnh báo sai (FP) | 5.067 |
| Nhận diện đúng giao dịch bình thường (TN) | 548.507 |
| Gian lận bị bỏ sót (FN) | 151 |
| PR-AUC (AP) | 0,8557 |
| Ngưỡng cảnh báo | 0,22420934 |

## Cấu trúc thư mục

```text
financial-fraud-detection/
├── app/                       # CLI và ứng dụng Streamlit
├── src/
│   ├── data/                  # Kiểm tra và xử lý dữ liệu
│   ├── features/              # Khai phá đặc trưng hành vi
│   ├── models/                # Huấn luyện và tối ưu mô hình
│   ├── imbalance/             # Xử lý mất cân bằng
│   └── evaluation/            # Đánh giá và phân tích sai số
├── configs/                   # Cấu hình thực nghiệm
├── data/
│   ├── raw/                   # Dữ liệu gốc
│   ├── processed/             # Dữ liệu đã chuẩn hóa
│   ├── splits/                # Train, Validation, Test
│   ├── features/              # Dữ liệu đặc trưng
│   └── samples/               # Dữ liệu minh họa
├── artifacts/                 # Mô hình và metadata
├── results/                   # Kết quả thực nghiệm
├── notebooks/                 # Notebook phân tích dữ liệu
├── tests/                     # Kiểm thử tự động
├── docs/                      # Tài liệu kỹ thuật và bàn giao
├── requirements.txt
├── requirements-demo-e3.txt
├── requirements-demo-final.txt
├── run_dashboard.cmd
├── run_development.cmd
└── README.md
```

## Cài đặt

### Yêu cầu hệ thống

- Python 3.13.
- Git.
- Bộ dữ liệu và mô hình tương ứng từ gói bàn giao của nhóm.

### Clone repository

```bash
git clone https://github.com/trinhketoan09102006-boop/financial-fraud-detection.git
cd financial-fraud-detection
```

Sử dụng phiên bản hoặc nhánh chứa ứng dụng đã được nhóm bàn giao.

### Tạo môi trường ảo

```powershell
py -3.13 -m venv .venv-final
py -3.13 -m venv .venv-e3
```

### Cài đặt thư viện

```powershell
.\.venv-final\Scripts\python.exe -m pip install -r requirements-demo-final.txt

.\.venv-e3\Scripts\python.exe -m pip install -r requirements-demo-e3.txt
```

Hai môi trường sử dụng phiên bản scikit-learn riêng để đảm bảo khả năng tương thích với mô hình đã huấn luyện.

| Thành phần | Final | Development |
|---|---|---|
| Python | 3.13 | 3.13 |
| scikit-learn | 1.9.1 | 1.8.0 |
| Streamlit | 1.68.0 | 1.52.2 |

Bổ sung và xác minh các artifact cần thiết theo tài liệu bàn giao DP-02 trước khi khởi chạy.

## Khởi chạy hệ thống

### Chế độ chính thức – M4

```powershell
.\run_dashboard.cmd
```

Truy cập: http://localhost:8501/

### Chế độ phát triển – E3

```powershell
.\run_development.cmd
```

Truy cập: http://localhost:8502/

Hai ứng dụng có thể hoạt động đồng thời trên các môi trường Python độc lập.

## Sử dụng

### Chế độ chính thức

Chế độ Final sử dụng mô hình M4/E8 đã khóa để trình bày kết quả nghiên cứu.

| Trang | Chức năng |
|---|---|
| Tổng quan | Thống kê toàn bộ tập kiểm thử, biểu đồ và ma trận nhầm lẫn |
| Phân tích giao dịch | Tra cứu điểm rủi ro, nhãn thực tế, TP/FP/TN/FN và giải thích dự đoán trong phạm vi được phê duyệt |
| Quản lý cảnh báo | Hiển thị 7.061 cảnh báo, tìm kiếm, lọc, phân trang và xuất CSV |
| Hiệu quả mô hình | So sánh M1–M4 và trực quan hóa kết quả thực nghiệm |
| Thông tin mô hình | Đặc trưng, siêu tham số, ngưỡng và cấu hình |

### Chế độ phát triển

Chế độ Development sử dụng mô hình E3 với 9 đặc trưng cơ sở, hỗ trợ:

- Nhập giao dịch thủ công.
- Dự đoán giao dịch mới.
- Tải tệp CSV và dự đoán hàng loạt.
- Các tình huống giao dịch mô phỏng.
- Giải thích dự đoán bằng TreeSHAP.

## Quy ước dữ liệu

Dự án sử dụng bộ dữ liệu Sparkov gồm 1.852.394 giao dịch mô phỏng.

### Phân chia dữ liệu

| Tập | Số giao dịch | Giao dịch gian lận |
|---|---:|---:|
| Train | 1.037.340 | 5.968 |
| Validation | 259.335 | 1.538 |
| Test | 555.719 | 2.145 |

### Các nguyên tắc

- `trans_num` là khóa định danh duy nhất của giao dịch.
- `is_fraud = 0` biểu thị giao dịch bình thường.
- `is_fraud = 1` biểu thị giao dịch gian lận.
- Dữ liệu được phân chia theo thứ tự thời gian.
- Đặc trưng hành vi chỉ sử dụng lịch sử trước thời điểm giao dịch.
- Các phương pháp lấy mẫu lại chỉ được áp dụng trên Train.
- Ngưỡng cảnh báo được lựa chọn trên Validation.
- Mô hình và ngưỡng được khóa trước khi đánh giá Test.
- Điểm rủi ro chưa được hiệu chỉnh thành xác suất gian lận thực tế.
- Dữ liệu dự đoán tái lập được ghi rõ nguồn gốc và xác minh trước khi sử dụng.
- Dữ liệu cục bộ và mã giao dịch gốc không được đưa vào tệp xuất công khai.

## Kiểm thử và CI

Dự án sử dụng Pytest để kiểm tra các mô-đun xử lý dữ liệu, xây dựng đặc trưng, huấn luyện, đánh giá và tích hợp ứng dụng.

```bash
python -m pytest -q
```

Kết quả kiểm thử mới nhất theo báo cáo nghiệm thu:

```text
326 passed
5 subtests passed
0 failed
```

Các thay đổi mã nguồn cần vượt qua kiểm thử liên quan trước khi được tích hợp vào nhánh chính.

## Quy trình đóng góp

### Phân công thành viên

| Thành viên | Module | Vai trò |
|---|---|---|
| Toàn | `src/data/`, `app/` | Data Engineering và System Integration |
| Trung | `src/features/` | Feature Engineering |
| Tú | `src/models/` | Machine Learning và Optimization |
| Tùng | `src/imbalance/` | Imbalanced Learning |
| Lê Anh Khoa | `src/evaluation/` | Evaluation |

### Quy trình đề xuất

1. Tạo nhánh riêng cho chức năng cần phát triển.
2. Thực hiện thay đổi trong module phụ trách.
3. Bổ sung và chạy kiểm thử.
4. Commit với nội dung rõ ràng.
5. Tạo Pull Request để các thành viên đánh giá.
6. Tích hợp sau khi thống nhất kết quả.

Giữ nguyên dữ liệu gốc, mô hình đã khóa, ngưỡng cảnh báo và kết quả thực nghiệm chính thức. Các thay đổi liên quan đến những thành phần này cần được nhóm thống nhất.

## Tài liệu

| Tài liệu | Đường dẫn |
|---|---|
| Quy ước dữ liệu | [Data Contract](docs/DATA_CONTRACT.md) |
| Tiền xử lý dữ liệu | [Data Preprocessing](docs/data_preprocessing_report.md) |
| Phân chia dữ liệu | [Split Report](docs/split_report.md) |
| Thực nghiệm mô hình cơ sở | [ML Baseline](docs/SPRINT1_ML_BASELINE.md) |
| Đặc trưng hành vi | [Behavioral Features](docs/SPRINT2_ML_BEHAVIORAL.md) |
| Xử lý mất cân bằng | [Imbalanced Learning](docs/SPRINT2_IMBALANCE.md) |
| Nghiên cứu mở rộng LightGBM | [Optimization Report](docs/lightgbm_optimization_report.md) |
| Giao thức demo chính thức | [Final Demo Protocol](docs/sprint2/DP02_FINAL_DEMO_PROTOCOL_V1_REPORT.md) |
| Hướng dẫn ứng dụng | [Dashboard Documentation](docs/dashboard/README.md) |

## Tái lập thực nghiệm

Quy trình thực nghiệm chính:

1. Kiểm tra và chuẩn hóa dữ liệu Sparkov.
2. Phân chia Train, Validation và Test.
3. Xây dựng đặc trưng Baseline và Behavioral.
4. Huấn luyện các mô hình E1–E10.
5. Thực nghiệm các phương pháp xử lý mất cân bằng.
6. Lựa chọn mô hình và ngưỡng trên Validation.
7. Khóa cấu hình và đánh giá trên Test.
8. Phân tích kết quả, kiểm định thống kê và sai số.

Cấu hình thực nghiệm được lưu trong `configs/`. Kết quả chính thức được lưu tại:

```text
results/evaluation/sparkov/ablation/
├── lock.json
├── validation/
├── test/
└── error_analysis/
```

Các nghiên cứu mở rộng về đặc trưng, độ nhạy siêu tham số, Optuna và cửa sổ thời gian sử dụng giao thức đánh giá riêng, được trình bày trong tài liệu nghiên cứu LightGBM.

Cần tuân thủ quy trình bàn giao khi tái lập các thực nghiệm đã khóa để bảo toàn tính toàn vẹn và khả năng so sánh kết quả.

## Hướng nâng cấp

- Đánh giá trên dữ liệu giao dịch tài chính thực tế.
- Cải thiện khả năng phát hiện gian lận giá trị nhỏ.
- Giảm số lượng cảnh báo sai.
- Hiệu chỉnh xác suất dự đoán.
- Nghiên cứu lựa chọn ngưỡng theo chi phí tài chính.
- Xây dựng hệ thống quản lý đặc trưng hành vi theo thời gian thực.
- Mở rộng khả năng dự đoán giao dịch mới bằng M4.
- Mở rộng giải thích TreeSHAP trong phạm vi dữ liệu được phê duyệt.
- Đánh giá hiệu năng và khả năng triển khai trên quy mô lớn.

---

**Financial Fraud Detection | LightGBM | Behavioral Feature Engineering | Imbalanced Learning | Explainable AI**
