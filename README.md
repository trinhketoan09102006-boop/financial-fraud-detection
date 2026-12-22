# Khai phá hành vi khách hàng và phát hiện giao dịch tài chính gian lận bằng thuật toán LightGBM trên dữ liệu mất cân bằng

> **Status verified 2026-12-22:** DP-01 and the data contract PASS. Development E3 and Final M4/E8 are verified. The group approved Final Demo Protocol v1.0; `configs/demo.yaml` locks M4/E8, 19 behavioral features, validation threshold `0.22420933871803603`, and a 200-transaction manifest. The Final CLI demo processed 200/200. This is a fixed-manifest demo, not a holdout metrics report.

Dự án nghiên cứu khai phá hành vi khách hàng và phát hiện giao dịch tài chính gian lận trên bộ Sparkov Credit Card Transactions Fraud Detection bằng LightGBM trên dữ liệu mất cân bằng. Xử lý mất cân bằng là phương pháp bổ trợ. Dataset Sparkov là dữ liệu mô phỏng, không đại diện trực tiếp cho giao dịch ngân hàng thực.

Sprint 1 integrates data engineering, behavioral feature engineering, LR/RF/LightGBM baselines, imbalance adapters and evaluation. Sprint 2 includes the CLI and Streamlit dashboard. Development uses baseline E3; Final Mode uses M4/E8 and scores only the 200 transactions in approved Protocol v1.0.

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

### Trạng thái CLI đã kiểm tra tại máy này

`python -m app.cli status` currently finds the data/feature/evaluation artifacts, Development E3 handoff and Final M4/E8 handoff; `development_demo_configured: true`, `final_demo_ready: true`.

`python -m app.cli validate` PASS với split hash `aabb7d14153b48bc353dc84d25b624cce1b74f321edb74edfc6138ba08faf5b8`, 10 behavioral features và model/threshold contract PASS. Các test DP-02 liên quan Streamlit/CLI/offline demo được ghi trong `docs/sprint2/DP02_HANDOFF_READINESS.md`.

Development CLI demo in `DEVELOPMENT MODE - NOT FINAL MODEL`, ghi prediction CSV, summary và execution log dưới `results/sprint2/development/`. Console hiển thị model features theo config cùng score/threshold/decision. Output CSV dùng display sample ID thay vì transaction ID. Score là model score, chưa được calibration thành xác suất. Alerting theo contract `score >= threshold`.

## Streamlit offline dashboard

Use a dedicated environment for each model. E3 was serialized with scikit-learn 1.8.0; M4/E8 was serialized with scikit-learn 1.9.1. Do not install both model environments into one venv. The pinned demo requirement files record the versions used for the accepted runtimes; clean installation on another machine has not yet been verified.

```powershell
# Development E3
py -3.13 -m venv .venv-e3
.\.venv-e3\Scripts\python.exe -m pip install -r requirements-demo-e3.txt
.\.venv-e3\Scripts\python.exe -m pip check
.\.venv-e3\Scripts\python.exe -m streamlit run app/streamlit_app.py

# Final M4/E8 (separate environment)
py -3.13 -m venv .venv-final
.\.venv-final\Scripts\python.exe -m pip install -r requirements-demo-final.txt
.\.venv-final\Scripts\python.exe -m pip check
.\.venv-final\Scripts\python.exe -m streamlit run app/streamlit_app.py
```

Both model environments need the external artifacts described in [DP02_ARTIFACT_HANDOFF.md](docs/sprint2/DP02_ARTIFACT_HANDOFF.md) before their corresponding demo can run. `requirements.txt` remains the broad research environment; it is not the model-compatible demo lock.

The navy sidebar opens Overview, Transaction Analysis, Batch Detection, Demo Scenarios and Model Information. Overview can show one source at a time: fixed development samples, synthetic scenarios, or the latest batch in this session. Its alert rate is not called a fraud rate.

Transaction Analysis supports selecting an existing sample or manually entering a synthetic development transaction. Manual fields are built from the configured feature order and use the fitted model pipeline. Batch Detection provides a CSV template and a safe synthetic example; validate the preview before running detection. CSVs must contain `trans_num` followed by configured feature columns in exact model order, with unique IDs and complete finite model inputs. Target and sensitive fields are rejected. Behavioral models require valid precomputed past-only behavioral features; the UI does not generate them. Uploads are held in a temporary ignored folder and removed after scoring, including error paths. Prediction downloads omit transaction IDs and feature values.

Demo Scenarios displays three actual model outputs: normal, suspicious and near threshold. Near threshold is descriptive only and does not change the binary alert decision. Model Information is a model card with feature groups and expandable checksums/provenance. Final Mode is enabled only for the approved, checksum-pinned 200-row manifest. Final mode rejects uploads and synthetic scenarios and never falls back to the baseline.

The `Final` selector is available under the approved v1.0 protocol. It uses M4/E8 (`behavioral_v1`, oversampling, seed 42) with the validation-selected threshold `0.22420933871803603`; it accepts only the locked fixed test manifest. Development scenarios continue to use synthetic mock validation rows:

```powershell
python -m app.cli demo --config configs/demo_scenarios.yaml
```

Final mode never falls back to the baseline. The current configuration has the approved M4/E8 handoff, current split hash, checksum-pinned 200-row test manifest and explicit Protocol v1.0 approval. The validated command is:

Khi đã đủ điều kiện, kiểm tra cấu hình trước khi chạy demo.

```bat
python -m app.cli validate --mode final
python -m app.cli demo --config configs/demo.yaml --mode final
```

Final contracts were validated with `python -m app.cli validate --mode final`; the approved final demo was run with the command below. It scores only the fixed manifest rows and does not calculate test metrics or choose a model, strategy, or threshold. Do not replace the manifest or change the threshold.

## Quy ước dữ liệu

- **Khóa giao dịch.** Ghép bảng theo `trans_num` với quan hệ một-một. Loại mã định danh và nhãn `is_fraud` khỏi đầu vào mô hình.
- **Thời gian.** Dùng `trans_date_trans_time` để tạo `timestamp`. Các giao dịch trùng thời điểm được xử lý cùng nhau, tránh để một giao dịch nhìn thấy giao dịch khác cùng thời điểm.
- **Lịch sử.** Với mỗi thẻ, chỉ dùng giao dịch trước thời điểm đang xét. Cửa sổ độ dài `w` tại thời điểm `t` là `[t-w, t)`.
- **Tiền xử lý.** Học tham số điền giá trị thiếu, mã hóa và chuẩn hóa trên phần huấn luyện. Chỉ lấy mẫu lại trên phần này.
- **Đánh giá.** Cảnh báo khi `score >= threshold`. FPR thực tế có thể khác 1% trên dữ liệu mới. Không dùng test để chọn mô hình, đặc trưng, chiến lược lấy mẫu, siêu tham số hoặc ngưỡng.

- Sparkov là dataset mô phỏng; currency và timezone không được nguồn khai báo.
- Test split được giữ riêng; chưa có kết quả holdout test được xác minh.
- Development E3 and the group-approved Final M4/E8 handoff are kept separate; final inference uses only the Protocol v1.0 fixed manifest and does not report holdout metrics.
- Không có model binaries trong Git; model files/predictions sinh trong local ignored folders.
- Prediction CSV theo từng giao dịch đã có trong `results/imbalance/sparkov/`; rà soát quyền chia sẻ trước khi phát hành.
- `app/` has the offline CLI and dashboard for Development E3 and Final M4/E8; Final Mode accepts only the locked 200-transaction manifest under Protocol v1.0.
- Raw/LFS remote availability, clean-machine package installation và cross-machine artifact rebuild còn cần xác minh.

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

Raw CSVs are not downloaded automatically. Obtain them only through the data source or group-approved storage, then verify both SHA-256 values against `docs/data_manifest.json`. If normalized/split outputs are absent, rebuild only those stages with `python -m src.data.pipeline --stage preprocess` and `python -m src.data.pipeline --stage split --cutoff-policy nearest_row_count`; each command refuses to overwrite an existing output by default. Then run `python -m src.features.behavioral` and `python -m src.features.validate_behavioral`. Avoid `--force` unless an intentional rebuild has been reviewed. The complete DP-01 findings and current artifact status are in `docs/final/Toan_Data_Pipeline_Audit.md`.

These data commands do not recreate a fitted model. Model binaries and matching run metadata must come from the model owner or an approved artifact channel. `python -m app.cli validate` checks data and then the configured development model contract, so it returns non-zero when the data is valid but the model handoff is absent. Unit tests and synthetic E2E fixtures must not depend on ignored local model files.

Khi đã có đủ tệp mô hình, dự đoán và cấu hình gốc, dùng lệnh sau để kiểm tra tính toàn vẹn mà không tạo dự đoán mới.

```bat
python -m src.models.run_development_holdout --study-id lightgbm_extended_v1 --lock-sha256 315120c70709135fa53840aea3c447b347b71ed73a38c66a621fc7b101c04c7d --check-only
```

The production `final` block is locked and group-approved for Protocol v1.0. It binds the M4/E8 experiment, model, feature set/order, strategy, seed, split hash, model/config/threshold checksums, validation-selected threshold, fixed test-only manifest checksum, and protocol approval. The evaluator threshold provenance is `selected_on: validation`, matched to `threshold_source: validation`; the scoring rule is `score >= threshold`. Final demo scores only the approved 200 manifest rows and does not publish test metrics or tune the model.

## Hướng nâng cấp

At the 2026-12-20 documentation review, the checked-out branch was `main`, local `HEAD` was `1020d80f8e2152fc3c455c08f0177d90e9a4120c`, and the tracked working tree was clean before these documentation edits. Remote freshness was not fetched during this review; the `origin/main` tracking ref alone does not establish current GitHub state.

Sparkov là dữ liệu mô phỏng. Cần kiểm chứng trên dữ liệu thực trước khi suy rộng kết quả sang hoạt động ngân hàng.
