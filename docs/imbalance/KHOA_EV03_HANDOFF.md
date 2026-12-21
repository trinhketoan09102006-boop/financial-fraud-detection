# Bàn giao IM-04 cho Khoa (EV-03)

Tài liệu này tóm tắt gói kết quả tổng hợp xử lý mất cân bằng dữ liệu (**IM-01 → IM-04**) do Tùng bàn giao cho Khoa để ghép vào bảng đánh giá toàn nhóm (EV-03).

- **Seed:** `42`
- **Thư mục bàn giao:** `results/imbalance/im04_summary/`
- **Manifest checksums:** `results/imbalance/im04_summary/handoff_manifest_khoa.json`

## 1. Danh sách tệp bàn giao

| Tệp | Nội dung | Ghi chú khi ghép bảng EV-03 |
|---|---|---|
| `im04_unified_validation_comparison.csv` | So sánh `CW0–CW4`, `E7`, `E8` (`behavioral_v1_primary`) và `E3`, `E10` (`baseline_v1_reference`) trên Validation | Lọc theo `comparison_group` trước khi vẽ biểu đồ; không trộn `baseline_v1` chung mốc `behavioral_v1` |
| `im04_recall_fpr_tradeoff.csv` | Điểm vận hành `FPR ≤ 0.5%, 1.0%, 2.0%` và `fixed_0.50` cho `CW0–CW4`; riêng `E7/E8` chỉ có `fpr_le_1.0pct` | Các ô `N/A` của `E7/E8` là do IM-04 chạy chế độ chỉ đọc từ tóm tắt IM-02, không nội suy |
| `im04_locked_test_reference.csv` | Số liệu Test đã khóa của `M1–M4` kèm bootstrap 95% CI | **Chỉ dùng làm tham chiếu hậu nghiệm (`post_hoc_reference_only`)**, tuyệt đối không dùng chọn lại mô hình/ngưỡng |
| `im04_feature_gain_shift.csv` | Tỷ trọng gain (%) của 4 nhóm đặc trưng (`amt`, `behavioral_10`, `categorical`, `base_numeric_other`) cho `CW0–CW4` và `M2/M4` | Đã kiểm chứng cùng định nghĩa (`sum=100%`, `split=1400`, `CW0==M2`) |
| `01_class_weight_sensitivity.png` | Diễn biến Train/Val AP & dịch chuyển ngưỡng so với lý thuyết log-odds | Sparkov Validation, 150 dpi |
| `02_weight_vs_sampling_comparison.png` | So sánh AP và thời gian train giữa `CW0–CW4`, `E7`, `E8` | Đọc chú thích định nghĩa `train_seconds_comparable` |
| `03_recall_fpr_tradeoff.png` | Recall theo mức FPR và bùng nổ FP ở ngưỡng mặc định `t = 0.50` | Sparkov Validation, 150 dpi |
| `04_feature_gain_shift.png` | Biến động tỷ trọng gain giữa `amt` và `behavioral_10` | Sparkov Validation, 150 dpi |

## 2. Lưu ý quan trọng trước khi ghép

1. **Không dùng Test để chọn lại mô hình/ngưỡng:** Script IM-04 không hề đọc `data/splits/test.parquet` hay `data/features/behavioral_v1/test.parquet`.
2. **Định nghĩa thời gian train & thiếu `Train AP` của E7/E8:** Trong `im04_unified_validation_comparison.csv`, `CW0–CW4` đo trong phiên IM-03 với `prep_seconds` (`4.64s` dùng chung một lần) + `fit_seconds`, còn `E7/E8` lấy `train_seconds` từ `trainer.py` (gồm `prep + resample + fit`) ở phiên chạy trước (`E7 = 4.62s < 4.64s` phản ánh sai số đo giữa các phiên chạy). Chỉ dùng thời gian như bậc độ lớn tham khảo. Đồng thời, artifact khóa cũ của `E7/E8` không lưu `Train AP`.
3. **Quy ước `share_b_better` (`src/evaluation/stats.py`):** Với `FPR`, giá trị thấp hơn là tốt hơn (`d < 0`); với `AP`, `Recall` và `Precision`, giá trị cao hơn là tốt hơn (`d > 0`).
4. **Không có file `.joblib` hoặc prediction CSV nặng** trong gói bàn giao; mọi kiểm chứng toàn vẹn dùng SHA-256 trong `handoff_manifest_khoa.json`.

## 3. Lệnh tái lập và kiểm chứng

```powershell
.\.venv\Scripts\python.exe -m src.imbalance.summarize_im04
.\.venv\Scripts\python.exe -m pytest tests/test_im04_summary.py tests/test_class_weight_sensitivity.py tests/test_imbalance_analysis.py tests/test_imbalance.py -v
```
