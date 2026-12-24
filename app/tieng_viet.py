import pandas as pd

CATEGORIES = dict(zip(
    "entertainment food_dining gas_transport grocery_net grocery_pos health_fitness home kids_pets misc_net misc_pos personal_care shopping_net shopping_pos travel".split(),
    "Giải trí|Ăn uống|Xăng và đi lại|Thực phẩm trực tuyến|Thực phẩm tại quầy|Sức khỏe|Gia đình|Trẻ em và thú cưng|Khác trực tuyến|Khác tại quầy|Chăm sóc cá nhân|Mua sắm trực tuyến|Mua sắm tại quầy|Du lịch".split("|")))


def fmt(x, digits=0):
    return f"{x:,.{digits}f}".translate(str.maketrans(",.", ".,"))


def pct(x):
    return fmt(x*100,2)+"%"


def dictionary():
    rows = [
        ("amt","Số tiền","Giá trị giao dịch","USD","Quy mô chi tiêu"),
        ("hour","Giờ","Giờ của giao dịch, 0–23","giờ","Nhịp trong ngày"),
        ("day_of_week","Thứ","Thứ hai = 0 đến chủ nhật = 6","ngày","Chu kỳ tuần"),
        ("month","Tháng","Tháng 1–12","tháng","Mùa vụ"),
        ("is_weekend","Cuối tuần","Thứ ≥ 5 theo mã thứ","0/1","Phân biệt ngày nghỉ"),
        ("age_at_transaction","Tuổi","Số giây từ ngày sinh / (365,2425 × 86.400)","năm","Bối cảnh độ tuổi"),
        ("merchant_distance_km","Khoảng cách","Haversine giữa hai tọa độ, R = 6.371,0088 km","km","Độ xa điểm bán"),
        *[(k,"Tần suất "+t,"Đếm trong [t − "+t+", t)","giao dịch","Phát hiện giao dịch dồn dập")
          for k,t in zip(["txn_count_1h","txn_count_24h","txn_count_7d"],["1 giờ","24 giờ","7 ngày"])],
        ("hist_amt_mean","Chi tiêu trung bình","Tổng tiền trước đó / n","USD","Mốc chi tiêu"),
        ("hist_amt_std","Độ lệch chuẩn","√(Σ(x − trung bình)² / n)","USD","Biến động chi tiêu"),
        ("amt_ratio","Tỷ số chi tiêu","Số tiền / trung bình khác 0","lần","Mức vượt thông lệ"),
        ("txn_recency","Khoảng nghỉ","t − thời điểm gần nhất trước t","giây","Tốc độ giao dịch"),
        ("is_new_merchant","Điểm bán mới","Chưa từng gặp điểm bán","0/1","Thay đổi nơi mua"),
        ("is_new_category","Danh mục mới","Chưa từng gặp danh mục","0/1","Thay đổi loại chi tiêu"),
        ("hour_deviation","Lệch giờ","Khoảng cách ngắn nhất tới trung bình vòng tròn 24 giờ","giờ","Lệch lịch sinh hoạt"),
        ("merchant","Điểm bán","Mã điểm bán gốc","định danh","Bối cảnh nơi mua"),
        ("category","Danh mục","Nhóm giao dịch gốc","phân loại","Bối cảnh chi tiêu")]
    d = pd.DataFrame(rows,columns=["Biến","Tên","Ý nghĩa và cách tính","Đơn vị","Vai trò"])
    d.insert(2,"Nhóm",["Cơ bản"]*7+["Hành vi"]*10+["Cơ bản"]*2)
    return d
"""Nhãn chỉ dùng ở lớp hiển thị. Không sửa dữ liệu đầu vào hoặc dự đoán."""
NHAN = {
    'Final':'Chính thức','Development':'Phát triển','FINAL MODE':'Mô hình chính thức',
    'DEVELOPMENT MODE - NOT FINAL MODEL':'Mô hình phát triển',
    'baseline_v1':'Cơ sở (v1)','behavioral_v1':'Hành vi (v1)','oversampling':'Tăng mẫu lớp thiểu số',
    'none':'Không lấy mẫu lại','validation':'Tập xác thực','test':'Tập kiểm thử',
    'synthetic_validation':'Xác thực mô phỏng','synthetic_validation_scenarios':'Kịch bản xác thực mô phỏng',
    'uploaded_batch':'Lô tải lên','batch session':'Lô trong phiên này','input order':'Thứ tự nhập',
    'sample_id':'Mã mẫu','trans_num':'Mã giao dịch','amount':'Số tiền ($)','model_id':'Mô hình',
    'feature_set':'Bộ đặc trưng','score':'Điểm rủi ro','threshold':'Ngưỡng','predicted_label':'Nhãn dự đoán',
    'alert_status':'Cảnh báo','split_context':'Tập dữ liệu','scenario':'Tình huống',
    'normal':'Bình thường','suspicious':'Đáng ngờ','near_threshold':'Sát ngưỡng',
    'FRAUD ALERT':'CẢNH BÁO GIAN LẬN','NO ALERT':'KHÔNG CẢNH BÁO','ALERT':'CÓ CẢNH BÁO',
    'ID':'Mã giao dịch','Score':'Điểm rủi ro','Threshold':'Ngưỡng','Above threshold':'Mức vượt ngưỡng',
    'Scenario':'Tình huống','Review':'Trạng thái rà soát','Rank':'Thứ hạng','Source':'Nguồn',
    'New':'Mới','In review':'Đang rà soát','Reviewed':'Đã rà soát','All':'Tất cả',
    'entertainment':'Giải trí','food_dining':'Ăn uống','gas_transport':'Nhiên liệu và đi lại',
    'grocery_net':'Tạp hóa trực tuyến','grocery_pos':'Tạp hóa tại cửa hàng','health_fitness':'Sức khỏe và thể thao',
    'home':'Gia dụng','kids_pets':'Trẻ em và thú cưng','misc_net':'Khác — trực tuyến',
    'misc_pos':'Khác — tại cửa hàng','personal_care':'Chăm sóc cá nhân','shopping_net':'Mua sắm trực tuyến',
    'shopping_pos':'Mua sắm tại cửa hàng','travel':'Du lịch','cold-start (chưa có lịch sử)':'Chưa có lịch sử',
    'unspecified':'Chưa xác định','lgbm':'LightGBM','LightGBM classifier pipeline':'Bộ phân loại LightGBM',
}

def vi(value):
    return NHAN.get(value, value) if isinstance(value, str) else value

def bang(frame, labels=None):
    data = frame.copy()
    for name in ('model_id','feature_set','alert_status','split_context','scenario','category','Scenario','Review'):
        if name in data:
            data[name] = data[name].map(vi)
    return data.rename(columns={**NHAN, **(labels or {})})

LABELS = {
    "amt": "Số tiền giao dịch ($)", "hour": "Giờ (0–23)", "day_of_week": "Thứ trong tuần",
    "month": "Tháng", "is_weekend": "Cuối tuần", "age_at_transaction": "Tuổi khách hàng (năm)",
    "merchant_distance_km": "Khoảng cách đến điểm bán (km)", "merchant": "Điểm bán",
    "category": "Danh mục", "txn_count_1h": "Số giao dịch trong 1 giờ",
    "txn_count_24h": "Số giao dịch trong 24 giờ", "txn_count_7d": "Số giao dịch trong 7 ngày",
    "hist_amt_mean": "Số tiền trung bình trước đây", "hist_amt_std": "Độ lệch chuẩn số tiền trước đây",
    "amt_ratio": "Tỷ số tiền giao dịch", "txn_recency": "Thời gian từ giao dịch gần nhất",
    "is_new_merchant": "Điểm bán mới", "is_new_category": "Danh mục mới",
    "hour_deviation": "Độ lệch giờ giao dịch",
}
DAYS = ("Thứ Hai", "Thứ Ba", "Thứ Tư", "Thứ Năm", "Thứ Sáu", "Thứ Bảy", "Chủ nhật")
MONTHS = ("Tháng 1", "Tháng 2", "Tháng 3", "Tháng 4", "Tháng 5", "Tháng 6", "Tháng 7",
          "Tháng 8", "Tháng 9", "Tháng 10", "Tháng 11", "Tháng 12")
