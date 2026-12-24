import json
import altair as alt
import pandas as pd
import streamlit as st
import yaml
from app import demo_insights as data
from app import alert_management as alerts
from app.tieng_viet import fmt, pct, dictionary, CATEGORIES

PAGES = ["Tổng quan","Phân tích giao dịch","Quản lý cảnh báo","Hiệu quả mô hình","Thông tin mô hình"]
SOURCE = "ablation_test.csv · Sparkov · toàn bộ tập kiểm thử"
COLORS = ["#087e8b","#cc414d","#e69526","#52678c"]


def cards(items):
    for col,(label,value) in zip(st.columns(len(items)),items):
        col.metric(label,value,border=True)


def bars(title, frame, group, metric, series, note, source=SOURCE):
    st.markdown("#### "+title)
    enc = dict(x=alt.X(metric+":Q",scale=alt.Scale(zero=True)),
               y=alt.Y(group+":N",sort=None,axis=alt.Axis(labelLimit=190)),
               color=alt.Color(series+":N",scale=alt.Scale(range=COLORS),sort=None),
               tooltip=list(dict.fromkeys([group+":N",series+":N",metric+":Q"])))
    if series!=group and frame[series].nunique()>1:
        enc["yOffset"]=series+":N"
    elif series==group:
        enc["color"]=alt.Color(series+":N",scale=alt.Scale(range=COLORS),sort=None,legend=None)
    chart=alt.Chart(frame).mark_bar(cornerRadiusEnd=4).encode(**enc)
    st.altair_chart(chart.properties(height=max(110,24*len(frame))),width="stretch")
    st.caption(note+" · "+source)


def matrix(key,r):
    st.markdown("#### Ma trận nhầm lẫn · "+key)
    d=pd.DataFrame([("Bình thường","Không","TN",r.tn),("Bình thường","Có","FP",r.fp),
                    ("Gian lận","Không","FN",r.fn),("Gian lận","Có","TP",r.tp)],
                   columns=["Thực tế","Cảnh báo","Loại","Giao dịch"])
    d["Ô"]=d["Loại"]+"  "+d["Giao dịch"].map(fmt)
    base=alt.Chart(d).encode(x=alt.X("Cảnh báo:N",sort=None,axis=alt.Axis(labelAngle=0)),
                             y="Thực tế:N",tooltip=["Thực tế","Cảnh báo","Loại","Giao dịch"])
    rect=base.mark_rect(cornerRadius=5).encode(color=alt.Color("Loại:N",legend=None,
            scale=alt.Scale(domain=["TP","TN","FP","FN"],range=["#087e8b","#247854","#b45309","#bd3343"])))
    st.altair_chart((rect+base.mark_text(color="white",fontSize=15).encode(text="Ô")).properties(height=150),width="stretch")
    st.caption("Xanh là dự đoán đúng, cam là báo sai, đỏ là bỏ sót · "+SOURCE)


def unavailable():
    if data.REPLAY.exists():
        st.info("Bản tái lập M4/E8 chưa được mở cho rà soát và xuất từng dòng. Cần xác minh nguồn và phạm vi sử dụng.")
    elif data.PRED.exists():
        st.warning("Có M4_test.csv nhưng thiếu bằng chứng nguồn gốc và phê duyệt hiển thị từng dòng. Đã khóa truy cập.")
    else:
        st.info("Thiếu M4_test.csv đã xác minh. Chưa thể hiển thị phân bố điểm, danh sách và trạng thái rà soát từng giao dịch.")


def overview(r,b,rows):
    st.title("HỆ THỐNG PHÁT HIỆN GIAN LẬN GIAO DỊCH TÀI CHÍNH")
    st.write("Mô hình M4 – LightGBM | Bộ dữ liệu Sparkov | Kết quả kiểm thử chính thức")
    cards([("Tổng số giao dịch",fmt(r.n)),("Giao dịch gian lận thực tế",fmt(r.n_fraud)),
           ("Tổng số cảnh báo",fmt(r.tp+r.fp)),("Tỷ lệ cảnh báo",pct(r.alert_rate))])
    cards([("Phát hiện đúng (TP)",fmt(r.tp)),("Cảnh báo sai (FP)",fmt(r.fp)),
           ("Bỏ sót (FN)",fmt(r.fn)),("Tỷ lệ phát hiện (Recall)",pct(r.recall))])
    st.caption(f"Không cảnh báo · {fmt(r.tn+r.fn)}  |  {SOURCE} · SHA-256 đã đối chiếu")
    st.success(f"M4 – E8 · LightGBM · {len(b['feature_order'])} đặc trưng cơ bản và hành vi · Oversampling · Ngưỡng đã khóa ≥ {fmt(r.threshold,8)}")
    left,right=st.columns(2)
    for col,title,labels,values,note in [
        (left,"Nhãn thực tế",["Bình thường","Gian lận"],[r.n-r.n_fraud,r.n_fraud],"Tỷ lệ gian lận "+pct(r.fraud_rate)),
        (right,"Cơ cấu cảnh báo",["Đúng (TP)","Sai (FP)"],[r.tp,r.fp],"Tỷ lệ đúng trong cảnh báo "+pct(r.precision))]:
        with col:
            d=pd.DataFrame({"Loại":labels,"Giao dịch":values})
            d["Loại"]+=" · "+(d["Giao dịch"]/sum(values)).map(pct)
            bars(title,d,"Loại","Giao dịch","Loại",note)
    left,right=st.columns(2)
    for col,key,label in [(left,"hour","Khung giờ"),(right,"category","Danh mục")]:
        with col:
            try:
                s=data.segments(key,r)
                d=pd.DataFrame({label:s.segment.replace(CATEGORIES),"Cảnh báo":s.alerts})
                if key=="category":
                    d=d.sort_values("Cảnh báo",ascending=False)
                d["Mô hình"]="M4"
                bars("Cảnh báo theo "+label.lower(),d,label,"Cảnh báo","Mô hình",
                     "Số lượt vượt hoặc bằng ngưỡng, bao gồm cả cảnh báo sai","segments.csv · M4 · toàn bộ tập kiểm thử")
            except (OSError,KeyError,ValueError):
                st.warning("Không xác minh được phân nhóm theo "+label.lower())
            if key=="hour":
                matrix("M4",r)
    st.subheader("Phân bố điểm rủi ro")
    if data.REPLAY.is_file():
        st.caption(alerts.SOURCE+" Các KPI phía trên lấy từ báo cáo gốc.")
    if rows is None:
        unavailable()
    else:
        import numpy as np
        count,edges=np.histogram(rows["Điểm"],bins=40,range=(0,1))
        hist=pd.DataFrame({"Từ":edges[:-1],"Đến":edges[1:],"Giao dịch":count})
        bar=alt.Chart(hist).mark_bar(color=COLORS[0]).encode(
            x=alt.X("Từ:Q",title="Điểm rủi ro"),x2="Đến:Q",
            y=alt.Y("Giao dịch:Q",scale=alt.Scale(zero=True)),y2=alt.datum(0),
            tooltip=["Từ","Đến","Giao dịch"])
        rule=alt.Chart(pd.DataFrame({"Ngưỡng":[r.threshold]})).mark_rule(color="#dc7300").encode(x="Ngưỡng:Q",tooltip=["Ngưỡng"])
        st.altair_chart(bar+rule,width="stretch")
        st.caption("Cột xanh đếm giao dịch, đường cam là ngưỡng khóa · M4_test.csv · toàn bộ tập kiểm thử")


def performance(df):
    st.title(PAGES[3])
    st.write("M4 – E8 là mô hình chính thức. Cả bốn cấu hình dùng LightGBM.")
    fields="experiment_id feature_set strategy pr_auc roc_auc precision recall f1 fpr tp tn fp fn threshold".split()
    t=df[fields].copy()
    t["feature_set"]=t.feature_set.map({"baseline_v1":"Cơ bản","behavioral_v1":"Hành vi"})
    t["strategy"]=t.strategy.replace({"none":"Không lấy mẫu lại","oversampling":"Oversampling"})
    for k in fields[3:]:
        t[k]=t[k].map(pct if k in ["precision","recall","f1","fpr"] else
                      lambda x:fmt(x,8 if k=="threshold" else 4 if k.endswith("auc") else 0))
    t.columns="Thí nghiệm|Đặc trưng|Lấy mẫu|PR-AUC (AP)|ROC-AUC|Precision|Recall|F1-score|FPR|TP|TN|FP|FN|Ngưỡng".split("|")
    t.index.name="Mô hình"
    st.dataframe(t.style.set_properties(subset=pd.IndexSlice[["M4"],:],**{"background-color":"#cff4eb"}))
    st.caption(SOURCE)
    for keys,names,unit,note in [
        (["pr_auc"],["PR-AUC"],"AP","Khả năng xếp hạng gian lận"),
        (["precision","recall","f1"],["Precision","Recall","F1-score"],"Điểm (0–1)","Độ chính xác của cảnh báo và khả năng phát hiện"),
        (["fp","fn"],["FP","FN"],"Giao dịch","FP tăng khối lượng rà soát, FN là gian lận bị bỏ sót")]:
        d=df[keys].copy()
        d.columns=names
        d=d.rename_axis("Mô hình").reset_index().melt("Mô hình",var_name="Chỉ số",value_name=unit)
        bars("So sánh "+" · ".join(names),d,"Mô hình",unit,"Chỉ số",note)
    st.subheader("Thay đổi giữa các cấu hình")
    comparisons=[]
    for a,b,why in [(1,2,"Hành vi"),(3,4,"Hành vi"),(1,3,"Oversampling"),(2,4,"Oversampling"),(1,4,"Kết hợp")]:
        delta=df.select_dtypes("number").loc[f"M{b}"]-df.select_dtypes("number").loc[f"M{a}"]
        label=f"M{a} → M{b} · {why}"
        comparisons.append((label,100*delta.pr_auc))
        st.write(f"**{label}** · AP {fmt(delta.pr_auc,5)} · Precision {fmt(100*delta.precision,2)} và Recall {fmt(100*delta.recall,2)} điểm phần trăm · FP {int(delta.fp):+} · FN {int(delta.fn):+}")
    bars("Chênh lệch AP",pd.DataFrame(comparisons,columns=["So sánh","Điểm phần trăm"]),
         "So sánh","Điểm phần trăm","So sánh","Giá trị âm biểu thị giảm")
    st.write(f"Trên tập xác thực, {df.validation_pr_auc.idxmax()} có AP cao nhất trong bốn cấu hình. "
             f"Trên tập kiểm thử, {df.precision.idxmax()} đạt Precision cao nhất và {df.recall.idxmax()} đạt Recall cao nhất. "
             "Các kết quả kiểm thử chỉ dùng để báo cáo. Mỗi cấu hình có ngưỡng riêng.")
    for i,col in enumerate(st.columns(2)):
        with col:
            for key in df.index[i::2]:
                matrix(key,df.loc[key])
    try:
        g=pd.read_csv(data.GAIN)
        g=g[g.config=="M4"].sort_values("gain_share",ascending=False)
        names=dictionary().set_index("Biến")["Tên"]
        data.require(set(g.feature)==set(names.index) and abs(g.gain_share.sum()-1)<1e-6)
        bars("Tầm quan trọng của đặc trưng",pd.DataFrame({"Đặc trưng":g.feature.map(names),
             "Tỷ trọng (%)":100*g.gain_share,"Mô hình":"M4"}),"Đặc trưng","Tỷ trọng (%)","Mô hình",
             "Tỷ trọng cải thiện khi chia nút, không thể hiện quan hệ nhân quả","feature_importance.csv · M4")
    except (OSError,ValueError,KeyError):
        st.warning("Không xác minh được bảng tầm quan trọng.")
    with st.expander("Đường cong Precision–Recall đã công bố"):
        image=data.BASE/"test/pr_curves_test.png"
        if image.is_file():
            st.image(str(image),caption="Ảnh gốc · Precision theo Recall trên tập kiểm thử · pr_curves_test.png")
    with st.expander("Cách đọc chỉ số"):
        for name,formula,meaning in [
            ("Precision","TP/(TP+FP)","Tỷ lệ đúng trong cảnh báo"),
            ("Recall","TP/(TP+FN)","Tỷ lệ gian lận được phát hiện"),
            ("F1",r"2 \times Precision \times Recall/(Precision+Recall)","Trung bình điều hòa"),
            ("FPR","FP/(FP+TN)","Tỷ lệ báo sai trong giao dịch bình thường"),
            ("Accuracy","(TP+TN)/(TP+TN+FP+FN)","Tỷ lệ dự đoán đúng"),
            ("Alert Rate","(TP+FP)/N","Tỷ lệ cảnh báo"),
            ("Fraud Rate","(TP+FN)/N","Tỷ lệ gian lận thực tế")]:
            st.write(meaning)
            st.latex(r"\text{"+name+"}="+formula)
        st.write("N là tổng số giao dịch. TN là giao dịch bình thường không bị cảnh báo. PR-AUC ở đây dùng AP, trung bình Precision có trọng số theo mức tăng Recall. AP tập trung vào lớp gian lận hiếm, trong khi Accuracy có thể cao chỉ nhờ lớp bình thường. ROC-AUC đo khả năng xếp gian lận cao hơn giao dịch bình thường. Ngưỡng là điểm tối thiểu để cảnh báo. Hạ ngưỡng có thể tăng Recall và giảm Precision.")

def final_page(config,page):
    from app.sample_view import analysis
    b=config["final"]
    df,lock=data.report(b)
    r=df.loc["M4"]
    rows=alerts.rows(r,lock,b) if page in PAGES[:3] else None
    if page!=PAGES[0] and rows is not None:
        if "Mã" not in rows:
            rows=None
        elif data.REPLAY.exists():
            st.caption(alerts.SOURCE+" Mã giao dịch đã được ẩn danh.")
    if page==PAGES[0]:
        overview(r,b,rows)
    elif page==PAGES[1]:
        if rows is not None and st.radio("Nguồn",["Minh họa DP-02","Kiểm thử M4 tái lập"],horizontal=True,key="source_m4")=="Kiểm thử M4 tái lập":
            alerts.browse(rows)
        else:
            analysis(config,r.threshold)
    elif page==PAGES[2]:
        st.title(page)
        cards([("Tổng số cảnh báo",fmt(r.tp+r.fp)),("Đúng (TP)",fmt(r.tp)),
               ("Sai (FP)",fmt(r.fp)),("Precision",pct(r.precision))])
        st.caption(SOURCE)
        if rows is None:
            unavailable()
            st.write("Giao thức DP-02 chỉ duyệt mẫu minh họa. Không suy ra trạng thái rà soát từ nhãn thực tế.")
        else:
            alerts.browse(rows,alerts=True)
        matrix("M4",r)
    elif page==PAGES[3]:
        performance(df)
    else:
        st.title(page)
        st.subheader("M4 – E8 · LightGBM")
        st.write(f"Sparkov là dữ liệu mô phỏng. Tập kiểm thử gồm {fmt(r.n)} giao dịch. Hạt giống ngẫu nhiên {b['seed']}.")
        st.subheader("Đặc trưng cơ bản và hành vi")
        d=dictionary()
        data.require(d["Biến"].tolist()==b["feature_order"])
        st.dataframe(d,hide_index=True,height=420)
        st.caption("Lịch sử theo thẻ chỉ tính trước thời điểm t, loại các giao dịch đồng thời. Khi chưa có lịch sử, số đếm bằng 0, điểm bán và danh mục được coi là mới. Thống kê chưa xác định, tỷ số có mẫu bằng 0 và độ lệch giờ khi độ dài trung bình vòng tròn ≤ 10⁻¹² được để thiếu. Dữ liệu nguồn bắt buộc có điểm bán và danh mục.")
        st.subheader("Siêu tham số LightGBM")
        path=data.ROOT/"configs/models/behavioral.yaml"
        if path.exists() and data.sha256_file(path)==b["config_sha256"]:
            st.table(pd.DataFrame(yaml.safe_load(path.read_bytes())["models"]["lgbm"].items(),columns=["Tham số","Giá trị"]))
        else:
            st.warning("Chưa xác minh được cấu hình huấn luyện.")
        st.subheader("Xử lý mất cân bằng và chọn ngưỡng")
        st.write(f"Oversampling tăng số mẫu lớp thiểu số khi huấn luyện. Ngưỡng {fmt(r.threshold,8)} được khóa trên tập xác thực với FPR mục tiêu {pct(lock['target_fpr'])}. Điểm bằng ngưỡng cũng phát cảnh báo.")
        st.subheader("Giải thích và giới hạn")
        st.write("TreeSHAP phân rã đầu ra trên thang log-odds. Điểm sau sigmoid chưa được hiệu chỉnh thành xác suất. Cảnh báo cần rà soát, giao dịch không bị cảnh báo vẫn có thể gian lận. Kết quả trên Sparkov chưa chứng minh khả năng áp dụng cho ngân hàng thực.")
        with st.expander("Thông tin kỹ thuật và xác minh"):
            import importlib.metadata as meta
            st.json({k:meta.version(k) for k in ["streamlit","lightgbm","scikit-learn","pandas"]})
            st.json({"Báo cáo":str(data.REPORT.relative_to(data.ROOT)),"Khóa":lock,"Cấu hình dự kiến":b})
