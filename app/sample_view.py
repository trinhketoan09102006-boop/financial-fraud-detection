"""Only the DP-02 fixed manifest may enter this view."""
import numpy as np
import pandas as pd
import streamlit as st
import altair as alt
from app.demo_insights import ROOT, require
from app.offline_demo import validate_final, sha256_file
from app.tieng_viet import fmt, dictionary, CATEGORIES
from src.models.predict import predict_score

INPUT_SHA="76ac0961d19f8c76ca3db7f6befaacfac4a637ba2d33ecdc4286a0ecdcedb66a"


@st.cache_data(max_entries=1,show_spinner=False)
def samples(digest, path):
    from pathlib import Path
    path=Path(path)
    ids=pd.read_csv(ROOT/"data/samples/final_demo_protocol_v1_manifest.csv",dtype=str)
    require(len(ids)==200 and ids.trans_num.is_unique and ids.split.eq("test").all())
    require(sha256_file(path)==INPUT_SHA)
    d=pd.read_parquet(path,columns=["trans_num","hour","amt","category"])
    require(len(d)==len(ids) and d.trans_num.is_unique and set(d.trans_num)==set(ids.trans_num))
    d=ids.merge(d,on="trans_num",validate="one_to_one")
    require(len(d)==len(ids))
    return pd.DataFrame({"trans_num":d.trans_num,"Mã minh họa":[f"DEMO-{i+1:04d}" for i in range(len(d))],
        "Giờ":d.hour,
        "Số tiền (USD)":d.amt.map(lambda x:fmt(x,2)),"Danh mục":d.category.replace(CATEGORIES)})


@st.cache_resource(max_entries=1,show_spinner=False)
def prepared(config,digest):
    p=validate_final(config,root=ROOT)
    x=p["sample"][p["feature_order"]]
    x=x.set_index(p["sample"].trans_num)
    require(x.index.is_unique)
    return p["model"],x,pd.Series(predict_score(p["model"],x),index=x.index),float(p["threshold"]["threshold"])


def contributions(model,x,score):
    import scipy.special
    transformed=model.steps[0][1].transform(x)
    names=model.steps[0][1].get_feature_names_out()
    values=model[-1].booster_.predict(transformed,pred_contrib=True,num_threads=1)
    v=np.asarray(values.toarray() if hasattr(values,"toarray") else values)[0]
    require(len(v)==len(names)+1 and np.isfinite(v).all() and np.isclose(scipy.special.expit(v.sum()),score,rtol=1e-6,atol=1e-10))
    weights=dict.fromkeys(x.columns,0.)
    for name,value in zip(names,v[:-1]):
        group,raw=name.split("__",1)
        matches=[k for k in weights if raw==k] if group=="numeric" else [
            k for k in ("category","merchant") if group=="categorical" and raw.startswith(k+"_")]
        require(len(matches)==1)
        weights[matches[0]]+=value
    require(np.isclose(scipy.special.expit(v[-1]+sum(weights.values())),score,rtol=1e-6,atol=1e-10))
    return v[-1], weights


def explain(model,x,score):
    base,weights=contributions(model,x,score)
    names=dictionary().set_index("Biến")["Tên"].loc[list(x.columns)]
    d=pd.DataFrame({"Tên":names,"SHAP":pd.Series(weights),"Giá trị":x.iloc[0].astype(str)})
    d=d.loc[d.SHAP.abs().sort_values(ascending=False).index]
    d.loc["category","Giá trị"]=CATEGORIES.get(x.iloc[0]["category"],"Chưa phân loại")
    st.subheader("Đóng góp của đặc trưng")
    top=d.iloc[0]
    direction="tăng" if top.SHAP>0 else "giảm" if top.SHAP<0 else "không đổi"
    st.write(f"**{top['Tên']}** có đóng góp lớn nhất theo trị tuyệt đối, theo hướng {direction} điểm ({fmt(top.SHAP,6)} log-odds).")
    st.write(f"TreeSHAP · Giá trị cơ sở {fmt(base,8)} trên thang log-odds. Điểm = sigmoid(cơ sở + tổng SHAP) = sigmoid({fmt(base,8)} + ({fmt(sum(weights.values()),8)})) = {fmt(score,8)}.")
    st.altair_chart(alt.Chart(d.head(5)).mark_bar().encode(
        x=alt.X("SHAP:Q",title="Đóng góp (log-odds)"),y=alt.Y("Tên:N",sort=None),
        color=alt.condition("datum.SHAP > 0",alt.value("#cc414d"),alt.value("#087e8b")),
        tooltip=["Tên","Giá trị","SHAP"]),width="stretch")
    st.caption("Đỏ làm tăng điểm, xanh làm giảm điểm. Năm đóng góp lớn nhất theo trị tuyệt đối chỉ giải thích dự đoán này, không cho biết nguyên nhân.")
    with st.expander("Toàn bộ đặc trưng"):
        st.dataframe(d)


def analysis(config,threshold):
    st.title("Phân tích giao dịch")
    st.caption("Minh họa · DP-02 · 200 giao dịch đã duyệt, dùng mã thay thế. Không hiển thị nhãn trong giao thức này.")
    b=config["final"]
    require(b["lock_status"]=="locked" and b["final_test_protocol_approved"] is True)
    manifest=ROOT/b["sample_manifest_path"]
    require(sha256_file(manifest)==b["sample_manifest_sha256"])
    path=ROOT/b["input_path"]
    input_sha=sha256_file(path)
    require(input_sha==INPUT_SHA)
    d=samples((b["sample_manifest_sha256"],input_sha),str(path))
    ids=d.pop("trans_num")
    ready=False
    try:
        import sklearn
        require(sklearn.__version__=="1.9.1")
        digest=tuple(sha256_file(ROOT/b[k]) for k in ["input_path","model_path","model_metadata_path","threshold_path","model_config_path"])
        require(digest[0]==INPUT_SHA)
        model,x,scores,t=prepared(config,digest+((ROOT/"data/splits/split_manifest.parquet").stat().st_mtime_ns,
                                                  sha256_file(ROOT/"data/splits/split_metadata.json")))
        require(t==threshold and len(scores)==len(d))
        x=x.loc[ids]
        scores=scores.loc[ids].to_numpy()
        d["Điểm"]=scores
        d["Dự đoán"]=np.where(scores>=t,"Cảnh báo","Không cảnh báo")
        ready=True
    except Exception:
        st.warning("Chưa xác minh được gói M4 và đầu vào Parquet đã duyệt. Chỉ hiển thị thông tin giao dịch từ tập kiểm thử, chưa có điểm và TreeSHAP.")
    query=st.text_input("Tìm mã minh họa")
    d=d[d["Mã minh họa"].str.contains(query,case=False,regex=False)]
    if ready:
        choice=st.selectbox("Dự đoán",["Tất cả","Cảnh báo","Không cảnh báo","Sát ngưỡng (±0,01)"])
        lo,hi=st.slider("Điểm rủi ro",0.,1.,(0.,1.),step=.001)
        d=d[d["Điểm"].between(lo,hi)]
        if choice.startswith("Sát"):
            d=d[(d["Điểm"]-t).abs()<=.01]
        elif choice!="Tất cả":
            d=d[d["Dự đoán"]==choice]
    if d.empty:
        st.info("Không có giao dịch phù hợp.")
        return
    idx=st.selectbox("Chọn giao dịch",d.index.tolist(),format_func=lambda i:d.loc[i,"Mã minh họa"])
    detail=d.loc[[idx]].set_index("Mã minh họa")
    if ready:
        detail["Điểm"]=detail["Điểm"].map(lambda v:fmt(v,8))
    st.table(detail)
    if ready:
        st.write(f"Điểm {fmt(scores[idx],8)} · Ngưỡng {fmt(t,8)} · Chênh lệch {fmt(scores[idx]-t,8)}")
        if st.checkbox("Giải thích bằng TreeSHAP",value=True):
            try:
                explain(model,x.iloc[[idx]],scores[idx])
            except Exception:
                st.warning("Chưa xác minh được ánh xạ đóng góp về đặc trưng gốc.")
    st.dataframe(d.style.format({"Điểm":lambda x:fmt(x,8)}) if ready else d,hide_index=True,height=320)
