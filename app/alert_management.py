"""Local review state for an independently approved, pinned test export."""
import sqlite3
from contextlib import closing
import hashlib
import io
import json
import platform
import pandas as pd
import numpy as np
import streamlit as st
from app import demo_insights as data
from app.tieng_viet import CATEGORIES, fmt

APPROVED_EXPORT_SHA256 = "a14b7f9ce2b279143ca0b41615a06c7d1fa9c841f95aa24fcc1060ccbba60828"
GRANT = data.ROOT/".local_review/approval.json"
SOURCE = "Dữ liệu dự đoán được tái lập từ mô hình M4/E8 đã khóa và đối chiếu với kết quả thực nghiệm chính thức."
STATES = ["Chưa rà soát","Đang rà soát","Đã rà soát"]
DB = data.ROOT/".local_review"/"m4.sqlite"
SPLIT = data.ROOT/"data/splits/split_manifest.parquet"
TEST = SPLIT.with_name("test.parquet")


def state(db=DB, change=None):
    db.parent.mkdir(exist_ok=True)
    with closing(sqlite3.connect(db)) as con, con:
        con.execute("CREATE TABLE IF NOT EXISTS review (code TEXT PRIMARY KEY, status TEXT NOT NULL)")
        if change:
            data.require(change[1] in STATES)
            con.execute("INSERT OR REPLACE INTO review VALUES (?,?)",change)
        return dict(con.execute("SELECT code,status FROM review"))


def approved(digest):
    if digest != APPROVED_EXPORT_SHA256 or not GRANT.is_file():
        return False
    grant=json.loads(GRANT.read_bytes())
    return grant==dict(host=platform.node(),sha256=digest,scope="local_anonymized_alerts")


@st.cache_resource(max_entries=1,show_spinner="Đang đối chiếu nguồn dự đoán…")
def audit(signature,r,lock,allowed):
    from src.data.split import stable_split_hash
    import pyarrow.parquet as pq
    receipt=data.replay_receipt(r,lock)
    raw=data.REPLAY.read_bytes()
    data.require(hashlib.sha256(raw).hexdigest()==receipt["csv_sha256"]==APPROVED_EXPORT_SHA256)
    m=pd.read_parquet(SPLIT,columns=["trans_num","split"])
    data.require(m.trans_num.is_unique and stable_split_hash(m)==lock["split_hash"])
    ids=m.loc[m.split=="test","trans_num"]
    cols=[k for k in ["trans_num","timestamp","amt","category","is_fraud"] if k in pq.ParquetFile(TEST).schema.names]
    test=pd.read_parquet(TEST,columns=cols)
    data.require(test.trans_num.is_unique and set(ids)==set(test.trans_num))
    p=data.check_rows(io.BytesIO(raw),r,ids,test if "is_fraud" in test else None,expected_model="lgbm")
    if not allowed or not approved(receipt["csv_sha256"]):
        return pd.DataFrame({"Điểm":p.score})
    p=p.merge(test.drop(columns="is_fraud",errors="ignore"),on="trans_num",validate="1:1")
    p["Mã"]=p.trans_num.map(lambda s:"M4-"+hashlib.sha256(s.encode()).hexdigest()[:20])
    data.require(p["Mã"].is_unique)
    p["Ngưỡng"]=r.threshold
    p["Chênh lệch"]=p.score-r.threshold
    p["Dự đoán"]=np.where(p.alert,"Cảnh báo","Không cảnh báo")
    if "is_fraud" in p:
        p["Đối chiếu"]=np.where(p.alert,np.where(p.is_fraud,"TP","FP"),np.where(p.is_fraud,"FN","TN"))
        p["Thực tế"]=np.where(p.is_fraud,"Gian lận","Bình thường")
    if "category" in p:
        p["Danh mục"]=p.category.map(CATEGORIES).fillna("Chưa phân loại")
    p=p.rename(columns={"score":"Điểm","amt":"USD","timestamp":"Thời gian"})
    return p[[k for k in ["Mã","Thời gian","USD","Danh mục","Điểm","Ngưỡng","Chênh lệch","Dự đoán","Thực tế","Đối chiếu"] if k in p]].sort_values("Điểm",ascending=False)


def rows(r,lock,bundle):
    if not data.REPLAY.is_file():
        return None
    try:
        digest=data.replay_receipt(r,lock)["csv_sha256"]
        threshold=data.ROOT/bundle["threshold_path"]
        data.require(digest==APPROVED_EXPORT_SHA256 and bundle["lock_status"]=="locked"
                     and data.sha256_file(data.ROOT/bundle["model_path"])==bundle["model_sha256"]
                     and data.sha256_file(threshold)==bundle["threshold_sha256"]
                     and json.loads(threshold.read_bytes())["threshold"]==r.threshold)
        signature=[(p.stat().st_size,p.stat().st_mtime_ns,p.stat().st_ctime_ns) for p in (SPLIT,TEST)]
        return audit((signature,digest,data.RECEIPT_SHA),r,lock,approved(digest))
    except Exception:
        st.warning("Tệp dự đoán không qua đối chiếu cấu trúc, tập kiểm thử hoặc kết quả đã khóa.")
        return None


def page_slice(d,n,size):
    return d.iloc[(n-1)*size:n*size]


def display(d):
    d=d.copy()
    if "Thời gian" in d:
        d["Thời gian"]=d["Thời gian"].dt.strftime("%d/%m/%Y %H:%M:%S")
    for k in ("Điểm","Ngưỡng","Chênh lệch","USD"):
        if k in d:
            d[k]=d[k].map(lambda x:fmt(x,2 if k=="USD" else 8))
    return d


FIELDS = ["STT","Mã","Thời gian","USD","Danh mục","Điểm","Ngưỡng","Chênh lệch",
          "Dự đoán","Thực tế","Đối chiếu","Rà soát"]
CASES = {"TP":"Gian lận phát hiện đúng", "FP":"Cảnh báo sai",
         "FN":"Gian lận bị bỏ sót", "TN":"Bình thường nhận diện đúng"}


def export(d):
    safe=display(d[[k for k in FIELDS if k in d]])
    safe["Nguồn"]=SOURCE
    safe["SHA-256 bản tái lập"]=APPROVED_EXPORT_SHA256
    return safe.to_csv(index=False).encode("utf-8-sig")


def examples(d):
    # First by descending score within each class. Use unrounded distance for the boundary.
    result={}
    if "Đối chiếu" in d:
        first=d.drop_duplicates("Đối chiếu").set_index("Đối chiếu")["Mã"]
        result={k:first[k] for k in CASES if k in first}
    result["Sát ngưỡng"]=d.loc[d["Chênh lệch"].abs().idxmin(),"Mã"]
    return result


def reset(prefix,code=""):
    for key in list(st.session_state):
        if key.startswith(prefix):
            del st.session_state[key]
    st.session_state[prefix+"query"]=code


def jump(code):
    reset("tx_",code)
    st.session_state["official"]="Phân tích giao dịch"
    st.session_state["source_m4"]="Kiểm thử M4 tái lập"


def filters(d,alerts,prefix):
    def key(name):
        return prefix+name
    def first_page():
        st.session_state[key("page")]=1

    left,right=st.columns([3,2])
    query=left.text_input("Tìm mã giao dịch đã ẩn danh",key=key("query"),on_change=first_page)
    group=right.multiselect("Đối chiếu",list(dict.fromkeys(d["Đối chiếu"])),
                            placeholder="Tất cả kết quả",key=key("group"),on_change=first_page) if "Đối chiếu" in d else []
    if not alerts:
        near=st.checkbox("Sát ngưỡng (±0,01)",key=key("near"),on_change=first_page)
    mask=d["Điểm"].between(0,1)
    if query.strip():
        mask &= d["Mã"].str.contains(query.strip(),regex=False,case=False)
    if group:
        mask &= d["Đối chiếu"].isin(group)
    if not alerts and near:
        mask &= d["Chênh lệch"].abs()<=.01
    with st.expander("Bộ lọc và sắp xếp",expanded=alerts):
        left,right=st.columns(2)
        low,high=left.slider("Khoảng điểm",0.,1.,(0.,1.),.001,key=key("risk"),on_change=first_page)
        mask &= d["Điểm"].between(low,high)
        if "USD" in d and d.USD.min()<d.USD.max():
            bounds=(float(d.USD.min()),float(d.USD.max()))
            a,b=right.slider("Số tiền (USD)",*bounds,bounds,.01,key=key("amount"),on_change=first_page)
            if (a,b)!=bounds:
                mask &= d.USD.between(a,b)
        for col,k in [(left,"Danh mục"),(right,"Rà soát" if alerts else "Dự đoán")]:
            if k in d:
                choice=col.multiselect(k,sorted(d[k].dropna().unique()),placeholder="Tất cả",key=key(k),on_change=first_page)
                if choice:
                    mask &= d[k].isin(choice)
        if "Thời gian" in d:
            t=d["Thời gian"]
            dates=left.date_input("Ngày giao dịch",(t.min().date(),t.max().date()),format="DD/MM/YYYY",
                                  key=key("dates"),on_change=first_page)
            if len(dates)==2:
                mask &= (t>=pd.Timestamp(dates[0])) & (t<pd.Timestamp(dates[1])+pd.Timedelta(days=1))
        sort=right.selectbox("Sắp xếp theo",[k for k in ["Điểm","USD","Thời gian","Chênh lệch"] if k in d],
                             key=key("sort"),on_change=first_page)
        asc=right.checkbox("Tăng dần",key=key("asc"),on_change=first_page)
    st.button("Xóa bộ lọc",on_click=reset,args=(prefix,),key=key("clear"))
    out=d.loc[mask]
    if asc or sort!="Điểm":
        out=out.sort_values(sort,ascending=asc,kind="stable")
    return out


def browse(d,alerts=False):
    prefix="al_" if alerts else "tx_"
    if alerts:
        d=d.loc[d["Dự đoán"]=="Cảnh báo"].copy()
        mapping=state()
        d["Rà soát"]=d["Mã"].map(lambda code: mapping.get(code,STATES[0]))
        for col,k in zip(st.columns(3),STATES):
            col.metric(k,fmt((d["Rà soát"]==k).sum()))
        st.caption("Mức vượt ngưỡng là điểm trừ ngưỡng. Rà soát được lưu riêng trên máy.")
        if st.session_state.pop("review_saved",False):
            st.success("Đã lưu trạng thái rà soát.")
    else:
        st.title("Phân tích giao dịch")
        st.markdown("#### Chọn nhanh trường hợp minh họa")
        st.caption("Mỗi nhóm lấy giao dịch có điểm cao nhất. Sát ngưỡng lấy chênh lệch tuyệt đối nhỏ nhất. Các ví dụ độc lập với mẫu DP-02.")
        choices=examples(d)
        for col,(kind,code) in zip(st.columns(len(choices)),choices.items()):
            col.button(kind,help=CASES.get(kind,"Gần ngưỡng nhất"),on_click=reset,
                       args=(prefix,code),key="example_"+kind,width="stretch")
        st.caption(" · ".join(f"{k} — {v}" for k,v in CASES.items()))
        st.info("TreeSHAP chỉ được phép trên 200 mẫu DP-02. Nguồn tái lập chỉ hiển thị kết quả đã lưu.")
    d=filters(d,alerts,prefix)
    if d.empty:
        st.info("Không có giao dịch phù hợp.")
        return
    left,mid,right=st.columns(3)
    size=left.selectbox("Số dòng mỗi trang",[20,50,100],key=prefix+"size")
    count=(len(d)+size-1)//size
    if st.session_state.get(prefix+"page",1)>count:
        st.session_state[prefix+"page"]=1
    n=mid.number_input("Trang",1,count,1,key=prefix+"page")
    right.metric("Kết quả lọc",fmt(len(d)))
    part=page_slice(d,n,size).copy()
    part.insert(0,"STT",range((n-1)*size+1,(n-1)*size+1+len(part)))
    st.caption(f"Trang {fmt(n)} / {fmt(count)} · Điểm và ngưỡng hiển thị 8 chữ số thập phân.")
    codes=part["Mã"].tolist()
    selector=prefix+"selected_"+hashlib.sha256("".join(codes).encode()).hexdigest()[:16]
    if alerts:
        order=["STT","Mã","Đối chiếu","Rà soát","Điểm","Ngưỡng","Chênh lệch","USD","Thời gian","Danh mục","Thực tế","Dự đoán"]
        table=display(part[[k for k in order if k in part]])
        st.dataframe(table.rename(columns={"Chênh lệch":"Vượt ngưỡng"}),hide_index=True,height=370)
        left,right=st.columns(2)
        code=left.selectbox("Chọn mã",codes,key=selector)
        status=right.selectbox("Trạng thái",STATES,index=STATES.index(mapping.get(code,STATES[0])),key="review_"+code)
        a,b,c=st.columns(3)
        if a.button("Lưu rà soát"):
            state(change=(code,status))
            st.session_state["review_saved"]=True
            st.rerun()
        b.button("Xem chi tiết",on_click=jump,args=(code,),type="primary")
        download=d.copy()
        download.insert(0,"STT",range(1,len(d)+1))
        c.download_button("Xuất cảnh báo đã lọc",export(download),"canh_bao.csv","text/csv")
    else:
        code=st.selectbox("Chọn mã",codes,key=selector) if len(codes)>1 else codes[0]
        selected=display(part[part["Mã"]==code]).set_index("Mã")
        st.table(selected.drop(columns="STT").T)
        st.dataframe(display(part),hide_index=True,height=370)
