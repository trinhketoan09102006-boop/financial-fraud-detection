import pandas as pd
import pytest
from app import demo_insights as data
from app.offline_demo import load_config

def test_locked_totals():
    df,_=data.report(load_config("configs/demo.yaml")["final"])
    r=df.loc["M4"]
    assert (r.n,r.tp,r.fp,r.tn,r.fn,r.tp+r.fp,r.tn+r.fn,r.n_fraud)==(555719,1994,5067,548507,151,7061,548658,2145)
    assert [r.precision,r.recall,r.f1,r.pr_auc,r.roc_auc,r.threshold,r.fpr,r.alert_rate]==pytest.approx(
        [.2823962611528112,.9296037296037296,.43319574190745164,.8557107605281976,.9958094269100566,.22420933871803603,.009153247804268265,.012706061876595905],abs=1e-15,rel=0)
    for k in ("hour","category"):
        assert data.segments(k,r).alerts.sum()==7061

def test_row_audit(tmp_path):
    path=tmp_path/"M4_test.csv"
    r=pd.Series(dict(n=2,tp=1,fp=0,tn=1,fn=0,threshold=.5))
    ids=["a","b"]
    with pytest.raises(FileNotFoundError):
        data.check_rows(path,r,ids)
    df=pd.DataFrame(dict(trans_num=ids,model_id="M4",split="test",score=[.5,.1]))
    df.to_csv(path,index=False)
    assert "is_fraud" not in data.check_rows(path,r,ids)
    labels=pd.DataFrame(dict(trans_num=ids[::-1],is_fraud=[0,1]))
    assert data.check_rows(path,r,ids,labels).alert.tolist()==[True,False]
    for bad in [df.drop(columns="score"),df.assign(model_id="M1"),df.assign(split="train"),
                df.assign(score=float("inf")),df.assign(trans_num="a"),df.assign(trans_num=["a","c"])]:
        bad.to_csv(path,index=False)
        with pytest.raises(ValueError):
            data.check_rows(path,r,ids)

def test_dashboard_pages():
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    app=AppTest.from_file(str(data.ROOT/"app/streamlit_app.py")).run(timeout=120)
    if app.sidebar.radio[0].value=="Phát triển":
        for p in app.sidebar.radio[1].options:
            app.sidebar.radio[1].set_value(p).run(timeout=30)
            assert not app.exception and not app.error
            if p=="Phân tích giao dịch":
                assert any(s.value=="Đóng góp của đặc trưng" for s in app.subheader)
        return
    assert [m.value for m in app.metric][:3]==["555.719","2.145","7.061"]
    for p in app.sidebar.radio[1].options:
        app.sidebar.radio[1].set_value(p).run(timeout=30)
        assert not app.exception
        if p=="Phân tích giao dịch":
            if (data.ROOT/"data/samples/final_demo_protocol_v1_manifest.csv").exists():
                assert len(app.dataframe[-1].value)==200
                app.text_input[0].set_value("DEMO-0002").run(timeout=30)
                assert len(app.dataframe[-1].value)==1
        else:
            assert not app.error,p
    app.sidebar.radio[0].set_value("Phát triển").run(timeout=30)
    assert app.warning and not app.exception

def test_local_review_and_csv(tmp_path):
    pytest.importorskip("streamlit")
    from app.alert_management import state, export, page_slice, STATES
    db=tmp_path/"review.sqlite"
    assert state(db)=={}
    for value in STATES:
        state(db,("M4-test",value))
        assert state(db)=={"M4-test":value}
    frame=pd.DataFrame({"STT":range(1,105),"Điểm":[0.5]*104})
    for size in (20,50,100):
        part=page_slice(frame,2,size)
        assert part.iloc[0,0]==size+1
        content=export(part)
        assert content.startswith(b"\xef\xbb\xbf") and "0,50000000" in content.decode("utf-8-sig")
