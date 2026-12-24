"""Local-only integration exercises. No inference or changes to operational reviews."""
import io
import subprocess
import sys
import pandas as pd
import pytest

pytest.importorskip("streamlit")
from app import alert_management as review
from app import demo_insights as data
from app.offline_demo import load_config


def test_scope(monkeypatch,tmp_path):
    assert not review.approved("0"*64)
    monkeypatch.setattr(review,"GRANT",tmp_path/"absent.json")
    assert not review.approved(review.APPROVED_EXPORT_SHA256)


@pytest.fixture(scope="module")
def verified():
    if not review.approved(review.APPROVED_EXPORT_SHA256):
        pytest.skip("Local review permission absent")
    b=load_config("configs/demo.yaml")["final"]
    df,lock=data.report(b)
    rows=review.rows(df.loc["M4"],lock,b)
    assert rows is not None and rows["Mã"].is_unique
    assert rows["Mã"].str.fullmatch(r"M4-[a-f0-9]{20}").all()
    return rows


def test_real_replay_and_export(verified):
    assert verified["Đối chiếu"].value_counts().to_dict()==dict(TP=1994,FP=5067,FN=151,TN=548507)
    assert len(verified)==555719
    examples=review.examples(verified)
    for case in review.CASES:
        assert verified.loc[verified["Mã"]==examples[case],"Đối chiếu"].item()==case
    assert verified.loc[verified["Mã"]==examples["Sát ngưỡng"],"Chênh lệch"].abs().item()==verified["Chênh lệch"].abs().min()
    alerts=verified[verified["Dự đoán"]=="Cảnh báo"]
    assert len(alerts)==7061 and alerts["Điểm"].is_monotonic_decreasing
    for size in (20,50,100):
        count=(len(alerts)+size-1)//size
        assert sum(len(review.page_slice(alerts,n,size)) for n in range(1,count+1))==7061
    data_out=review.export(alerts.assign(trans_num="forbidden",cc_num="forbidden"))
    assert data_out.startswith(b"\xef\xbb\xbf") and b"forbidden" not in data_out
    parsed=pd.read_csv(io.BytesIO(data_out),encoding="utf-8-sig")
    assert parsed["Nguồn"].eq(review.SOURCE).all()
    assert parsed["Mã"].tolist()==alerts["Mã"].tolist()


def test_persistence_across_processes(verified,tmp_path):
    db=tmp_path/"isolated.sqlite"
    code=verified["Mã"].iloc[0]
    review.state(db,(code,review.STATES[1]))
    subprocess.run([sys.executable,"-c",
        "from pathlib import Path;import sys;from app.alert_management import state,STATES;"
        "db=Path(sys.argv[1]);code=sys.argv[2];assert state(db)[code]==STATES[1];state(db,(code,STATES[2]))",
        str(db),code],check=True,cwd=data.ROOT)
    assert review.state(db)=={code:review.STATES[2]}
