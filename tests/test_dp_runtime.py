"""Optional smoke checks using the local handoff, never the full test for inference."""
import pytest
import numpy as np
from app.offline_demo import ROOT, load_config, validate_development, validate_final, predict_score, sha256_file


def test_runtime_shap():
    pytest.importorskip("streamlit")
    import sklearn
    from app.sample_view import contributions, INPUT_SHA
    cfg=load_config("configs/demo.yaml")
    mode={"1.8.0":"development","1.9.1":"final"}.get(sklearn.__version__)
    if not mode or not (ROOT/cfg[mode]["model_path"]).exists():
        pytest.skip("No compatible DP02 model installed")
    if mode=="final":
        assert sha256_file(ROOT/cfg[mode]["input_path"])==INPUT_SHA
        p=validate_final(cfg)
        assert len(p["sample"])==200
    else:
        p=validate_development(cfg)
        assert len(p["sample"])==20
    x=p["sample"][p["feature_order"]].iloc[[0]]
    model=p["model"]
    score=predict_score(model,x)[0]
    base,weights=contributions(model,x,score)
    assert list(weights)==list(x.columns)
    assert np.exp(-np.logaddexp(0,-base-sum(weights.values())))==pytest.approx(score,abs=1e-10)


def test_handoff_receipt():
    from app import demo_insights as data
    if not data.REPLAY.exists():
        pytest.skip("No local recovery")
    report,lock=data.report(load_config("configs/demo.yaml")["final"])
    receipt=data.replay_receipt(report.loc["M4"],lock)
    assert receipt["rows"]==555719 and receipt["metrics"]["tp"]+receipt["metrics"]["fp"]==7061
