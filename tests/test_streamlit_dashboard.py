from pathlib import Path

import pandas as pd
import pytest

from app.offline_demo import DemoError, load_config, run_demo
from app.streamlit_helpers import (
    csv_template,
    run_manual_transaction,
    run_uploaded_batch,
    validate_batch_upload,
)


ROOT = Path(__file__).resolve().parents[1]


def _bundle():
    return {
        "feature_order": ["amt", "hour", "merchant"],
        "numeric_features": ["amt", "hour"],
        "categorical_features": ["merchant"],
    }


def _batch():
    return pd.DataFrame({
        "trans_num": ["uploaded-1", "uploaded-2"],
        "amt": [12.5, 27.0],
        "hour": [8, 19],
        "merchant": ["shop-a", "shop-b"],
    })


def test_batch_upload_accepts_configured_feature_order():
    cleaned = validate_batch_upload(_batch(), _bundle())
    assert cleaned.columns.tolist() == ["trans_num", "amt", "hour", "merchant"]
    assert cleaned.trans_num.tolist() == ["uploaded-1", "uploaded-2"]


def test_csv_template_and_sensitive_column_validation():
    assert csv_template(_bundle()).decode() == "trans_num,amt,hour,merchant\n"
    sensitive = _batch().assign(is_fraud=[0, 1])
    with pytest.raises(DemoError, match="sensitive fields"):
        validate_batch_upload(sensitive, _bundle())


def test_batch_upload_rejects_wrong_feature_order_and_missing_values():
    wrong_order = _batch()[["trans_num", "hour", "amt", "merchant"]]
    with pytest.raises(DemoError, match="feature order"):
        validate_batch_upload(wrong_order, _bundle())

    missing = _batch().drop(columns="merchant")
    with pytest.raises(DemoError, match="required columns"):
        validate_batch_upload(missing, _bundle())

    null_value = _batch()
    null_value.loc[0, "amt"] = float("nan")
    with pytest.raises(DemoError, match="non-finite"):
        validate_batch_upload(null_value, _bundle())


def test_batch_upload_requires_precomputed_behavioral_features():
    bundle = {
        "feature_order": ["amt", "txn_count_1h"],
        "numeric_features": ["amt", "txn_count_1h"],
        "categorical_features": [],
    }
    frame = pd.DataFrame({"trans_num": ["uploaded-1"], "amt": [12.5]})
    with pytest.raises(DemoError, match="past-only"):
        validate_batch_upload(frame, bundle)


def test_upload_scoring_matches_existing_demo_pipeline():
    config = load_config("configs/demo_scenarios.yaml", ROOT)
    input_frame = pd.read_csv(ROOT / "data/samples/mock_transactions.csv")
    scenario_ids = ["mock-validation-0010", "mock-validation-0036", "mock-validation-0013"]
    input_frame = input_frame.set_index("trans_num").loc[scenario_ids].reset_index()
    required = ["trans_num", *config["development"]["feature_order"]]
    input_frame = input_frame[required]
    uploaded = run_uploaded_batch(input_frame, config, root=ROOT)
    fixed = run_demo(config, root=ROOT)

    assert uploaded["predictions"]["score"].tolist() == pytest.approx(
        fixed["predictions"]["score"].tolist()
    )
    assert uploaded["predictions"]["threshold"].tolist() == fixed["predictions"]["threshold"].tolist()
    assert uploaded["predictions"]["predicted_label"].tolist() == [0, 1, 0]
    assert uploaded["predictions"]["trans_num"].tolist() == scenario_ids
    assert "trans_num" not in config["development"]["feature_order"]


def test_uploaded_batch_preserves_ids_order_and_excludes_ids_from_features(monkeypatch, tmp_path):
    import app.streamlit_helpers as helpers

    seen = {}

    def fake_run_demo(config, mode, root):
        seen["feature_order"] = list(config["development"]["feature_order"])
        return {
            "predictions": pd.DataFrame({
                "sample_id": ["DEMO-0001", "DEMO-0002"],
                "score": [0.1, 0.2],
                "threshold": [0.15, 0.15],
                "predicted_label": [0, 1],
                "alert_status": ["NO ALERT", "FRAUD ALERT"],
            })
        }

    monkeypatch.setattr(helpers, "run_demo", fake_run_demo)
    result = run_uploaded_batch(_batch(), {"mode": "development", "development": _bundle()}, root=tmp_path)

    assert result["predictions"]["trans_num"].tolist() == ["uploaded-1", "uploaded-2"]
    assert result["predictions"]["sample_id"].tolist() == ["DEMO-0001", "DEMO-0002"]
    assert result["predictions"]["score"].tolist() == [0.1, 0.2]
    assert result["predictions"]["predicted_label"].tolist() == [0, 1]
    assert seen["feature_order"] == ["amt", "hour", "merchant"]
    assert "trans_num" not in seen["feature_order"]


def test_manual_transaction_uses_existing_inference_and_synthetic_id():
    config = load_config("configs/demo.yaml", ROOT)
    values = {
        "amt": 25.0,
        "hour": 11,
        "day_of_week": 2,
        "month": 3,
        "is_weekend": 0,
        "age_at_transaction": 38.5,
        "merchant_distance_km": 10.0,
        "merchant": "merchant_00",
        "category": "grocery",
    }
    result, synthetic_id = run_manual_transaction(values, config, root=ROOT)
    assert synthetic_id.startswith("manual-")
    assert len(result["predictions"]) == 1
    assert result["predictions"].iloc[0].model_id == "lgbm"
    assert result["predictions"].iloc[0].threshold == pytest.approx(0.016409284649135693)


def test_streamlit_application_starts_with_development_banner():
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(ROOT / "app/streamlit_app.py")).run(timeout=20)
    assert not app.exception
    assert any("DEVELOPMENT MODE - NOT FINAL MODEL" in item.value for item in app.warning)

    for page in ["Transaction Analysis", "Batch Detection", "Demo Scenarios", "Model Information", "Overview"]:
        app.sidebar.radio[1].set_value(page)
        app.run(timeout=20)
        assert not app.exception, page

    app.sidebar.radio[0].set_value("Final")
    app.run(timeout=20)
    assert not app.exception
    assert not app.error
    assert [(item.label, item.value) for item in app.metric] == [
        ("Transactions analyzed", "200"),
        ("ALERT", "0"),
        ("NO ALERT", "200"),
        ("Alert rate", "0.0%"),
        ("Model", "lgbm"),
        ("Feature set", "behavioral_v1"),
        ("Strategy", "oversampling"),
        ("Threshold", "0.22420934"),
    ]


def test_manual_transaction_form_scores_without_stale_result():
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(ROOT / "app/streamlit_app.py")).run(timeout=20)
    app.sidebar.radio[1].set_value("Transaction Analysis").run(timeout=20)
    app.radio[0].set_value("Manual transaction input").run(timeout=20)
    assert len(app.number_input) == 7
    assert all(widget.value is None for widget in app.number_input)
    for widget in app.number_input:
        widget.set_value(0.0)
    app.button[0].click().run(timeout=20)
    assert not app.exception
    assert any("Score minus threshold" in item.label for item in app.metric)

    app.number_input[0].set_value(app.number_input[0].value + 1.0)
    app.button[0].click().run(timeout=20)
    assert not app.exception
    assert any("Score minus threshold" in item.label for item in app.metric)

    app.number_input[0].set_value(None)
    app.button[0].click().run(timeout=20)
    assert any("Required numeric fields are blank" in item.value for item in app.error)
    assert not any("Score minus threshold" in item.label for item in app.metric)


def test_manual_blank_numeric_fields_are_rejected_without_stale_prediction():
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(ROOT / "app/streamlit_app.py")).run(timeout=20)
    app.sidebar.radio[1].set_value("Transaction Analysis").run(timeout=20)
    app.radio[0].set_value("Manual transaction input").run(timeout=20)
    assert len(app.number_input) == 7
    assert all(widget.value is None for widget in app.number_input)

    app.button[0].click().run(timeout=20)

    errors = [item.value for item in app.error]
    assert any("Required numeric fields are blank" in value for value in errors)
    assert all(name in errors[-1] for name in ["amt", "hour", "day_of_week", "month", "is_weekend", "age_at_transaction", "merchant_distance_km"])
    assert not any("Score minus threshold" in item.label for item in app.metric)

    app.number_input[0].set_value(0.0).run(timeout=20)
    app.button[0].click().run(timeout=20)
    assert any("Required numeric fields are blank" in item.value for item in app.error)
    assert not any("Score minus threshold" in item.label for item in app.metric)
