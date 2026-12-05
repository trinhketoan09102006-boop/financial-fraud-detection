from app.cli import status, validate_data_artifacts
from app.offline_demo import load_config
from src.features.behavioral import FEATURES


def test_status_reports_development_ready_and_final_blocked():
    config = load_config("configs/demo.yaml")
    result = status(config)
    assert result["development_demo_configured"] is True
    assert result["final_demo_ready"] is False
    assert result["expected_split_hash"] == "aabb7d14153b48bc353dc84d25b624cce1b74f321edb74edfc6138ba08faf5b8"


def test_final_handoff_reports_required_fields():
    result = status(load_config("configs/demo.yaml"))
    assert "model_id" in result["final_handoff_missing_fields"]
    assert "threshold_path" in result["final_handoff_missing_fields"]


def test_validate_reports_all_behavioral_features_in_contract_order():
    result = validate_data_artifacts()

    assert result["behavioral_features"] == FEATURES
    assert len(result["behavioral_features"]) == 10
    assert "txn_count_24h" in result["behavioral_features"]
