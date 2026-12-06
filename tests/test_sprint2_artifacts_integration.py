import pytest

from app.cli import ROOT, validate_data_artifacts


REQUIRED_ARTIFACTS = (
    ROOT / "data/processed/transactions.parquet",
    ROOT / "data/splits/split_manifest.parquet",
    ROOT / "data/splits/split_metadata.json",
    *(ROOT / f"data/splits/{name}.parquet" for name in ("train", "validation", "test")),
    ROOT / "data/features/behavioral_v1/metadata.json",
    *(ROOT / f"data/features/behavioral_v1/{name}.parquet" for name in ("train", "validation", "test")),
)


@pytest.mark.integration
@pytest.mark.skipif(
    not all(path.is_file() for path in REQUIRED_ARTIFACTS),
    reason="Sparkov normalized/split/behavioral artifacts are not all available",
)
def test_sparkov_artifacts_satisfy_production_data_contract():
    result = validate_data_artifacts()

    assert result["data_contract"] == "PASS"
    assert result["normalized_rows"] == 1_852_394
    assert result["normalized_columns"] == 25
    assert result["split_hash"] == "aabb7d14153b48bc353dc84d25b624cce1b74f321edb74edfc6138ba08faf5b8"
    assert result["split_rows"] == {"train": 1_037_340, "validation": 259_335, "test": 555_719}
    assert len(result["behavioral_features"]) == 10
    assert "txn_count_24h" in result["behavioral_features"]
