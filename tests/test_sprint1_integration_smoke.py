"""Small end-to-end integration smoke over the fixed synthetic fixture.

This validates interfaces and persistence only; the resulting metrics are not
research evidence and the mock test split is never evaluated.
"""

import json

import joblib
import numpy as np
import pandas as pd

from src.data.arrow_schema import dataframe_to_arrow_table, load_contract_arrow_schema
from src.data.split import stable_split_hash
from src.evaluation.metrics import evaluate_prediction_frame
from src.evaluation.threshold import load_threshold, save_threshold, select_threshold
from src.features.behavioral import FEATURES, build_behavioral_features
from src.models.predict import predict_score, prediction_frame
from src.models.preprocessing import load_feature_columns
from src.models.train import train


def test_sprint1_mock_pipeline_contracts_join_train_and_validation(tmp_path):
    transactions = pd.read_csv(
        "data/samples/mock_transactions.csv",
        dtype={
            "trans_num": "string",
            "cc_num": "string",
            "merchant": "string",
            "category": "string",
            "gender": "string",
            "city": "string",
            "state": "string",
            "zip": "string",
            "job": "string",
            "source_dataset": "string",
        },
        parse_dates=["timestamp", "dob"],
    )
    # Pandas may parse CSV timestamps at microsecond resolution. The behavioral
    # contract requires timezone-naive nanoseconds; convert without shifting time.
    transactions["timestamp"] = transactions["timestamp"].astype("datetime64[ns]")
    manifest = pd.read_csv(
        "data/samples/mock_split_manifest.csv",
        dtype={"trans_num": "string", "split": "string"},
    )

    contract = load_contract_arrow_schema()
    table = dataframe_to_arrow_table(transactions[contract.names], strict=True)
    assert table.schema.equals(contract, check_metadata=False)
    assert len(transactions) == len(manifest) == 300
    assert transactions.trans_num.is_unique and manifest.trans_num.is_unique
    assert manifest.split.value_counts().to_dict() == {
        "train": 100,
        "validation": 100,
        "test": 100,
    }

    behavioral = build_behavioral_features(
        transactions[["trans_num", "cc_num", "timestamp", "amt", "merchant", "category"]],
        manifest,
    )
    assert behavioral.columns.tolist() == ["trans_num"] + FEATURES
    joined = transactions.merge(manifest, on="trans_num", validate="one_to_one")
    joined = joined.merge(behavioral, on="trans_num", validate="one_to_one")
    assert len(joined) == len(transactions)
    assert joined.trans_num.is_unique
    assert not ({"cc_num", "is_fraud", "split", "source_dataset"} & set(FEATURES))

    baseline_numeric, categorical = load_feature_columns()
    numeric = baseline_numeric + FEATURES
    selected = numeric + categorical
    train_frame = joined.loc[joined.split.eq("train")]
    validation_frame = joined.loc[joined.split.eq("validation")]
    X_train = train_frame[selected]
    y_train = train_frame.is_fraud.astype(int)
    X_validation = validation_frame[selected]

    model, elapsed = train({
        "model_id": "lr",
        "seed": 42,
        "numeric_features": numeric,
        "categorical_features": categorical,
    }, X_train, y_train)
    assert elapsed >= 0
    fitted_preprocessor = model.named_steps["preprocessor"]
    assert set(fitted_preprocessor.transformers_[0][2]) == set(numeric)
    assert all(column not in selected for column in ["trans_num", "cc_num", "is_fraud"])

    predictions = prediction_frame(
        model,
        X_validation,
        validation_frame.trans_num,
        "lr_smoke",
        "validation",
    )
    assert len(predictions) == len(validation_frame) == 100
    assert predictions.trans_num.is_unique
    assert np.isfinite(predictions.score).all()
    assert predictions.score.between(0, 1).all()
    validation_labels = validation_frame[["trans_num", "is_fraud"]]
    metrics = evaluate_prediction_frame(predictions, validation_labels)
    assert metrics["n"] == len(validation_frame)

    threshold = select_threshold(
        validation_labels.is_fraud,
        predictions.score,
        method="target_fpr",
        target_fpr=0.01,
    )
    threshold_path = save_threshold(
        tmp_path / "threshold.json",
        threshold,
        model_id="lr_smoke",
        split_hash=stable_split_hash(manifest),
    )
    loaded_threshold = load_threshold(threshold_path)
    assert loaded_threshold["selected_on"] == "validation"
    assert 0 <= loaded_threshold["threshold"] <= 1

    model_path = tmp_path / "smoke_model.joblib"
    joblib.dump(model, model_path)
    restored = joblib.load(model_path)
    np.testing.assert_allclose(
        predict_score(model, X_validation),
        predict_score(restored, X_validation),
        rtol=0,
        atol=0,
    )

    # The mock test partition was transformed by behavioral code, but is not
    # scored or evaluated; production test evaluation remains deferred.
    assert set(joined.loc[joined.split.eq("test"), "trans_num"]) == set(
        manifest.loc[manifest.split.eq("test"), "trans_num"]
    )
