"""Load train/validation/test inputs for the M1–M4 ablation (owner: Khoa).

The loading path deliberately mirrors the code that produced E3/E6/E8/E10
(Tú: src/models/run_behavioral.py, Tùng: src/imbalance/run_imbalance.py):

- baseline_v1  -> rows and order from data/splits/<split>.parquet
- behavioral_v1 -> src.features.sprint2_integration.prepare_split()

Row order matters: LightGBM bins features from a row sample, so a different
order can change scores slightly. Using the same path lets the validation AP
of every retrained model be checked against the numbers the team reported.
"""

import json
from pathlib import Path

import pandas as pd

from src.data.split import stable_split_hash
from src.features.behavioral import FEATURES, build_behavioral_features
from src.features.sprint2_integration import prepare_split
from src.models.preprocessing import load_feature_columns


ROOT = Path(__file__).resolve().parents[2]
SPLITS = ("train", "validation", "test")

EXPECTED_SPLIT_HASH = "aabb7d14153b48bc353dc84d25b624cce1b74f321edb74edfc6138ba08faf5b8"
EXPECTED_ROWS = {"train": 1037340, "validation": 259335, "test": 555719}
EXPECTED_FRAUD = {"train": 5968, "validation": 1538, "test": 2145}

MODEL_CONFIGS = {
    "baseline_v1": ROOT / "configs" / "models" / "baseline.yaml",
    "behavioral_v1": ROOT / "configs" / "models" / "behavioral.yaml",
}

# Raw columns kept next to predictions for error analysis (never model inputs).
CONTEXT_COLUMNS = ["trans_num", "cc_num", "timestamp", "amt", "merchant", "category", "hour"]


def feature_schema(feature_set):
    """Numeric and categorical model columns for a feature set."""
    numeric, categorical = load_feature_columns()
    if feature_set == "baseline_v1":
        return list(numeric), list(categorical)
    if feature_set == "behavioral_v1":
        return list(numeric) + list(FEATURES), list(categorical)
    raise ValueError(f"Unknown feature_set: {feature_set}")


def _clean_categoricals(X, categorical):
    """Same categorical cleaning as Tùng's runner."""
    X = X.copy()
    for col in categorical:
        X[col] = X[col].astype(object).fillna("__MISSING__")
    return X


def _package(frames, feature_set, split_hash, context):
    numeric, categorical = feature_schema(feature_set)
    columns = numeric + categorical
    data = {}
    for split, frame in frames.items():
        X = _clean_categoricals(frame[columns], categorical).reset_index(drop=True)
        data[split] = {
            "X": X,
            "y": frame["is_fraud"].astype(int).reset_index(drop=True),
            "ids": frame["trans_num"].astype("string").reset_index(drop=True),
        }
    return {
        "feature_set": feature_set,
        "numeric": numeric,
        "categorical": categorical,
        "split_hash": split_hash,
        "splits": data,
        "context": context,
    }


def _check_counts(frames, expected_rows, expected_fraud):
    for split, frame in frames.items():
        if frame["trans_num"].isna().any() or frame["trans_num"].duplicated().any():
            raise ValueError(f"{split}: missing or duplicate trans_num")
        if expected_rows and len(frame) != expected_rows[split]:
            raise ValueError(f"{split}: expected {expected_rows[split]} rows, got {len(frame)}")
        if expected_fraud and int(frame["is_fraud"].sum()) != expected_fraud[split]:
            raise ValueError(f"{split}: expected {expected_fraud[split]} fraud rows")

    ids = [set(f["trans_num"]) for f in frames.values()]
    if ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2]:
        raise ValueError("Split IDs overlap")

    ts = {s: pd.to_datetime(f["timestamp"]) for s, f in frames.items()}
    if not (ts["train"].max() < ts["validation"].min() and ts["validation"].max() < ts["test"].min()):
        raise ValueError("Temporal order train < validation < test is violated")


def load_sparkov(feature_sets=("baseline_v1", "behavioral_v1")):
    """Validate the team data contract and load every requested feature set."""
    from app.cli import validate_data_artifacts

    contract = validate_data_artifacts(ROOT)
    if contract.get("data_contract") != "PASS" or contract.get("behavioral_checksums") != "PASS":
        raise ValueError("Data contract validation failed.")

    split_dir = ROOT / "data" / "splits"
    manifest = pd.read_parquet(split_dir / "split_manifest.parquet")
    metadata = json.loads((split_dir / "split_metadata.json").read_text(encoding="utf-8"))
    split_hash = stable_split_hash(manifest)
    if not (split_hash == metadata["split_hash"] == EXPECTED_SPLIT_HASH):
        raise ValueError("Approved split hash mismatch.")

    transactions = pd.read_parquet(ROOT / "data" / "processed" / "transactions.parquet")
    feature_dir = ROOT / "data" / "features" / "behavioral_v1"
    behavioral = {s: pd.read_parquet(feature_dir / f"{s}.parquet") for s in SPLITS}

    context = (
        transactions[CONTEXT_COLUMNS]
        .merge(pd.concat(behavioral.values(), ignore_index=True), on="trans_num",
               how="left", validate="one_to_one")
    )
    context["trans_num"] = context["trans_num"].astype("string")

    loaded = {}
    for feature_set in feature_sets:
        if feature_set == "baseline_v1":
            frames = {s: pd.read_parquet(split_dir / f"{s}.parquet") for s in SPLITS}
        elif feature_set == "behavioral_v1":
            ts = transactions.set_index("trans_num")["timestamp"]
            frames = {}
            for s in SPLITS:
                X, y, ids = prepare_split(transactions, manifest, behavioral[s], s)
                frame = X.copy()
                frame["trans_num"] = ids
                frame["is_fraud"] = y.astype(int)
                frame["timestamp"] = ts.reindex(ids).to_numpy()
                frames[s] = frame
        else:
            raise ValueError(f"Unknown feature_set: {feature_set}")

        _check_counts(frames, EXPECTED_ROWS, EXPECTED_FRAUD)
        loaded[feature_set] = _package(frames, feature_set, split_hash, context)
    return loaded


def load_mock(feature_sets=("baseline_v1", "behavioral_v1"), data_dir=None):
    """Tiny committed sample, for tests and dry runs only."""
    data_dir = Path(data_dir or ROOT / "data" / "samples")
    tx = pd.read_csv(data_dir / "mock_transactions.csv", dtype={"trans_num": str, "cc_num": str})
    manifest = pd.read_csv(data_dir / "mock_split_manifest.csv", dtype={"trans_num": str, "split": str})

    beh_input = tx[["trans_num", "cc_num", "timestamp", "amt", "merchant", "category"]].copy()
    beh_input["timestamp"] = pd.to_datetime(beh_input["timestamp"]).astype("datetime64[ns]")
    beh_input["merchant"] = beh_input["merchant"].astype(str)
    beh_input["category"] = beh_input["category"].astype(str)
    behavioral = build_behavioral_features(beh_input, manifest)

    df = tx.merge(behavioral, on="trans_num", how="left", validate="one_to_one")
    df = df.merge(manifest, on="trans_num", how="left", validate="one_to_one")
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values(["timestamp", "trans_num"], kind="stable")
    frames = {s: df[df["split"] == s].copy() for s in SPLITS}
    _check_counts(frames, None, None)

    context = df[CONTEXT_COLUMNS + list(FEATURES)].copy()
    context["trans_num"] = context["trans_num"].astype("string")
    split_hash = stable_split_hash(manifest)
    return {fs: _package(frames, fs, split_hash, context) for fs in feature_sets}
