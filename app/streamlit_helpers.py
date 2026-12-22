"""Presentation helpers for the Streamlit offline demo."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import tempfile
import uuid

import numpy as np
import pandas as pd

from app.offline_demo import DemoError, ROOT, run_demo


MAX_BATCH_ROWS = 20_000
SENSITIVE_OR_TARGET_COLUMNS = {
    "cc_num", "is_fraud", "source_dataset", "timestamp", "unix_time",
    "first", "last", "street", "dob",
}


def validate_batch_upload(
    frame: pd.DataFrame,
    bundle: dict,
    *,
    max_rows: int = MAX_BATCH_ROWS,
) -> pd.DataFrame:
    """Validate upload structure and return model inputs only, in contract order."""
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        raise DemoError("Upload a CSV with at least one transaction row.")
    if len(frame) > max_rows:
        raise DemoError(f"Batch has {len(frame)} rows; the local demo limit is {max_rows}.")
    if frame.columns.duplicated().any():
        duplicates = frame.columns[frame.columns.duplicated()].tolist()
        raise DemoError(f"CSV contains duplicate column names: {duplicates}")

    feature_order = list(bundle.get("feature_order", []))
    numeric = set(bundle.get("numeric_features", []))
    categorical = set(bundle.get("categorical_features", []))
    if not feature_order or set(feature_order) != numeric | categorical:
        raise DemoError("Configured feature order and numeric/categorical feature groups disagree.")
    expected = ["trans_num", *feature_order]

    forbidden = sorted(set(frame.columns) & SENSITIVE_OR_TARGET_COLUMNS)
    if forbidden:
        raise DemoError(f"CSV contains target or sensitive fields that cannot be uploaded: {forbidden}")
    missing = [column for column in expected if column not in frame.columns]
    if missing:
        behavioral_missing = [
            column for column in missing
            if column.startswith(("txn_", "hist_", "amt_ratio", "is_new_", "hour_deviation"))
        ]
        if behavioral_missing:
            raise DemoError(
                "CSV is missing required behavioral features. Supply valid past-only features; "
                f"the UI will not derive them: {behavioral_missing}"
            )
        raise DemoError(f"CSV is missing required columns: {missing}")

    expected_set = set(expected)
    observed_order = [column for column in frame.columns if column in expected_set]
    if observed_order != expected:
        raise DemoError(f"CSV feature order must be: {expected}")
    unexpected = [column for column in frame.columns if column not in expected_set]
    if unexpected:
        raise DemoError(f"CSV contains columns outside the configured model contract: {unexpected}")

    clean = frame.loc[:, expected].copy()
    ids = clean["trans_num"].astype("string").str.strip()
    if ids.isna().any() or ids.eq("").any():
        rows = (ids.isna() | ids.eq("")).to_numpy().nonzero()[0] + 2
        raise DemoError(f"trans_num is blank or missing on CSV row(s): {rows.tolist()}")
    if ids.duplicated().any():
        duplicates = ids[ids.duplicated(keep=False)].unique().tolist()
        raise DemoError(f"trans_num must be unique; duplicate ID(s): {duplicates[:10]}")
    clean["trans_num"] = ids

    errors: list[str] = []
    for column in feature_order:
        if column in numeric:
            values = pd.to_numeric(clean[column], errors="coerce")
            numeric_values = values.to_numpy(dtype=float, na_value=np.nan)
            invalid = values.isna().to_numpy() | ~np.isfinite(numeric_values)
            if invalid.any():
                csv_rows = (np.flatnonzero(invalid) + 2).tolist()
                errors.append(f"{column}: missing/non-numeric/non-finite on row(s) {csv_rows[:20]}")
            clean[column] = values
        elif column in categorical:
            values = clean[column].astype("string").str.strip()
            invalid = values.isna() | values.eq("")
            if invalid.any():
                csv_rows = (invalid.to_numpy().nonzero()[0] + 2).tolist()
                errors.append(f"{column}: missing/blank on row(s) {csv_rows[:20]}")
            clean[column] = values
    if errors:
        raise DemoError("Invalid model input values: " + "; ".join(errors))
    return clean


def csv_template(bundle: dict) -> bytes:
    columns = ["trans_num", *list(bundle.get("feature_order", []))]
    return (",".join(columns) + "\n").encode("utf-8")


def synthetic_batch_example(bundle: dict, *, root: Path = ROOT, limit: int = 3) -> pd.DataFrame | None:
    """Return safe mock rows only when the configured feature contract matches them."""
    if bundle.get("feature_set") != "baseline_v1" or bundle.get("input_dataset_id") != "synthetic_mock_v1":
        return None
    feature_order = list(bundle.get("feature_order", []))
    input_path = root / "data/samples/mock_transactions.csv"
    manifest_path = root / "data/samples/mock_split_manifest.csv"
    if not input_path.is_file() or not manifest_path.is_file():
        return None
    manifest = pd.read_csv(manifest_path, dtype={"trans_num": "string", "split": "string"})
    ids = manifest.loc[manifest["split"].eq("validation"), "trans_num"].head(limit)
    frame = pd.read_csv(input_path, dtype={"trans_num": "string"})
    if not set(["trans_num", *feature_order]) <= set(frame.columns):
        return None
    example = frame.set_index("trans_num").reindex(ids.tolist()).reset_index()
    if example["trans_num"].isna().any():
        return None
    return validate_batch_upload(example[["trans_num", *feature_order]], bundle, max_rows=limit)


def run_uploaded_batch(
    frame: pd.DataFrame,
    config: dict,
    *,
    root: Path = ROOT,
) -> dict:
    """Run uploaded rows through the existing guarded offline demo pipeline."""
    if config.get("mode") != "development":
        raise DemoError("Batch upload is available only in development mode.")
    bundle = config.get("development", {})
    clean = validate_batch_upload(frame, bundle)
    root = Path(root).resolve()
    temp_parent = root / "data" / "processed" / ".streamlit-uploads"
    temp_parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="batch-", dir=temp_parent) as temp_name:
        temp_dir = Path(temp_name)
        input_path = temp_dir / "transactions.csv"
        manifest_path = temp_dir / "manifest.csv"
        clean.to_csv(input_path, index=False)
        pd.DataFrame({
            "trans_num": clean["trans_num"].astype("string"),
            "split": "uploaded_batch",
        }).to_csv(manifest_path, index=False)

        batch_config = deepcopy(config)
        batch_bundle = batch_config["development"]
        batch_bundle["input_path"] = input_path.relative_to(root).as_posix()
        batch_bundle["sample_manifest_path"] = manifest_path.relative_to(root).as_posix()
        batch_bundle["sample_split"] = "uploaded_batch"
        batch_bundle["split_context"] = "uploaded_batch"
        batch_bundle["input_dataset_id"] = "user_uploaded_session_only"
        batch_bundle["sample_limit"] = len(clean)
        batch_config["output_dir"] = "results/sprint2/development/batch"
        result = run_demo(batch_config, mode="development", root=root)
        # Keep the upload identity beside the generated inference row ID. The
        # input identifier remains excluded from feature_order/model input.
        result["predictions"].insert(1, "trans_num", clean["trans_num"].astype("string").to_numpy())
        return result


def run_manual_transaction(values: dict, config: dict, *, root: Path = ROOT) -> tuple[dict, str]:
    """Score one manually entered transaction using the existing demo pipeline."""
    bundle = config.get("development", {})
    synthetic_id = f"manual-{uuid.uuid4().hex}"
    row = {"trans_num": synthetic_id, **values}
    frame = pd.DataFrame([row], columns=["trans_num", *list(bundle.get("feature_order", []))])
    return run_uploaded_batch(frame, config, root=root), synthetic_id
