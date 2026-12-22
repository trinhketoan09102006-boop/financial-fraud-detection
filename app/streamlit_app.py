"""Streamlit presentation layer for the guarded offline fraud demo."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from app.offline_demo import DemoError, load_config, run_demo, sha256_file, validate_development
from app.streamlit_helpers import (
    csv_template,
    run_manual_transaction,
    run_uploaded_batch,
    synthetic_batch_example,
    validate_batch_upload,
)


ROOT = Path(__file__).resolve().parents[1]
DEVELOPMENT_CONFIG = "configs/demo.yaml"
SCENARIO_CONFIG = "configs/demo_scenarios.yaml"
NAV_ITEMS = ["Overview", "Transaction Analysis", "Batch Detection", "Demo Scenarios", "Model Information"]


def _sha(path: Path) -> str:
    return sha256_file(path) if path.is_file() else "not available"


def _result_key(source: str, config_path: str, input_digest: str = "") -> str:
    config_digest = _sha(ROOT / config_path)
    try:
        config = load_config(config_path, ROOT)
        mode = config.get("mode", "development")
        bundle = config.get(mode, {})
        artifact_digests = [
            _sha(ROOT / bundle[key])
            for key in ("model_path", "model_metadata_path", "threshold_path", "input_path", "sample_manifest_path")
            if bundle.get(key)
        ]
    except (DemoError, OSError, ValueError, KeyError):
        artifact_digests = []
    combined = hashlib.sha256("|".join([config_digest, *artifact_digests, input_digest]).encode()).hexdigest()
    return f"result:{source}:{combined}"


def _run_configured_demo(source: str, config_path: str) -> dict:
    key = _result_key(source, config_path)
    if key not in st.session_state:
        st.session_state[key] = run_demo(load_config(config_path, ROOT), root=ROOT)
    return st.session_state[key]


def _batch_result_key(config_path: str, file_digest: str) -> str:
    return _result_key("batch", config_path, file_digest)


def _feature_groups(features: list[str]) -> dict[str, list[str]]:
    groups = {
        "Transaction": [],
        "Temporal": [],
        "Customer / context": [],
        "Behavioral": [],
        "Other configured": [],
    }
    for name in features:
        if name.startswith(("txn_", "hist_", "amt_ratio", "is_new_", "hour_deviation")):
            group = "Behavioral"
        elif name in {"hour", "day_of_week", "month", "is_weekend"}:
            group = "Temporal"
        elif name in {"age_at_transaction", "merchant_distance_km", "merchant", "category"}:
            group = "Customer / context"
        elif name in {"amt"}:
            group = "Transaction"
        else:
            group = "Other configured"
        groups[group].append(name)
    return {name: values for name, values in groups.items() if values}


def _alert_style(value: object) -> str:
    if value == "FRAUD ALERT":
        return "color: #b42318; background-color: #fee4e2; font-weight: 700"
    if value == "NO ALERT":
        return "color: #067647; background-color: #dcfae6; font-weight: 700"
    return ""


def _transaction_table(
    predictions: pd.DataFrame,
    *,
    key: str,
    preserve_input_order: bool = False,
) -> pd.DataFrame:
    choice = st.selectbox("Alert filter", ["All transactions", "ALERT", "NO ALERT"], key=key)
    table = predictions.copy()
    if choice == "ALERT":
        table = table[table["predicted_label"].eq(1)]
    elif choice == "NO ALERT":
        table = table[table["predicted_label"].eq(0)]
    sort_options = [column for column in ("score", "amount", "threshold") if column in table.columns]
    if preserve_input_order:
        sort_options.insert(0, "input order")
    if sort_options:
        left, right = st.columns([2, 1])
        sort_by = left.selectbox("Sort by", sort_options, key=f"{key}-sort")
        descending = right.toggle(
            "Descending",
            value=True,
            disabled=preserve_input_order and sort_by == "input order",
            key=f"{key}-descending",
        )
        if sort_by != "input order":
            table = table.sort_values(sort_by, ascending=not descending, kind="stable")
    return table


def _overview(result: dict, info: dict, *, source_label: str) -> None:
    predictions = result["predictions"]
    count = len(predictions)
    alerts = int(predictions["predicted_label"].sum())
    no_alert = count - alerts
    alert_rate = alerts / count if count else 0.0

    split_context = str(predictions["split_context"].iloc[0]) if count and "split_context" in predictions else "batch session"
    st.caption(f"Data source: {source_label} | Split context: {split_context}")
    metrics = st.columns(4)
    metrics[0].metric("Transactions analyzed", count)
    metrics[1].metric("ALERT", alerts)
    metrics[2].metric("NO ALERT", no_alert)
    metrics[3].metric("Alert rate", f"{alert_rate:.1%}")
    st.caption("Alert rate is the share of this displayed batch flagged by the configured threshold. It is not the dataset fraud rate.")

    score_values = predictions["score"].to_numpy(dtype=float)
    threshold = float(predictions["threshold"].iloc[0]) if count else float(info["threshold"])
    bins = min(20, max(4, int(np.sqrt(max(count, 1)))))
    frequencies, edges = np.histogram(score_values, bins=bins)
    histogram = pd.DataFrame({"score_start": edges[:-1], "score_end": edges[1:], "Transactions": frequencies})
    bars = alt.Chart(histogram).mark_bar(color="#177e89", cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
        x=alt.X("score_start:Q", title="Fraud score", scale=alt.Scale(zero=False)),
        x2="score_end:Q",
        y=alt.Y("Transactions:Q", title="Transactions", scale=alt.Scale(domainMin=0)),
        tooltip=[alt.Tooltip("score_start:Q", format=".5f", title="From"), alt.Tooltip("score_end:Q", format=".5f", title="To"), "Transactions:Q"],
    )
    threshold_line = alt.Chart(pd.DataFrame({"threshold": [threshold]})).mark_rule(color="#d97706", strokeDash=[6, 4], strokeWidth=2).encode(
        x=alt.X("threshold:Q"),
        tooltip=[alt.Tooltip("threshold:Q", format=".8f", title="Decision threshold")],
    )
    st.subheader("Fraud score distribution")
    st.altair_chart((bars + threshold_line).properties(height=300).interactive(), width="stretch")
    st.caption(f"Dashed amber line: threshold {threshold:.8f}. Scores are not calibrated probabilities.")

    st.subheader("Active model")
    model_cols = st.columns(4)
    model_cols[0].metric("Model", info["model_id"])
    model_cols[1].metric("Feature set", info["feature_set"])
    model_cols[2].metric("Strategy", info.get("strategy", "not recorded"))
    model_cols[3].metric("Threshold", f"{threshold:.8f}")
    st.caption(f"{info['mode_label']} | Source: {source_label}")

    st.subheader("Transactions")
    table = _transaction_table(predictions, key=f"overview-filter-{source_label}")
    st.dataframe(table.style.map(_alert_style, subset=["alert_status"]), hide_index=True, width="stretch")


def _details(result: dict, selected_id: str) -> pd.Series:
    predictions = result["predictions"]
    details = result["transaction_details"]
    join_keys = ["sample_id"]
    if "scenario" in predictions.columns and "scenario" in details.columns:
        join_keys.append("scenario")
    combined = predictions.merge(details, on=join_keys, how="left", validate="one_to_one")
    return combined.loc[combined["sample_id"].eq(selected_id)].iloc[0]


def _decision_panel(row: pd.Series) -> None:
    score = float(row["score"])
    threshold = float(row["threshold"])
    delta = score - threshold
    status = "ALERT" if int(row["predicted_label"]) else "NO ALERT"
    if abs(delta) <= max(threshold * 0.05, 1e-12):
        st.warning(f"Near threshold: score is {abs(delta):.8f} {'above' if delta >= 0 else 'below'} the threshold. This does not change the prediction label.")
    if int(row["predicted_label"]):
        st.error(f"**{status}** - score `{score:.12g}` >= threshold `{threshold:.12g}`.")
    else:
        st.success(f"**{status}** - score `{score:.12g}` < threshold `{threshold:.12g}`. NO ALERT is not proof that the transaction is safe.")
    st.metric("Score minus threshold", f"{delta:+.8f}")


def _transaction_analysis(result: dict, info: dict, config: dict, *, allow_manual: bool = True) -> None:
    st.subheader("Transaction Analysis")
    input_methods = ["Select existing transaction", "Manual transaction input"] if allow_manual else ["Select existing transaction"]
    mode = st.radio("Input method", input_methods, horizontal=True, key=f"transaction-input-mode-{info['mode_label']}")
    if mode == "Select existing transaction":
        predictions = result["predictions"]
        selected_id = st.selectbox("Transaction", predictions["sample_id"].tolist(), key="selected-transaction")
        row = _details(result, selected_id)
        cols = st.columns(2)
        cols[0].write("**Transaction information**")
        info_cols = [c for c in ("scenario", "amount", "split_context") if c in row.index]
        cols[0].dataframe(pd.DataFrame([row[info_cols]]), hide_index=True, width="stretch")
        cols[1].write("**Model feature values**")
        feature_frame = pd.DataFrame([{name: row[name] for name in info["features"] if name in row.index}])
        with cols[1].container(key="transaction-feature-desktop"):
            st.dataframe(feature_frame, hide_index=True, width="stretch")
        with cols[1].container(key="transaction-feature-mobile"):
            for name, value in feature_frame.iloc[0].items():
                st.markdown(f"**{name}:** {value}")
        _decision_panel(row)
        return

    bundle = config["development"]
    feature_order = list(bundle["feature_order"])
    numeric_features = set(bundle["numeric_features"])
    example = synthetic_batch_example(bundle, root=ROOT, limit=20)
    behavioral = [name for name in feature_order if name.startswith(("txn_", "hist_", "amt_ratio", "is_new_", "hour_deviation"))]
    if behavioral and example is None:
        st.error("Manual scoring is unavailable: this model requires valid precomputed past-only behavioral features.")
        return
    defaults = example.iloc[0].to_dict() if example is not None and len(example) else {}
    st.caption("Manual input is a synthetic development transaction. It is scored by the verified development model.")
    st.caption("Every numeric field is required and must be finite. Zero is valid; values are not prefilled.")
    with st.form("manual-transaction-form", clear_on_submit=False):
        values: dict = {}
        groups = _feature_groups(feature_order)
        columns = st.columns(min(3, max(1, len(groups))))
        for index, (group_name, names) in enumerate(groups.items()):
            with columns[index % len(columns)]:
                st.markdown(f"**{group_name} features**")
                for name in names:
                    default = defaults.get(name)
                    if name in numeric_features:
                        try:
                            initial = float(default) if pd.notna(default) else 0.0
                        except (TypeError, ValueError):
                            initial = None
                        placeholder = f"Example: {initial:g}" if initial is not None else "Required"
                        values[name] = st.number_input(
                            name,
                            value=None,
                            placeholder=placeholder,
                            key=f"manual-{name}",
                        )
                    else:
                        options = []
                        if example is not None and name in example:
                            options = example[name].dropna().astype(str).unique().tolist()
                        if not options and default is not None:
                            options = [str(default)]
                        options = sorted(set(options)) or ["unspecified"]
                        selected = str(default) if default is not None and str(default) in options else options[0]
                        values[name] = st.selectbox(name, options, index=options.index(selected), key=f"manual-{name}")
        submitted = st.form_submit_button("Analyze Transaction", type="primary")
    if submitted:
        st.session_state.pop("manual-result", None)
        missing_numeric = [name for name in feature_order if name in numeric_features and values[name] is None]
        if missing_numeric:
            st.error(
                "Required numeric fields are blank: "
                f"{', '.join(missing_numeric)}. Enter a finite number; 0 is valid."
            )
            return
        try:
            manual_result, synthetic_id = run_manual_transaction(values, config, root=ROOT)
            signature_payload = {"values": values, "model_sha256": info["model_sha256"], "features": info["features"], "threshold": info["threshold"], "config_sha256": _sha(ROOT / DEVELOPMENT_CONFIG)}
            signature = hashlib.sha256(json.dumps(signature_payload, sort_keys=True, default=str).encode()).hexdigest()
            st.session_state["manual-result"] = (manual_result, synthetic_id, signature)
        except (DemoError, ValueError, OSError) as exc:
            st.error(f"Transaction could not be scored: {exc}")
            st.session_state.pop("manual-result", None)
    signature_payload = {"values": values, "model_sha256": info["model_sha256"], "features": info["features"], "threshold": info["threshold"], "config_sha256": _sha(ROOT / DEVELOPMENT_CONFIG)}
    current_digest = hashlib.sha256(json.dumps(signature_payload, sort_keys=True, default=str).encode()).hexdigest()
    stored = st.session_state.get("manual-result")
    if stored is not None and stored[2] == current_digest:
        manual_result, synthetic_id, _ = stored
        row = manual_result["predictions"].iloc[0].copy()
        for name, value in values.items():
            row[name] = value
        row["synthetic_transaction_id"] = synthetic_id
        st.write("**Synthetic transaction details**")
        st.dataframe(pd.DataFrame([row[["synthetic_transaction_id", *feature_order]]]), hide_index=True, width="stretch")
        _decision_panel(row)
    elif stored is not None:
        st.session_state.pop("manual-result", None)


def _batch_detection(config: dict, config_path: str) -> None:
    bundle = config["development"]
    st.subheader("Batch Detection")
    st.write("CSV must start with `trans_num`, then follow the configured feature order exactly.")
    st.caption("Maximum 20,000 rows. Target and sensitive columns are rejected. Behavioral values must be precomputed from valid past-only history.")
    col_a, col_b = st.columns(2)
    col_a.download_button("Download CSV template", csv_template(bundle), "transaction_template.csv", "text/csv", key="csv-template")
    example = synthetic_batch_example(bundle, root=ROOT, limit=3)
    if example is not None:
        col_b.download_button("Download synthetic example CSV", example.to_csv(index=False).encode("utf-8"), "synthetic_example.csv", "text/csv", key="csv-example")
    uploaded = st.file_uploader("Upload transaction CSV", type=["csv"], key="batch-upload")
    if uploaded is None:
        previous = st.session_state.pop("active-batch-key", None)
        if previous:
            st.session_state.pop(previous, None)
            st.session_state.pop(f"validated:{previous}", None)
            if st.session_state.get("latest-batch-result-key") == previous:
                st.session_state.pop("latest-batch-result-key", None)
        return

    raw = uploaded.getvalue()
    file_digest = hashlib.sha256(raw).hexdigest()
    active_key = _batch_result_key(config_path, file_digest)
    if st.session_state.get("active-batch-key") != active_key:
        previous = st.session_state.get("active-batch-key")
        if previous:
            st.session_state.pop(previous, None)
            st.session_state.pop(f"validated:{previous}", None)
        st.session_state["active-batch-key"] = active_key
    try:
        uploaded.seek(0)
        frame = pd.read_csv(uploaded)
        st.write("**Upload preview**")
        st.dataframe(frame.head(10), hide_index=True, width="stretch")
        if st.button("Validate CSV", key="validate-upload"):
            clean = validate_batch_upload(frame, bundle)
            st.session_state[f"validated:{active_key}"] = clean
        clean = st.session_state.get(f"validated:{active_key}")
        if clean is not None:
            st.success(f"Schema valid | {len(clean)} rows | feature order and required values pass.")
            if st.button("Run Detection", type="primary", key="run-upload"):
                progress = st.progress(0, text="Validating model handoff...")
                try:
                    progress.progress(30, text="Running guarded local inference...")
                    result = run_uploaded_batch(clean, config, root=ROOT)
                    progress.progress(100, text="Complete")
                    st.session_state[active_key] = result
                    st.session_state["latest-batch-result-key"] = active_key
                except (DemoError, ValueError, OSError) as exc:
                    progress.empty()
                    st.session_state.pop(active_key, None)
                    st.session_state.pop(f"validated:{active_key}", None)
                    st.error(f"Batch scoring failed: {exc}")
                else:
                    st.success(f"Scored {len(result['predictions'])} rows.")
        result = st.session_state.get(active_key)
        if result is not None:
            predictions = result["predictions"]
            c1, c2, c3 = st.columns(3)
            c1.metric("Transactions", len(predictions))
            c2.metric("ALERT", int(predictions.predicted_label.sum()))
            c3.metric("NO ALERT", int(len(predictions) - predictions.predicted_label.sum()))
            table = _transaction_table(
                predictions,
                key=f"batch-filter-{file_digest[:12]}",
                preserve_input_order=True,
            )
            st.dataframe(table.style.map(_alert_style, subset=["alert_status"]), hide_index=True, width="stretch")
            st.download_button("Download prediction CSV", predictions.to_csv(index=False).encode("utf-8"), "fraud_detection_results.csv", "text/csv", key=f"download-{file_digest[:12]}")
    except (DemoError, UnicodeDecodeError, pd.errors.ParserError, ValueError) as exc:
        st.session_state.pop(active_key, None)
        st.session_state.pop(f"validated:{active_key}", None)
        st.error(str(exc))


def _scenarios(info: dict) -> None:
    config = load_config(SCENARIO_CONFIG, ROOT)
    result = _run_configured_demo("scenarios", SCENARIO_CONFIG)
    predictions = result["predictions"]
    details = result["transaction_details"]
    st.subheader("Synthetic development scenarios")
    st.caption("Fixed synthetic validation examples. These are model outputs, not research metrics or real transaction outcomes.")
    cards = st.columns(3)
    names = {"normal": "Normal transaction", "suspicious": "Suspicious transaction", "near_threshold": "Near-threshold transaction"}
    for index, scenario in enumerate(("normal", "suspicious", "near_threshold")):
        prediction = predictions.loc[predictions["scenario"].eq(scenario)].iloc[0]
        detail = details.loc[details["scenario"].eq(scenario)].iloc[0]
        delta = float(prediction.score - prediction.threshold)
        with cards[index]:
            st.markdown(f"### {names[scenario]}")
            st.metric("Amount", f"${float(prediction.amount):,.2f}")
            st.metric("Fraud score", f"{float(prediction.score):.8f}")
            st.metric("Threshold", f"{float(prediction.threshold):.8f}")
            st.markdown(f"**{prediction.alert_status}** | score {'>=' if delta >= 0 else '<'} threshold | delta `{delta:+.8f}`")
            feature_names = [name for name in info["features"] if name in detail.index]
            st.dataframe(pd.DataFrame([{name: detail[name] for name in feature_names}]), hide_index=True, width="stretch")
    chart = alt.Chart(predictions).mark_bar().encode(
        x=alt.X("scenario:N", sort=["normal", "suspicious", "near_threshold"], title=None),
        y=alt.Y("score:Q", title="Fraud score", scale=alt.Scale(zero=True)),
        color=alt.Color("alert_status:N", scale=alt.Scale(domain=["NO ALERT", "FRAUD ALERT"], range=["#16845b", "#c62828"]), legend=alt.Legend(title="Decision")),
        tooltip=["scenario:N", alt.Tooltip("score:Q", format=".8f"), alt.Tooltip("threshold:Q", format=".8f"), "alert_status:N"],
    )
    threshold = float(predictions.threshold.iloc[0])
    line = alt.Chart(pd.DataFrame({"threshold": [threshold]})).mark_rule(color="#d97706", strokeDash=[6, 4], strokeWidth=2).encode(y="threshold:Q")
    st.altair_chart((chart + line).properties(height=320), width="stretch")
    st.caption("Near-threshold describes distance to the threshold. It is not a third prediction class.")


def _model_card(config: dict, info: dict, metadata: dict, threshold: dict) -> None:
    st.subheader("Model Card")
    fields = [
        ("Algorithm", metadata.get("algorithm", "LightGBM classifier pipeline")),
        ("Experiment ID", metadata.get("experiment_id", "not recorded")),
        ("Feature set", info["feature_set"]),
        ("Number of features", str(len(info["features"]))),
        ("Imbalance strategy", info.get("strategy", "not recorded")),
        ("Training seed", str(info.get("seed", "not recorded"))),
        ("Threshold", f"{info['threshold']:.12g}"),
        ("Threshold source", info.get("threshold_source", "not recorded")),
        ("Model verification", "SHA-256 verified against the active model config and metadata"),
        ("Status", info["mode_label"]),
        ("Limitations", "Synthetic Sparkov data; scores are not calibrated probabilities. NO ALERT does not prove safety."),
    ]
    model_fields = pd.DataFrame(fields, columns=["Field", "Value"])
    with st.container(key="model-card-desktop"):
        st.dataframe(model_fields, hide_index=True, width="stretch")
    with st.container(key="model-card-mobile"):
        for field, value in fields:
            st.markdown(f"**{field}**")
            st.write(value)
    for group, features in _feature_groups(info["features"]).items():
        with st.expander(f"{group} features ({len(features)})"):
            st.write(", ".join(features))
    with st.expander("Technical Details"):
        split_metadata_path = ROOT / "data/splits/split_metadata.json"
        try:
            split_metadata = json.loads(split_metadata_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            split_metadata = {"status": "split metadata unavailable"}
        paths = {
            "Model path": info["model_path"],
            "Model SHA-256": info["model_sha256"],
            "Metadata path": info["metadata_path"],
            "Training config path": metadata.get("model_config_path", "not recorded"),
            "Training config SHA-256": metadata.get("config_sha256", "not recorded"),
            "Threshold path": info["threshold_path"],
            "Threshold source": threshold.get("selected_on"),
            "Threshold SHA-256": info["threshold_sha256"],
            "Split hash": info["split_hash"],
            "Model commit": metadata.get("model_commit", "not recorded"),
            "Environment": metadata.get("environment", metadata.get("packages", {})),
            "Raw/split provenance metadata": split_metadata,
        }
        st.json(paths)
        st.json({"metadata": metadata, "threshold": threshold})


def _final_lock_view(config: dict) -> None:
    final = config.get("final", {})
    st.error("FINAL MODE LOCKED - approved final model handoff and protocol are not available.")
    st.write("No baseline fallback is available in Final mode.")
    st.json({
        "lock_status": final.get("lock_status"),
        "final_test_protocol_approved": final.get("final_test_protocol_approved"),
        "model_id": final.get("model_id"),
        "experiment_id": final.get("experiment_id"),
    })


def main() -> None:
    st.set_page_config(page_title="Financial Fraud Detection", page_icon="F", layout="wide")
    st.markdown(
        """
        <style>
        @media (max-width: 480px) {
            .st-key-transaction-feature-desktop,
            .st-key-model-card-desktop { display: none !important; }
            .st-key-transaction-feature-mobile,
            .st-key-model-card-mobile { display: block !important; }
            .st-key-transaction-feature-mobile,
            .st-key-model-card-mobile { overflow-wrap: anywhere; word-break: break-word; }
        }
        @media (min-width: 481px) {
            .st-key-transaction-feature-mobile,
            .st-key-model-card-mobile { display: none !important; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
    st.sidebar.title("FINANCIAL FRAUD")
    mode = st.sidebar.radio("Model mode", ["Development", "Final"], horizontal=True, key="model-mode")
    page = st.sidebar.radio("Navigation", NAV_ITEMS, key="navigation")
    config = load_config(DEVELOPMENT_CONFIG, ROOT)

    st.title("Financial Fraud Detection Dashboard")
    final_mode = mode == "Final"
    if final_mode:
        final = config.get("final", {})
        if final.get("lock_status") != "locked" or final.get("final_test_protocol_approved") is not True:
            _final_lock_view(config)
            return
        if page in {"Batch Detection", "Demo Scenarios"}:
            st.error("Final mode accepts only the locked fixed test manifest. Batch uploads and synthetic scenarios are development-only.")
            return
        try:
            from app.offline_demo import validate_final
            prepared = validate_final(config, root=ROOT)
        except (DemoError, OSError, ValueError, KeyError) as exc:
            st.error(f"Final handoff validation failed: {exc}")
            return
        bundle = config["final"]
        mode_label = "FINAL MODE"
    else:
        st.warning("DEVELOPMENT MODE - NOT FINAL MODEL")
        try:
            prepared = validate_development(config, root=ROOT)
        except (DemoError, OSError, ValueError, KeyError) as exc:
            st.error(f"Development model is not ready: {exc}")
            return
        bundle = config["development"]
        mode_label = bundle.get("label", "DEVELOPMENT MODE - NOT FINAL MODEL")
    model_path = prepared["model_path"]
    info = {
        "mode_label": mode_label,
        "model_id": bundle["model_id"],
        "feature_set": bundle["feature_set"],
        "strategy": bundle.get("strategy", prepared["metadata"].get("strategy", "not recorded")),
        "threshold": float(prepared["threshold"]["threshold"]),
        "threshold_source": prepared["threshold"].get("selected_on", bundle.get("threshold_source")),
        "features": list(bundle["feature_order"]),
        "model_path": bundle["model_path"],
        "metadata_path": bundle["model_metadata_path"],
        "threshold_path": bundle["threshold_path"],
        "model_sha256": sha256_file(model_path),
        "threshold_sha256": sha256_file(prepared["threshold_path"]),
        "split_hash": prepared["metadata"].get("split_hash"),
        "seed": prepared["metadata"].get("seed"),
    }

    if page == "Batch Detection":
        if final_mode:
            st.error("Batch upload is unavailable in Final mode.")
            return
        _batch_detection(config, DEVELOPMENT_CONFIG)
        return
    if page == "Demo Scenarios":
        if final_mode:
            st.error("Synthetic scenarios are development-only.")
            return
        _scenarios(info)
        return
    if page == "Model Information":
        _model_card(config, info, prepared["metadata"], prepared["threshold"])
        return
    if page == "Transaction Analysis":
        if final_mode:
            final_result = run_demo(config, mode="final", root=ROOT)
            _transaction_analysis(final_result, info, config, allow_manual=False)
        else:
            sample_result = _run_configured_demo("development-samples", DEVELOPMENT_CONFIG)
            _transaction_analysis(sample_result, info, config)
        return

    st.subheader("Overview")
    if final_mode:
        final_result = run_demo(config, mode="final", root=ROOT)
        _overview(final_result, info, source_label="Fixed approved final test manifest")
        return
    available_sources = ["Existing development samples", "Synthetic demo scenarios"]
    batch_keys = [key for key in st.session_state if key.startswith("result:batch:")]
    latest_batch_key = st.session_state.get("latest-batch-result-key")
    if latest_batch_key in batch_keys:
        available_sources.append("Batch results in this session")
    source_label = st.selectbox("Data source", available_sources, key="overview-source")
    if source_label == "Synthetic demo scenarios":
        result = _run_configured_demo("scenarios", SCENARIO_CONFIG)
        source = "Synthetic mock validation scenarios"
    elif source_label == "Batch results in this session":
        result = st.session_state[latest_batch_key]
        source = "Uploaded batch in this session"
    else:
        result = _run_configured_demo("development-samples", DEVELOPMENT_CONFIG)
        source = "Fixed synthetic development samples"
    _overview(result, info, source_label=source)


if __name__ == "__main__":
    main()

