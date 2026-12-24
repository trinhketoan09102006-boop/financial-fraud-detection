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
NAV_ITEMS = ["Tổng quan", "Phân tích giao dịch", "Kiểm tra hàng loạt", "Tình huống mô phỏng", "Thông tin mô hình"]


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



from app.tieng_viet import vi, bang, LABELS, DAYS, MONTHS
from app.sample_view import explain as show_contributions


def explain(row, info, model):
    frame = pd.DataFrame([{k: row[k] for k in info["features"]}])
    try:
        show_contributions(model,frame,float(row["score"]))
    except (ValueError,TypeError,AttributeError,RuntimeError,KeyError):
        st.warning("Không xác minh được tổng đóng góp TreeSHAP.")


def feature_table(row, features):
    def display(k):
        v = row[k]
        if k == "amt":
            return f"${float(v):,.2f}"
        if k == "day_of_week":
            return DAYS[int(v)]
        if k == "month":
            return MONTHS[int(v)-1]
        if k == "is_weekend":
            return "Có" if int(v) else "Không"
        if k=="category": return vi(v)
        return f"{v:.6g}" if isinstance(v, (float, np.floating)) else str(v)
    st.dataframe(pd.DataFrame({"Đặc trưng": [LABELS.get(k,k) for k in features],
                               "Giá trị": [display(k) for k in features]}),
                 hide_index=True, width="stretch")


def _feature_groups(features: list[str]) -> dict[str, list[str]]:
    groups = {
        "Giao dịch": [],
        "Thời gian": [],
        "Khách hàng và bối cảnh": [],
        "Hành vi": [],
        "Khác": [],
    }
    for name in features:
        if name.startswith(("txn_", "hist_", "amt_ratio", "is_new_", "hour_deviation")):
            group = "Hành vi"
        elif name in {"hour", "day_of_week", "month", "is_weekend"}:
            group = "Thời gian"
        elif name in {"age_at_transaction", "merchant_distance_km", "merchant", "category"}:
            group = "Khách hàng và bối cảnh"
        elif name in {"amt"}:
            group = "Giao dịch"
        else:
            group = "Khác"
        groups[group].append(name)
    return {name: values for name, values in groups.items() if values}


def _alert_style(value: object) -> str:
    if value == "CẢNH BÁO GIAN LẬN":
        return "color: #b42318; background-color: #fee4e2; font-weight: 700"
    if value == "KHÔNG CẢNH BÁO":
        return "color: #067647; background-color: #dcfae6; font-weight: 700"
    return ""


def _transaction_table(
    predictions: pd.DataFrame,
    *,
    key: str,
    preserve_input_order: bool = False,
) -> pd.DataFrame:
    choice = st.selectbox("Lọc theo cảnh báo", ["Tất cả giao dịch", "CÓ CẢNH BÁO", "KHÔNG CẢNH BÁO"], key=key)
    table = predictions.drop(columns="trans_num",errors="ignore").copy()
    if choice == "CÓ CẢNH BÁO":
        table = table[table["predicted_label"].eq(1)]
    elif choice == "KHÔNG CẢNH BÁO":
        table = table[table["predicted_label"].eq(0)]
    sort_options = [column for column in ("score", "amount", "threshold") if column in table.columns]
    if preserve_input_order:
        sort_options.insert(0, "input order")
    if sort_options:
        left, right = st.columns([2, 1])
        sort_by = left.selectbox("Sắp xếp theo", sort_options, format_func=vi, key=f"{key}-sort")
        descending = right.toggle(
            "Giảm dần",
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
    st.caption(f"Nguồn dữ liệu: {source_label} | Tập dữ liệu: {vi(split_context)}")
    metrics = st.columns(4)
    metrics[0].metric("Giao dịch đã phân tích", count)
    metrics[1].metric("CÓ CẢNH BÁO", alerts)
    metrics[2].metric("KHÔNG CẢNH BÁO", no_alert)
    metrics[3].metric("Tỷ lệ cảnh báo", f"{alert_rate:.1%}")
    st.caption("Tỷ lệ cảnh báo là tỷ lệ giao dịch đạt hoặc vượt ngưỡng trong lô đang hiển thị. Tỷ lệ gian lận thực tế có thể khác.")

    score_values = predictions["score"].to_numpy(dtype=float)
    threshold = float(predictions["threshold"].iloc[0]) if count else float(info["threshold"])
    bins = min(20, max(4, int(np.sqrt(max(count, 1)))))
    frequencies, edges = np.histogram(score_values, bins=bins)
    histogram = pd.DataFrame({"score_start": edges[:-1], "score_end": edges[1:], "Giao dịch": frequencies})
    bars = alt.Chart(histogram).mark_bar(color="#177e89", cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
        x=alt.X("score_start:Q", title="Điểm rủi ro gian lận", scale=alt.Scale(zero=False)),
        x2="score_end:Q",
        y2=alt.datum(0), y=alt.Y("Giao dịch:Q", title="Giao dịch", scale=alt.Scale(domainMin=0)),
        tooltip=[alt.Tooltip("score_start:Q", format=".5f", title="Từ"), alt.Tooltip("score_end:Q", format=".5f", title="Đến"), "Giao dịch:Q"],
    )
    threshold_line = alt.Chart(pd.DataFrame({"threshold": [threshold]})).mark_rule(color="#d97706", strokeDash=[6, 4], strokeWidth=2).encode(
        x=alt.X("threshold:Q"),
        tooltip=[alt.Tooltip("threshold:Q", format=".8f", title="Ngưỡng cảnh báo")],
    )
    st.subheader("Phân bố điểm rủi ro gian lận")
    st.altair_chart((bars + threshold_line).properties(height=300).interactive(), width="stretch")
    st.caption(f"Đường đứt nét màu cam biểu thị ngưỡng {threshold:.8f}. Điểm chưa được hiệu chỉnh thành xác suất.")

    st.subheader("Mô hình đang dùng")
    model_cols = st.columns(4)
    model_cols[0].metric("Mô hình", vi(info["model_id"]))
    model_cols[1].metric("Bộ đặc trưng", vi(info["feature_set"]))
    model_cols[2].metric("Cách lấy mẫu", vi(info.get("strategy", "Chưa ghi nhận")))
    model_cols[3].metric("Ngưỡng", f"{threshold:.8f}")
    st.caption(f"{vi(info['mode_label'])} | Nguồn: {source_label}")

    st.subheader("Giao dịch")
    table = _transaction_table(predictions, key=f"overview-filter-{source_label}")
    st.dataframe(bang(table).style.map(_alert_style, subset=["Cảnh báo"]), hide_index=True, width="stretch",
                     column_config={"Số tiền ($)": st.column_config.NumberColumn("Số tiền ($)", format="%.2f"),
                                    "Điểm rủi ro": st.column_config.NumberColumn("Điểm rủi ro", format="%.6f"),
                                    "Ngưỡng": st.column_config.NumberColumn("Ngưỡng", format="%.6f")})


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
    status = "CÓ CẢNH BÁO" if int(row["predicted_label"]) else "KHÔNG CẢNH BÁO"
    if abs(delta) <= max(threshold * 0.05, 1e-12):
        st.warning(f"Điểm sát ngưỡng, {'cao hơn' if delta >= 0 else 'thấp hơn'} ngưỡng {abs(delta):.8f}. Nhãn dự đoán vẫn giữ nguyên.")
    if int(row["predicted_label"]):
        st.error(f"**{status}** — điểm `{score:.8f}` >= ngưỡng `{threshold:.8f}`.")
    else:
        st.success(f"**{status}** — điểm `{score:.8f}` < ngưỡng `{threshold:.8f}`. Không có cảnh báo chưa đủ để kết luận giao dịch an toàn.")
    st.metric("Điểm trừ ngưỡng", f"{delta:+.8f}")


def _transaction_analysis(result: dict, info: dict, config: dict, model, *, allow_manual: bool = True) -> None:
    st.subheader("Phân tích giao dịch")
    input_methods = ["Chọn giao dịch có sẵn", "Nhập giao dịch thủ công"] if allow_manual else ["Chọn giao dịch có sẵn"]
    mode = st.radio("Cách nhập dữ liệu", input_methods, horizontal=True, key=f"transaction-input-mode-{info['mode_label']}")
    if mode == "Chọn giao dịch có sẵn":
        predictions = result["predictions"]
        selected_id = st.selectbox("Giao dịch", predictions["sample_id"].tolist(), key="selected-transaction")
        row = _details(result, selected_id)
        st.write(f"Số tiền ${float(row['amount']):,.2f} · {vi(row['split_context'])}")
        _decision_panel(row)
        explain(row, info, model)
        with st.expander("Giá trị các đặc trưng"):
            feature_table(row, info["features"])
        return

    bundle = config["development"]
    feature_order = list(bundle["feature_order"])
    numeric_features = set(bundle["numeric_features"])
    example = synthetic_batch_example(bundle, root=ROOT, limit=20)
    behavioral = [name for name in feature_order if name.startswith(("txn_", "hist_", "amt_ratio", "is_new_", "hour_deviation"))]
    if behavioral and example is None:
        st.error("Không thể chấm điểm thủ công. Mô hình cần các đặc trưng hành vi được tính trước từ lịch sử giao dịch.")
        return
    defaults = example.iloc[0].to_dict() if example is not None and len(example) else {}
    st.caption("Mô hình phát triển đã được xác minh sẽ chấm điểm giao dịch mô phỏng bạn nhập.")
    st.caption("Chọn giờ địa phương và thứ trong tuần. Hệ thống tự xác định ngày cuối tuần.")
    values = {}
    left, right = st.columns(2)
    with left:
        st.markdown("**Giao dịch và khách hàng**")
        for name in ("amt", "age_at_transaction", "merchant_distance_km"):
            values[name] = st.number_input(LABELS[name], min_value=0.0, value=None,
                                          placeholder=f"Ví dụ: {defaults.get(name, 0):.2f}",
                                          key=f"manual-{name}")
        for name in ("merchant", "category"):
            options = sorted(example[name].dropna().astype(str).unique()) if example is not None else []
            options = options or ["unspecified"]
            chosen = str(defaults.get(name, options[0]))
            values[name] = st.selectbox(LABELS[name], options, format_func=vi if name=="category" else str, index=options.index(chosen) if chosen in options else 0,
                                        key=f"manual-{name}")
    with right:
        st.markdown("**Ngày và giờ**")
        values["hour"] = st.number_input(LABELS["hour"], min_value=0, max_value=23, step=1,
                                         value=None, key="manual-hour")
        day = st.selectbox("Thứ trong tuần", DAYS, index=None, placeholder="Chọn giá trị", key="manual-day")
        month = st.selectbox("Tháng", MONTHS, index=None, placeholder="Chọn giá trị", key="manual-month")
        values["day_of_week"] = DAYS.index(day) if day else None
        values["month"] = MONTHS.index(month) + 1 if month else None
        values["is_weekend"] = int(DAYS.index(day) >= 5) if day else None
        if day:
            st.caption("Cuối tuần" if values["is_weekend"] else "Ngày trong tuần")
    submitted = st.button("Phân tích giao dịch", type="primary")
    if submitted:
        st.session_state.pop("manual-result", None)
        missing_numeric = [name for name in feature_order if name in numeric_features and name != "is_weekend" and values.get(name) is None]
        if missing_numeric:
            st.error(
                "Vui lòng nhập các trường số bắt buộc: "
                f"{', '.join(LABELS.get(k,k) for k in missing_numeric)}."
            )
            return
        try:
            manual_result, synthetic_id = run_manual_transaction(values, config, root=ROOT)
            signature_payload = {"values": values, "model_sha256": info["model_sha256"], "features": info["features"], "threshold": info["threshold"], "config_sha256": _sha(ROOT / DEVELOPMENT_CONFIG)}
            signature = hashlib.sha256(json.dumps(signature_payload, sort_keys=True, default=str).encode()).hexdigest()
            st.session_state["manual-result"] = (manual_result, synthetic_id, signature)
        except (DemoError, ValueError, OSError) as exc:
            st.error(f"Không thể chấm điểm giao dịch. Kiểm tra dữ liệu nhập.")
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
        st.write("**Chi tiết giao dịch mô phỏng**")
        _decision_panel(row)
        explain(row, info, model)
        with st.expander("Giá trị các đặc trưng"):
            feature_table(row, feature_order)
    elif stored is not None:
        st.session_state.pop("manual-result", None)


def _batch_detection(config: dict, config_path: str) -> None:
    bundle = config["development"]
    st.subheader("Kiểm tra hàng loạt")
    st.write("Cột đầu tiên của tệp CSV phải là `trans_num`. Các cột tiếp theo phải đúng thứ tự trong tệp mẫu.")
    st.caption("Tối đa 20.000 dòng. Không đưa cột nhãn hoặc dữ liệu nhạy cảm vào tệp. Quy ước thứ Hai = 0 đến Chủ nhật = 6. Đặt is_weekend = 1 vào thứ Bảy và Chủ nhật, các ngày khác = 0.")
    col_a, col_b = st.columns(2)
    col_a.download_button("Tải mẫu CSV", csv_template(bundle), "transaction_template.csv", "text/csv", key="csv-template")
    example = synthetic_batch_example(bundle, root=ROOT, limit=3)
    if example is not None:
        col_b.download_button("Tải tệp CSV minh họa", example.to_csv(index=False).encode("utf-8"), "synthetic_example.csv", "text/csv", key="csv-example")
    uploaded = st.file_uploader("Tải tệp CSV giao dịch lên", type=["csv"], key="batch-upload")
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
        frame = pd.read_csv(uploaded, dtype={"trans_num": "string"})
        st.write("**Kiểm tra dữ liệu đầu vào**")
        st.caption("Chỉ dùng dữ liệu mô phỏng. Mã nhập vào sẽ được ẩn.")
        if st.button("Kiểm tra tệp CSV", key="validate-upload"):
            clean = validate_batch_upload(frame, bundle)
            st.session_state[f"validated:{active_key}"] = clean
        clean = st.session_state.get(f"validated:{active_key}")
        if clean is not None:
            st.success(f"Cấu trúc hợp lệ | {len(clean)} dòng | thứ tự cột và các giá trị bắt buộc đều hợp lệ.")
            if st.button("Kiểm tra gian lận", type="primary", key="run-upload"):
                progress = st.progress(0, text="Đang xác minh mô hình…")
                try:
                    progress.progress(30, text="Đang chấm điểm trên máy…")
                    result = run_uploaded_batch(clean, config, root=ROOT)
                    progress.progress(100, text="Hoàn tất")
                    st.session_state[active_key] = result
                    st.session_state["latest-batch-result-key"] = active_key
                except (DemoError, ValueError, OSError) as exc:
                    progress.empty()
                    st.session_state.pop(active_key, None)
                    st.session_state.pop(f"validated:{active_key}", None)
                    st.error(f"Không thể chấm điểm hàng loạt. Kiểm tra tệp.")
                else:
                    st.success(f"Đã chấm điểm {len(result['predictions'])} dòng.")
        result = st.session_state.get(active_key)
        if result is not None:
            predictions = result["predictions"]
            c1, c2, c3 = st.columns(3)
            c1.metric("Giao dịch", len(predictions))
            c2.metric("CÓ CẢNH BÁO", int(predictions.predicted_label.sum()))
            c3.metric("KHÔNG CẢNH BÁO", int(len(predictions) - predictions.predicted_label.sum()))
            table = _transaction_table(
                predictions,
                key=f"batch-filter-{file_digest[:12]}",
                preserve_input_order=True,
            )
            st.dataframe(bang(table).style.map(_alert_style, subset=["Cảnh báo"]), hide_index=True, width="stretch",
                     column_config={"Số tiền ($)": st.column_config.NumberColumn("Số tiền ($)", format="%.2f"),
                                    "Điểm rủi ro": st.column_config.NumberColumn("Điểm rủi ro", format="%.6f"),
                                    "Ngưỡng": st.column_config.NumberColumn("Ngưỡng", format="%.6f")})
            st.download_button("Tải kết quả dự đoán (CSV)", predictions.drop(columns="trans_num",errors="ignore").to_csv(index=False).encode("utf-8-sig"), "fraud_detection_results.csv", "text/csv", key=f"download-{file_digest[:12]}")
    except (DemoError, UnicodeDecodeError, pd.errors.ParserError, ValueError) as exc:
        st.session_state.pop(active_key, None)
        st.session_state.pop(f"validated:{active_key}", None)
        st.error("CSV không hợp lệ. Kiểm tra tên, thứ tự cột, giá trị thiếu và kiểu dữ liệu.")


def _scenarios(info: dict, model) -> None:
    config = load_config(SCENARIO_CONFIG, ROOT)
    result = _run_configured_demo("scenarios", SCENARIO_CONFIG)
    predictions = result["predictions"]
    details = result["transaction_details"]
    st.subheader("Tình huống mô phỏng trong giai đoạn phát triển")
    st.caption("Các ví dụ cố định này minh họa dự đoán trên dữ liệu mô phỏng. Không dùng chúng để đánh giá hiệu quả nghiên cứu hay kết luận về giao dịch thực.")
    cards = st.columns(3)
    names = {"normal": "Giao dịch bình thường", "suspicious": "Giao dịch đáng ngờ", "near_threshold": "Giao dịch sát ngưỡng"}
    for index, scenario in enumerate(("normal", "suspicious", "near_threshold")):
        prediction = predictions.loc[predictions["scenario"].eq(scenario)].iloc[0]
        detail = details.loc[details["scenario"].eq(scenario)].iloc[0]
        delta = float(prediction.score - prediction.threshold)
        with cards[index]:
            st.markdown(f"**{names[scenario]}**")
            st.metric("Số tiền", f"${float(prediction.amount):,.2f}")
            st.metric("Điểm rủi ro gian lận", f"{float(prediction.score):.8f}")
            st.metric("Ngưỡng", f"{float(prediction.threshold):.8f}")
            st.markdown(f"**{vi(prediction.alert_status)}** | điểm {'>=' if delta >= 0 else '<'} ngưỡng | chênh lệch `{delta:+.8f}`")
            feature_names = [name for name in info["features"] if name in detail.index]
            with st.expander("Đặc trưng"):
                feature_table(detail, feature_names)
    chart = alt.Chart(bang(predictions)).mark_bar().encode(
        x=alt.X("Tình huống:N", sort=["Bình thường", "Đáng ngờ", "Sát ngưỡng"], title=None, axis=alt.Axis(labelAngle=0)),
        y=alt.Y("Điểm rủi ro:Q", title="Điểm rủi ro gian lận", scale=alt.Scale(zero=True)),
        color=alt.Color("Cảnh báo:N", scale=alt.Scale(domain=["KHÔNG CẢNH BÁO", "CẢNH BÁO GIAN LẬN"], range=["#16845b", "#c62828"]), legend=alt.Legend(title="Kết quả")),
        tooltip=["Tình huống:N", alt.Tooltip("Điểm rủi ro:Q", format=".8f"), alt.Tooltip("Ngưỡng:Q", format=".8f"), "Cảnh báo:N"],
    )
    threshold = float(predictions.threshold.iloc[0])
    line = alt.Chart(pd.DataFrame({"threshold": [threshold]})).mark_rule(color="#d97706", strokeDash=[6, 4], strokeWidth=2).encode(y="threshold:Q")
    st.altair_chart((chart + line).properties(height=320), width="stretch")
    st.caption("“Sát ngưỡng” mô tả khoảng cách đến ngưỡng. Mô hình chỉ có hai nhãn dự đoán.")
    choice=st.selectbox("Giải thích tình huống",list(names),format_func=names.get)
    selected=predictions.loc[predictions.scenario==choice,"sample_id"].item()
    explain(_details(result,selected),info,model)


def _model_card(config: dict, info: dict, metadata: dict, threshold: dict) -> None:
    st.subheader("Hồ sơ mô hình")
    fields = [
        ("Thuật toán", vi(metadata.get("algorithm", "LightGBM classifier pipeline"))),
        ("Mã thí nghiệm", metadata.get("experiment_id", "Chưa ghi nhận")),
        ("Bộ đặc trưng", vi(info["feature_set"])),
        ("Số đặc trưng", str(len(info["features"]))),
        ("Cách xử lý mất cân bằng dữ liệu", vi(info.get("strategy", "Chưa ghi nhận"))),
        ("Giá trị khởi tạo ngẫu nhiên", str(info.get("seed", "Chưa ghi nhận"))),
        ("Ngưỡng", f"{info['threshold']:.8f}"),
        ("Nguồn xác định ngưỡng", vi(info.get("threshold_source", "Chưa ghi nhận"))),
        ("Xác minh mô hình", "Đã đối chiếu SHA-256 với cấu hình và siêu dữ liệu của mô hình"),
        ("Trạng thái", vi(info["mode_label"])),
        ("Giới hạn", "Dữ liệu Sparkov là dữ liệu mô phỏng. Điểm chưa được hiệu chỉnh thành xác suất. Giao dịch không có cảnh báo vẫn có thể có rủi ro."),
    ]
    model_fields = pd.DataFrame(fields, columns=["Thuộc tính", "Giá trị"])
    with st.container(key="model-card-desktop"):
        st.dataframe(model_fields, hide_index=True, width="stretch")
    with st.container(key="model-card-mobile"):
        for field, value in fields:
            st.markdown(f"**{field}**")
            st.write(value)
    for group, features in _feature_groups(info["features"]).items():
        with st.expander(f"Đặc trưng · {group} ({len(features)})"):
            st.write(", ".join(LABELS.get(k,k) for k in features))
    with st.expander("Chi tiết kỹ thuật"):
        split_metadata_path = ROOT / "data/splits/split_metadata.json"
        try:
            split_metadata = json.loads(split_metadata_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            split_metadata = {"status": "Thiếu thông tin phân chia dữ liệu"}
        paths = {
            "Đường dẫn mô hình": info["model_path"],
            "SHA-256 của mô hình": info["model_sha256"],
            "Đường dẫn siêu dữ liệu": info["metadata_path"],
            "Đường dẫn cấu hình huấn luyện": metadata.get("model_config_path", "Chưa ghi nhận"),
            "SHA-256 của cấu hình huấn luyện": metadata.get("config_sha256", "Chưa ghi nhận"),
            "Đường dẫn tệp ngưỡng": info["threshold_path"],
            "Nguồn xác định ngưỡng": threshold.get("selected_on"),
            "SHA-256 của tệp ngưỡng": info["threshold_sha256"],
            "Mã băm phân chia dữ liệu": info["split_hash"],
            "Phiên bản mã nguồn": metadata.get("model_commit", "Chưa ghi nhận"),
            "Môi trường": metadata.get("environment", metadata.get("packages", {})),
            "Nguồn dữ liệu và cách phân chia": split_metadata,
        }
        st.json(paths)
        st.caption("Giữ nguyên tên trường kỹ thuật để đối chiếu với tệp cấu hình.")
        st.json({"Siêu dữ liệu": metadata, "Ngưỡng": threshold})


def main() -> None:
    st.set_page_config(page_title="Phát hiện gian lận", page_icon="F", layout="wide")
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
    from app.dashboard import PAGES, final_page
    st.markdown("""<style>
    .block-container {padding-top:3.5rem;max-width:1540px}
    h1 {font-size:clamp(1.35rem,2.2vw,2.1rem)!important;line-height:1.2!important}
    [data-testid=stMetric] {background:white;border-radius:14px;padding:14px;min-height:120px}
    [data-testid=stMetricLabel] p {white-space:normal;min-height:2.6em}
    [data-testid=stMetricValue] {font-size:clamp(1.25rem,2vw,1.95rem);color:#087e8b}
    </style>""",unsafe_allow_html=True)
    st.sidebar.title("Sparkov")
    import sklearn
    dev = sklearn.__version__ == "1.8.0"
    mode=st.sidebar.radio("Chế độ",["Chính thức","Phát triển"],index=int(dev),key="mode")
    if dev != (mode=="Phát triển"):
        url = "http://localhost:8501" if dev else "http://localhost:8502"
        st.link_button("Mở ứng dụng "+mode.lower()+" trong môi trường tương ứng",url)
        st.warning("Hai mô hình dùng phiên bản scikit-learn riêng. Hãy mở liên kết để chuyển môi trường.")
        return
    try:
        config=load_config(DEVELOPMENT_CONFIG,ROOT)
        if mode=="Chính thức":
            st.sidebar.caption("M4 – E8 · LightGBM")
            page=st.sidebar.radio("Điều hướng",PAGES,key="official")
            final_page(config,page)
            return
    except Exception:
        st.error("Không xác minh được dữ liệu của trang. Kiểm tra cấu hình, tệp nguồn và SHA-256.")
        return
    page=st.sidebar.radio("Điều hướng",NAV_ITEMS,key="development")
    st.warning("Chế độ phát triển · E3 · Chỉ dùng dữ liệu minh họa")
    try:
        import sklearn
        if sklearn.__version__!="1.8.0":
            raise DemoError("E3")
        prepared=validate_development(config,root=ROOT)
    except Exception:
        st.error("Chưa thể chạy E3. Cần môi trường scikit-learn 1.8.0 và gói E3 đúng SHA-256 theo hồ sơ bàn giao.")
        return
    bundle=config["development"]
    mode_label="Minh họa E3"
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

    if page == "Kiểm tra hàng loạt":
        _batch_detection(config, DEVELOPMENT_CONFIG)
        return
    if page == "Tình huống mô phỏng":
        _scenarios(info,prepared["model"])
        return
    if page == "Thông tin mô hình":
        _model_card(config, info, prepared["metadata"], prepared["threshold"])
        return
    if page == "Phân tích giao dịch":
        sample_result = _run_configured_demo("development-samples", DEVELOPMENT_CONFIG)
        _transaction_analysis(sample_result, info, config, prepared["model"])
        return

    st.subheader("Tổng quan")
    available_sources = ["Mẫu phát triển có sẵn", "Tình huống mô phỏng"]
    batch_keys = [key for key in st.session_state if key.startswith("result:batch:")]
    latest_batch_key = st.session_state.get("latest-batch-result-key")
    if latest_batch_key in batch_keys:
        available_sources.append("Kết quả xử lý hàng loạt trong phiên này")
    source_label = st.selectbox("Nguồn dữ liệu", available_sources, key="overview-source")
    if source_label == "Tình huống mô phỏng":
        result = _run_configured_demo("scenarios", SCENARIO_CONFIG)
        source = "Tình huống mô phỏng trên tập xác thực"
    elif source_label == "Kết quả xử lý hàng loạt trong phiên này":
        result = st.session_state[latest_batch_key]
        source = "Tệp đã tải lên trong phiên này"
    else:
        result = _run_configured_demo("development-samples", DEVELOPMENT_CONFIG)
        source = "Mẫu mô phỏng cố định dùng để phát triển"
    _overview(result, info, source_label=source)


if __name__ == "__main__":
    main()

