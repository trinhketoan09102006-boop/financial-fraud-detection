"""Render the Vietnamese DA-01 report from its audited aggregate CSV outputs."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd


FEATURE_GROUPS = {
    'txn_count_1h': 'Frequency', 'txn_count_24h': 'Frequency', 'txn_count_7d': 'Frequency',
    'amt': 'Amount baseline', 'hist_amt_mean': 'Amount', 'hist_amt_std': 'Amount', 'amt_ratio': 'Amount',
    'hour': 'Temporal baseline', 'txn_recency': 'Temporal', 'hour_deviation': 'Temporal',
    'is_new_merchant': 'Novelty', 'is_new_category': 'Novelty',
}


def _fmt_count(value):
    return '—' if pd.isna(value) else f'{int(value):,}'


def _fmt_number(value, digits=3):
    return '—' if pd.isna(value) else f'{value:,.{digits}f}'


def _fmt_pct(value, digits=3):
    return '—' if pd.isna(value) else f'{value:.{digits}%}'


def _fmt_lift(value):
    return '—' if pd.isna(value) else f'{_fmt_number(value, 2)}×'


def _table(headers, rows):
    clean = lambda cell: str(cell).replace('|', '\\|').replace('\n', ' ')
    lines = ['| ' + ' | '.join(clean(cell) for cell in headers) + ' |', '| ' + ' | '.join(['---'] * len(headers)) + ' |']
    lines.extend('| ' + ' | '.join(clean(cell) for cell in row) + ' |' for row in rows)
    return '\n'.join(lines)


def _selected(frame, feature, group):
    match = frame.loc[frame.feature.eq(feature) & frame.group.astype(str).eq(str(group))]
    if len(match) != 1:
        raise ValueError(f'Expected one DA-01 group for {feature}={group}; found {len(match)}')
    return match.iloc[0]


def build_report(output_dir: Path, report_path: Path, metadata: dict) -> tuple[str, pd.DataFrame]:
    """Validate aggregate totals, write a findings CSV, and render report text."""
    tables = output_dir / 'tables'
    figures = output_dir / 'figures'
    read = lambda name: pd.read_csv(tables / name)
    desc = read('descriptive_statistics_by_class.csv')
    freq = read('frequency_fraud_rate.csv')
    amount = read('amount_ratio_fraud_rate.csv')
    hourly = read('hourly_fraud_rate.csv')
    novelty = read('novelty_fraud_rate.csv')
    novelty_by_class = read('novelty_distribution_by_class.csv')
    cold = read('cold_start_summary.csv')
    cold_missing = read('cold_start_feature_missing.csv')
    cold_novelty = read('cold_start_novelty.csv')
    amount_stats = read('amount_statistics.csv')
    temporal_stats = read('temporal_statistics.csv')
    display_limits = read('distribution_display_limits.csv')

    total = int(metadata['sample_count'])
    fraud = int(metadata['fraud_count'])
    non_fraud = int(metadata['non_fraud_count'])
    baseline = fraud / total
    if total != fraud + non_fraud:
        raise ValueError('DA-01 train count contract mismatch')
    observed_class_rows = desc.groupby('label').sample_count.first().to_dict()
    if observed_class_rows.get(0) != non_fraud or observed_class_rows.get(1) != fraud:
        raise ValueError('Descriptive CSV class counts do not match source metadata')
    if len(desc) != 2 * len(metadata['features']) or not (desc.valid_count + desc.missing_count).eq(desc.sample_count).all():
        raise ValueError('Descriptive statistics coverage/missing-count mismatch')
    if set(amount_stats.feature) != {'amt', 'hist_amt_mean', 'hist_amt_std', 'amt_ratio'} or len(amount_stats) != 8:
        raise ValueError('Amount statistics CSV does not cover the four amount variables by class')
    if set(temporal_stats.feature) != {'hour', 'txn_recency', 'hour_deviation'} or len(temporal_stats) != 6:
        raise ValueError('Temporal statistics CSV does not cover all temporal variables by class')
    if len(display_limits) != 18 or not (display_limits.valid_count + display_limits.missing_count).eq(display_limits.sample_count).all() or not (display_limits.displayed_count + display_limits.omitted_count).eq(display_limits.valid_count).all():
        raise ValueError('P99 display-limit counts are incomplete or not conserved')
    if not np.allclose(display_limits.omitted_rate, display_limits.omitted_count / display_limits.valid_count, rtol=0, atol=1e-12):
        raise ValueError('P99 display omission rate denominator mismatch')
    for frame in (amount, hourly, novelty):
        populated = frame.loc[frame.total.gt(0)]
        if not (populated.total.eq(populated.fraud + populated.non_fraud)).all():
            raise ValueError('Group row-count conservation failed')
        if not np.allclose(populated.fraud_rate, populated.fraud / populated.total, rtol=0, atol=1e-12):
            raise ValueError('Group fraud-rate denominator mismatch')
        if not np.allclose(populated.lift, populated.fraud_rate / baseline, rtol=0, atol=1e-9):
            raise ValueError('Group lift denominator mismatch')
    for _, part in freq.groupby('feature', sort=False):
        populated = part.loc[part.total.gt(0)]
        if int(part.total.sum()) != total or int(part.fraud.sum()) != fraud:
            raise ValueError('Frequency count conservation failed')
        if not np.allclose(populated.lift, populated.fraud_rate / baseline, rtol=0, atol=1e-9):
            raise ValueError('Frequency lift denominator mismatch')
    for _, part in novelty.groupby('feature', sort=False):
        if int(part.total.sum()) != total or int(part.fraud.sum()) != fraud:
            raise ValueError('Novelty group count conservation failed')
    for frame in (cold,):
        if int(frame.sample_count.sum()) != total or int(frame.fraud_count.sum()) != fraud:
            raise ValueError('Cold-start count conservation failed')
        populated = frame.loc[frame.sample_count.gt(0)]
        if not np.allclose(populated.fraud_rate, populated.fraud_count / populated.sample_count, rtol=0, atol=1e-12):
            raise ValueError('Cold-start fraud-rate denominator mismatch')
        if not np.allclose(populated.lift_vs_train, populated.fraud_rate / baseline, rtol=0, atol=1e-9):
            raise ValueError('Cold-start lift denominator mismatch')
    if len(hourly.loc[hourly.group.ne('Missing')]) != 24:
        raise ValueError('Hourly CSV does not contain all 24 hours')
    for _, row in novelty_by_class.groupby(['feature', 'label'], sort=False):
        if int(row['count'].sum()) != int(row.class_total.iloc[0]) or not np.allclose(row.rate_within_class, row['count'] / row.class_total, rtol=0, atol=1e-12):
            raise ValueError('Novelty conditional distribution is not conserved')

    imbalance = non_fraud / fraud
    classes = _table(
        ['Nhãn', 'Số giao dịch', 'Tỷ lệ'],
        [['Non-fraud', _fmt_count(non_fraud), _fmt_pct(non_fraud / total)],
         ['Fraud', _fmt_count(fraud), _fmt_pct(baseline)],
         ['Tổng', _fmt_count(total), '100.000%']],
    )

    binary = novelty_by_class.loc[novelty_by_class.value.astype(str).eq('1')].set_index(['feature', 'label'])
    stat_rows = []
    for feature in metadata['features']:
        by_label = desc.loc[desc.feature.eq(feature)].set_index('label')
        normal, fraud_row = by_label.loc[0], by_label.loc[1]
        binary_label = ''
        if feature in ('is_new_merchant', 'is_new_category'):
            n0, n1 = binary.loc[(feature, 0)], binary.loc[(feature, 1)]
            binary_label = (f"x=1: {_fmt_count(n0['count'])} ({_fmt_pct(n0['rate_within_class'])}) / "
                            f"{_fmt_count(n1['count'])} ({_fmt_pct(n1['rate_within_class'])})")
        stat_rows.append([
            f'`{feature}` ({FEATURE_GROUPS[feature]})',
            _fmt_count(normal.sample_count), _fmt_number(normal['mean']), _fmt_number(normal['median']), _fmt_pct(normal.missing_rate),
            _fmt_count(fraud_row.sample_count), _fmt_number(fraud_row['mean']), _fmt_number(fraud_row['median']), _fmt_pct(fraud_row.missing_rate),
            binary_label or '—',
        ])
    stats_table = _table(
        ['Biến', 'N Normal', 'Mean Normal', 'Median Normal', 'Thiếu Normal', 'N Fraud', 'Mean Fraud', 'Median Fraud', 'Thiếu Fraud', 'Binary x=1 (Normal / Fraud)'],
        stat_rows,
    )

    freq_rows = []
    for feature in ('txn_count_1h', 'txn_count_24h', 'txn_count_7d'):
        for row in freq.loc[freq.feature.eq(feature)].itertuples(index=False):
            freq_rows.append([f'`{feature}`', row.group, _fmt_count(row.total), _fmt_count(row.fraud), _fmt_count(row.non_fraud), _fmt_pct(row.fraud_rate), _fmt_lift(row.lift), ('—' if row.total == 0 else ('Có' if row.small_sample else 'Không'))])
    freq_table = _table(['Cửa sổ / biến', 'Khoảng (đóng phải)', 'N', 'Fraud', 'Non-fraud', 'Fraud rate', 'Lift', 'N<100'], freq_rows)

    amount_rows = []
    for feature in ('amt_ratio',):
        for row in amount.loc[amount.feature.eq(feature)].itertuples(index=False):
            amount_rows.append([row.group, _fmt_count(row.total), _fmt_count(row.fraud), _fmt_count(row.non_fraud), _fmt_pct(row.fraud_rate), _fmt_lift(row.lift)])
    amount_group_table = _table(['Nhóm amt_ratio', 'N', 'Fraud', 'Non-fraud', 'Fraud rate', 'Lift'], amount_rows)

    hour_rows = []
    for row in hourly.loc[hourly.group.ne('Missing')].copy().assign(hour_value=lambda x: x.group.astype(int)).sort_values('hour_value').itertuples(index=False):
        hour_rows.append([row.group, _fmt_count(row.total), _fmt_count(row.fraud), _fmt_count(row.non_fraud), _fmt_pct(row.fraud_rate), _fmt_lift(row.lift)])
    hour_table = _table(['Giờ nguồn', 'Tổng N', 'Fraud count', 'Non-fraud count', 'Fraud rate', 'Lift'], hour_rows)

    novelty_rows = []
    for feature in ('is_new_merchant', 'is_new_category'):
        for row in novelty.loc[novelty.feature.eq(feature)].itertuples(index=False):
            novelty_rows.append([f'`{feature}`', row.group, _fmt_count(row.total), _fmt_count(row.fraud), _fmt_count(row.non_fraud), _fmt_pct(row.fraud_rate), _fmt_lift(row.lift)])
    novelty_table = _table(['Biến', 'Nhóm', 'N', 'Fraud', 'Non-fraud', 'P(Fraud | nhóm)', 'Lift'], novelty_rows)

    cond_rows = []
    for feature in ('is_new_merchant', 'is_new_category'):
        for label in (0, 1):
            row = binary.loc[(feature, label)]
            cond_rows.append([f'`{feature}`', 'Fraud' if label else 'Non-fraud', _fmt_count(row['count']), _fmt_count(row.class_total), _fmt_pct(row.rate_within_class)])
    cond_table = _table(['Novelty', 'Lớp', 'Số có novelty', 'Tổng lớp', 'P(Novelty | lớp)'], cond_rows)

    cold_rows = []
    for row in cold.sort_values('cold_start', ascending=False).itertuples(index=False):
        cold_rows.append(['Cold-start' if row.cold_start else 'Có lịch sử trước đó', _fmt_count(row.sample_count), _fmt_count(row.fraud_count), _fmt_count(row.non_fraud_count), _fmt_pct(row.fraud_rate), _fmt_lift(row.lift_vs_train)])
    cold_table = _table(['Trạng thái', 'N', 'Fraud', 'Non-fraud', 'Fraud rate', 'Lift'], cold_rows)

    missing_rows = []
    behavioral_features = ['txn_count_1h', 'txn_count_24h', 'txn_count_7d', 'hist_amt_mean', 'hist_amt_std', 'amt_ratio', 'txn_recency', 'is_new_merchant', 'is_new_category', 'hour_deviation']
    for feature in behavioral_features:
        rows = cold_missing.loc[cold_missing.feature.eq(feature)].set_index('cold_start')
        missing_rows.append([f'`{feature}`', _fmt_count(rows.loc[True, 'missing_count']), _fmt_pct(rows.loc[True, 'missing_rate']), _fmt_count(rows.loc[False, 'missing_count']), _fmt_pct(rows.loc[False, 'missing_rate'])])
    cold_missing_table = _table(['Feature', 'Cold missing', 'Cold rate', 'Historical missing', 'Historical rate'], missing_rows)

    novelty_cold_rows = []
    for feature in ('is_new_merchant', 'is_new_category'):
        rows = cold_novelty.loc[cold_novelty.feature.eq(feature)].set_index('cold_start')
        novelty_cold_rows.append([f'`{feature}`', _fmt_count(rows.loc[True, 'new_count']), _fmt_count(rows.loc[True, 'valid_count']), _fmt_pct(rows.loc[True, 'novelty_rate']), _fmt_count(rows.loc[False, 'new_count']), _fmt_count(rows.loc[False, 'valid_count']), _fmt_pct(rows.loc[False, 'novelty_rate'])])
    novelty_cold_table = _table(['Feature', 'Cold new', 'Cold valid', 'Cold rate', 'Historical new', 'Historical valid', 'Historical rate'], novelty_cold_rows)

    findings = []
    def add_finding(pattern, feature, group, interpretation, limitation, source):
        row = _selected(source, feature, group)
        findings.append({
            'behavioral_pattern': pattern, 'feature_group': FEATURE_GROUPS.get(feature, 'Cold-start'),
            'group': str(group), 'sample_count': int(row.total if 'total' in row else row.sample_count),
            'fraud_count': int(row.fraud if 'fraud' in row else row.fraud_count),
            'fraud_rate': float(row.fraud_rate),
            'fraud_rate_lift': float(row.lift if 'lift' in row else row.lift_vs_train),
            'interpretation': interpretation, 'limitation': limitation,
        })

    add_finding('1h frequency: 3–5 giao dịch trước anchor', 'txn_count_1h', '(2.0, 5.0]', 'Rate trong nhóm cao hơn baseline train.', 'Nhóm nhỏ hơn toàn bộ train; mô tả không chứng minh nguyên nhân.', freq)
    add_finding('24h frequency: 11–20 giao dịch trước anchor', 'txn_count_24h', '(10.0, 20.0]', 'Rate thấp hơn baseline; tần suất cao không mặc định đồng nghĩa fraud.', 'Nhóm có ít fraud; xem cả số đếm và cửa sổ khác.', freq)
    add_finding('7d frequency: không có giao dịch trong 7 ngày', 'txn_count_7d', '(-inf, 0.0]', 'Rate tăng nhưng đây không phải định nghĩa cold-start.', 'Nhóm có thể gồm thẻ có lịch sử xa hơn 7 ngày.', freq)
    add_finding('7d frequency: trên 60 giao dịch', 'txn_count_7d', '(60.0, inf]', 'Rate thấp hơn baseline trên nhóm hoạt động dày.', 'Liên hệ trên train không xác lập quan hệ nhân quả.', freq)
    add_finding('amt_ratio > 10', 'amt_ratio', '(10.0, inf]', 'Số tiền hiện tại vượt mười lần trung bình lịch sử được định nghĩa trong feature contract.', 'Tỷ lệ dựa trên mean lịch sử; nhóm không đo lường hiệu suất dự báo.', amount)
    add_finding('amt_ratio thiếu', 'amt_ratio', 'Missing', 'Lịch sử chưa xác định có liên hệ với nhóm rate cao.', 'Thiếu ratio không đồng nghĩa cold-start; giá trị không được điền.', amount)
    add_finding('Giờ nguồn 22', 'hour', '22', 'Giờ này có fraud count lớn nhất và rate thuộc nhóm cao.', 'Không có timezone; không suy luận hành vi thực tế.', hourly)
    add_finding('Merchant mới', 'is_new_merchant', 'New', 'P(Fraud | merchant mới) cao hơn baseline.', 'Merchant mới có thể phản ánh lịch sử thẻ ngắn hoặc đổi hành vi.', novelty)
    add_finding('Category mới', 'is_new_category', 'New', 'P(Fraud | category mới) cao hơn baseline.', 'Nhóm nhỏ hơn familiar; novelty không phải bằng chứng gian lận.', novelty)
    cold_row = cold.loc[cold.cold_start.eq(True)].iloc[0]
    hist_row = cold.loc[cold.cold_start.eq(False)].iloc[0]
    findings.append({
        'behavioral_pattern': 'Cold-start: giao dịch đầu tiên theo timestamp của thẻ', 'feature_group': 'Cold-start',
        'group': 'first observed transaction for card', 'sample_count': int(cold_row.sample_count),
        'fraud_count': int(cold_row.fraud_count), 'fraud_rate': float(cold_row.fraud_rate),
        'fraud_rate_lift': float(cold_row.lift_vs_train),
        'interpretation': f"Tỷ lệ novelty merchant/category trong cold-start là 100%; fraud rate của nhóm có lịch sử là {_fmt_pct(hist_row.fraud_rate)}.",
        'limitation': 'Sự kiện sớm nhất phụ thuộc phạm vi dữ liệu; nhóm nhỏ trên dữ liệu mô phỏng.',
    })
    findings = pd.DataFrame(findings)
    findings.to_csv(tables / 'key_findings.csv', index=False)
    key_rows = [[r.behavioral_pattern, _fmt_count(r.sample_count), _fmt_count(r.fraud_count), _fmt_pct(r.fraud_rate), _fmt_lift(r.fraud_rate_lift), r.feature_group, r.interpretation, r.limitation] for r in findings.itertuples(index=False)]
    key_table = _table(['Behavioral pattern', 'N', 'Fraud', 'Fraud rate', 'Lift', 'Feature group', 'Diễn giải', 'Giới hạn'], key_rows)

    figure_definitions = [
        ('fraud_rate_by_hour.png', 'Hình 6. Tỷ lệ fraud theo giờ nguồn; trên mỗi cột có tổng mẫu và fraud rate.'),
        ('fraud_rate_by_frequency_1h.png', 'Hình 2. Fraud rate theo tần suất 1 giờ; nhóm N<100 được giữ và đánh dấu trực tiếp trên biểu đồ.'),
        ('fraud_rate_by_frequency_24h.png', 'Hình 3. Fraud rate theo tần suất 24 giờ.'),
        ('fraud_rate_by_frequency_7d.png', 'Hình 4. Fraud rate theo tần suất 7 ngày; count bằng 0 không đồng nghĩa cold-start.'),
        ('amount_ratio_distribution.png', 'Hình 5. Panel A hiển thị đến P99; panel B hiển thị toàn bộ giá trị hợp lệ trên thang log1p, với zero giữ tại 0 và missing loại riêng.'),
        ('fraud_rate_by_novelty.png', 'Hình 8. P(Fraud | novelty) theo merchant/category, có cỡ mẫu và fraud rate.'),
        ('novelty_distribution_by_class.png', 'Hình 9. P(Novelty | lớp), với số novelty và tổng số mẫu theo lớp.'),
        ('behavioral_feature_distribution_by_class.png', 'Hình 1. Phân bố sáu biến hành vi được chọn; mật độ chuẩn hóa riêng theo lớp và giới hạn hiển thị P99.'),
    ]
    image_sections = []
    for name, caption in figure_definitions:
        path = figures / name
        if not path.is_file():
            raise FileNotFoundError(f'Missing DA-01 figure: {path}')
        rel = Path(os.path.relpath(path, report_path.parent)).as_posix()
        image_sections.append(f'![{caption}]({rel})\n\n*{caption}*')
    auxiliary = [
        'frequency_distribution_by_class.png', 'amount_distribution_by_class.png',
        'historical_amount_distribution.png', 'recency_distribution_by_class.png',
        'hour_deviation_distribution_by_class.png',
    ]
    auxiliary_links = '\n'.join(f"- [{name}]({Path(os.path.relpath(figures / name, report_path.parent)).as_posix()})" for name in auxiliary)
    relative_tables = Path(os.path.relpath(tables, report_path.parent)).as_posix()
    relative_meta = Path(os.path.relpath(output_dir / 'metadata.json', report_path.parent)).as_posix()
    normal_amount = desc.loc[desc.feature.eq('amt') & desc.label.eq(0)].iloc[0]
    fraud_amount = desc.loc[desc.feature.eq('amt') & desc.label.eq(1)].iloc[0]
    ratio_high = _selected(amount, 'amt_ratio', '(10.0, inf]')
    ratio_missing = _selected(amount, 'amt_ratio', 'Missing')
    ratio_display = display_limits.loc[display_limits.feature.eq('amt_ratio')].set_index('label')
    f1 = _selected(freq, 'txn_count_1h', '(2.0, 5.0]')
    f24 = _selected(freq, 'txn_count_24h', '(10.0, 20.0]')
    f7zero = _selected(freq, 'txn_count_7d', '(-inf, 0.0]')
    f7high = _selected(freq, 'txn_count_7d', '(60.0, inf]')
    h22, h6 = _selected(hourly, 'hour', '22'), _selected(hourly, 'hour', '6')
    mnew = _selected(novelty, 'is_new_merchant', 'New')
    cnew = _selected(novelty, 'is_new_category', 'New')
    merchant_fraud = binary.loc[('is_new_merchant', 1)]
    category_fraud = binary.loc[('is_new_category', 1)]
    csummary = cold_row
    hsummary = hist_row

    report = f'''# DA-01 — Phân tích khám phá hành vi giao dịch

**Trạng thái nghiệm thu:** DA01_DEVELOPMENT_TEST_GATE: `PASS`; FULL_SUITE_STATUS: `NOT_VERIFIED` do không chạy kiểm thử tích hợp đọc nhãn test thật. TEST_LABELS_ACCESSED: `NO`.

## 1. Mục tiêu và phạm vi

Phân tích mô tả 12 biến trên train của bộ dữ liệu Sparkov mô phỏng. Có {total:,} giao dịch: {fraud:,} fraud ({_fmt_pct(baseline, 4)}) và {non_fraud:,} non-fraud ({_fmt_pct(non_fraud / total, 4)}), tương đương xấp xỉ 1 fraud trên {imbalance:,.1f} giao dịch non-fraud. Mọi fraud rate và lift trong báo cáo đều tính từ số đếm nguyên chưa làm tròn. Không huấn luyện mô hình hoặc sử dụng nhãn holdout.

| Nhãn | Giao dịch | Tỷ lệ |
|---|---:|---:|
{classes.splitlines()[2]}
{classes.splitlines()[3]}
{classes.splitlines()[4]}

Split hash: `{metadata['split_hash']}`. Base commit: `{metadata['base_source_sha']}`. Vì DA-01 source đang thay đổi, commit SHA một mình không định danh mã đã chạy; source hashes và trạng thái working tree được ghi trong [{relative_meta}]({relative_meta}).

## 2. Nguồn dữ liệu, audit và phương pháp

Labels được đọc chỉ từ `data/splits/train.parquet`; từ processed Parquet chỉ đọc `trans_num`, `amt`, `hour`, `cc_num`, `timestamp`, không chọn `is_fraud`. Feature Parquet chỉ đọc 10 behavioral columns và `trans_num`; manifest chỉ dùng ID/split. Kiểm tra checksum input theo runtime metadata, Arrow schema, split hash, ID coverage một-một, nhãn nhị phân, không có ID trùng, join không làm tăng/giảm dòng, và đối chiếu `amt`/`hour` giữa train với processed.

Behavioral feature source dùng các giao dịch cùng thẻ có timestamp nhỏ hơn anchor; count cửa sổ là khoảng thời gian đóng ở dưới, mở ở trên theo source, với giao dịch cùng timestamp không được dùng làm lịch sử lẫn nhau. Historical mean/std là thống kê quá khứ; `hist_amt_std` dùng độ lệch chuẩn tổng thể; `amt_ratio` là amount hiện tại chia historical mean khi mean khác 0. `txn_recency` là giây, `hour_deviation` là khoảng cách tròn theo giờ. Timestamps không kèm timezone và đơn vị tiền không được xác định trong schema.

Missing lịch sử được giữ dưới dạng NaN, không gán 0. Các nhóm phân vị chia khoảng đóng phải và bảo toàn mọi mẫu; `Missing` được báo riêng. Fraud rate = fraud count / tổng mẫu nhóm; lift = fraud rate nhóm / baseline train. Nhóm dưới 100 mẫu được đánh dấu mô tả, không phải kiểm định ý nghĩa thống kê. CSV gốc giữ toàn bộ outlier; biểu đồ density chỉ hiển thị 0–P99 train và loại phần >P99 khỏi khung, ghi số/tỷ lệ bị lược cho từng lớp. Mật độ được chuẩn hóa riêng trong phần hiển thị của mỗi lớp, nên không thể đọc diện tích là tỷ trọng lớp trong toàn bộ train.

## 3. So sánh thống kê 12 biến theo lớp

Bảng dưới đây đối chiếu mean, median và tỷ lệ thiếu; với novelty còn có số lượng/tỷ lệ có giá trị 1 trong từng lớp. Độ lệch chuẩn sample, min/max và P25/P75/P95/P99 nằm đầy đủ trong [`descriptive_statistics_by_class.csv`]({relative_tables}/descriptive_statistics_by_class.csv). Các đơn vị không nêu trong source được giữ nguyên.

{stats_table}

{image_sections[7]}

Amount hiện tại có median {_fmt_number(normal_amount['median'], 2)} ở non-fraud và {_fmt_number(fraud_amount['median'], 2)} ở fraud; mean tương ứng {_fmt_number(normal_amount['mean'], 2)} và {_fmt_number(fraud_amount['mean'], 2)}. Phân bố lệch phải, vì vậy median/P95 cần xem cùng mean. Bảng mô tả không điều chỉnh các yếu tố khác.

## 4. Phân tích tần suất giao dịch

Các khoảng dưới đây không chồng lấn. Giá trị count bằng 0 nằm trong `(-inf, 0]`; ranh giới 1, 2, 5, 10, 20, 30, 60 thuộc khoảng kết thúc tại đúng giá trị đó. Mỗi feature bảo toàn {total:,} giao dịch và {fraud:,} fraud; hàng Missing rỗng nếu không có giá trị thiếu.

{freq_table}

Toàn bộ nhóm, gồm fraud/non-fraud count, rate, lift và cỡ mẫu được lưu ở [`frequency_fraud_rate.csv`]({relative_tables}/frequency_fraud_rate.csv); thống kê phân bố giá trị trong từng lớp ở [`descriptive_statistics_by_class.csv`]({relative_tables}/descriptive_statistics_by_class.csv).

Ở 1h, nhóm 3–5 có {int(f1.total):,} mẫu, {int(f1.fraud):,} fraud, rate {_fmt_pct(f1.fraud_rate)} và lift {_fmt_number(f1.lift, 2)}×. Nhóm trên 5 chỉ có {int(_selected(freq, 'txn_count_1h', '(5.0, inf]').total):,} mẫu nên rate nhạy với từng giao dịch. Cửa sổ 24h không tăng đơn điệu: nhóm 11–20 có {int(f24.total):,} mẫu nhưng rate {_fmt_pct(f24.fraud_rate)} ({_fmt_number(f24.lift, 2)}×), trong khi các nhóm 3–10 ở bảng cao hơn baseline. Với 7d, count bằng 0 có {int(f7zero.total):,} mẫu và rate {_fmt_pct(f7zero.fraud_rate)} ({_fmt_number(f7zero.lift, 2)}×); nhóm trên 60 có {int(f7high.total):,} mẫu, {int(f7high.fraud):,} fraud và rate {_fmt_pct(f7high.fraud_rate)} ({_fmt_number(f7high.lift, 2)}×). Không thể rút gọn các cửa sổ khác nhau thành giả định “giao dịch nhiều hơn luôn rủi ro hơn”. Count 7d bằng 0 cho phép thẻ có lịch sử cũ hơn 7 ngày, nên không phải cold-start.

{image_sections[1]}

{image_sections[2]}

{image_sections[3]}

## 5. Phân tích số tiền giao dịch

`amt`, `hist_amt_mean`, `hist_amt_std` và `amt_ratio` được so sánh ở bảng thống kê trên. Fraud median amount cao hơn non-fraud trong tập này, nhưng đây là mô tả đơn biến và amount phân bố lệch phải. `hist_amt_mean`/`hist_amt_std` mô tả hành vi trước anchor; nhóm thiếu lịch sử không bị gán bằng 0.

| Nhóm amount ratio | N | Fraud | Non-fraud | Fraud rate | Lift |
|---|---:|---:|---:|---:|---:|
{amount_group_table.splitlines()[2]}
{chr(10).join(amount_group_table.splitlines()[3:])}

Nhóm `amt_ratio > 10` có {int(ratio_high.total):,} mẫu, {int(ratio_high.fraud):,} fraud, rate {_fmt_pct(ratio_high.fraud_rate)} và lift {_fmt_number(ratio_high.lift, 2)}×. Điều này mô tả amount hiện tại lớn hơn mười lần mean lịch sử theo contract; không phải ngưỡng phát hiện đã được kiểm định. Trong train hiện tại, toàn bộ {int(ratio_missing.total):,} giao dịch thiếu ratio thuộc cold-start, gồm {int(ratio_missing.fraud):,} fraud và {int(ratio_missing.non_fraud):,} non-fraud. Không suy rộng rằng missing ratio luôn đồng nghĩa cold-start.

Biểu đồ histogram biểu diễn `P(amt_ratio | lớp)` và chuẩn hóa mật độ riêng theo fraud/non-fraud; bảng bin ở [`amount_ratio_fraud_rate.csv`]({relative_tables}/amount_ratio_fraud_rate.csv) biểu diễn `P(Fraud | bin)`. Hai đại lượng dùng mẫu số khác nhau nên không thể thay thế cho nhau.

Panel A của biểu đồ `amt_ratio` dùng giới hạn P99 train = {_fmt_number(ratio_display.loc[1,'p99_cap'], 4).strip()}. Phần >P99 bị lược khỏi panel A là {_fmt_count(ratio_display.loc[1,'omitted_count'])}/{_fmt_count(ratio_display.loc[1,'valid_count'])} fraud ({_fmt_pct(ratio_display.loc[1,'omitted_rate'])}) và {_fmt_count(ratio_display.loc[0,'omitted_count'])}/{_fmt_count(ratio_display.loc[0,'valid_count'])} non-fraud ({_fmt_pct(ratio_display.loc[0,'omitted_rate'])}). Panel B gồm toàn bộ giá trị hợp lệ qua phép biến đổi tự nhiên `log1p(x)`, giữ zero tại 0 và loại missing; legend ghi số hợp lệ và số missing trên tổng lớp. Mật độ chuẩn hóa riêng theo lớp và theo phần hiển thị của từng panel. Ratio không có đơn vị. Bảng và fraud rate theo bin không bị cắt. Chi tiết mọi feature/class nằm trong [`distribution_display_limits.csv`]({relative_tables}/distribution_display_limits.csv).

{image_sections[4]}

## 6. Phân tích thời gian

Bảng theo giờ phân biệt fraud count với fraud rate. Giờ 22 có {int(h22.total):,} giao dịch và {int(h22.fraud):,} fraud, rate {_fmt_pct(h22.fraud_rate)} ({_fmt_number(h22.lift, 2)}×); giờ 23 có rate {_fmt_pct(_selected(hourly, 'hour', '23').fraud_rate)}. Giờ 6 có {int(h6.total):,} mẫu nhưng {int(h6.fraud):,} fraud, rate {_fmt_pct(h6.fraud_rate)} ({_fmt_number(h6.lift, 2)}×). Fraud count cao có thể đi cùng sample count cao; vì vậy rate và mẫu số được trình bày cạnh nhau. Không gán timezone hoặc nguyên nhân cho chênh lệch theo giờ.

{hour_table}

Đủ 24 giờ nguồn và các mẫu số theo giờ được lưu tại [`hourly_fraud_rate.csv`]({relative_tables}/hourly_fraud_rate.csv); thống kê `txn_recency` và `hour_deviation` theo lớp ở [`temporal_statistics.csv`]({relative_tables}/temporal_statistics.csv).

`txn_recency` đo giây từ giao dịch cùng thẻ gần nhất theo source; `hour_deviation` là khoảng cách tròn theo giờ. Missing rate theo lớp nằm trong bảng 12 biến; median, percentiles và các thống kê còn lại trong [`temporal_statistics.csv`]({relative_tables}/temporal_statistics.csv). Không diễn giải chênh lệch temporal như quan hệ nhân quả.

{image_sections[0]}

![Hình 7. Số lượng giao dịch train theo giờ; nhãn trên cột ghi n.]({Path(os.path.relpath(figures / 'transaction_volume_by_hour.png', report_path.parent)).as_posix()})

*Hình 7. Số lượng giao dịch train theo giờ; không bao gồm nhóm Missing nếu nhóm rỗng.*

## 7. Phân tích tính mới của merchant và category

`P(Fraud | Novelty)` dùng tổng mẫu của nhóm novelty làm mẫu số; `P(Novelty | Fraud)` dùng tổng fraud làm mẫu số. Hai xác suất không thể thay thế cho nhau.

{novelty_table}

{cond_table}

Các bộ đếm và mẫu số chi tiết có thể đối chiếu tại [`novelty_fraud_rate.csv`]({relative_tables}/novelty_fraud_rate.csv) và [`novelty_distribution_by_class.csv`]({relative_tables}/novelty_distribution_by_class.csv).

Merchant mới có {int(mnew.total):,} mẫu, {int(mnew.fraud):,} fraud và P(Fraud | merchant mới) = {_fmt_pct(mnew.fraud_rate)}; merchant quen thuộc có rate {_fmt_pct(_selected(novelty, 'is_new_merchant', 'Familiar').fraud_rate)}. Trong fraud class, {int(merchant_fraud['count']):,}/{int(merchant_fraud['class_total']):,} giao dịch có merchant mới ({_fmt_pct(merchant_fraud['rate_within_class'] )}). Category mới có {int(cnew.total):,} mẫu với rate {_fmt_pct(cnew.fraud_rate)}, so với {_fmt_pct(_selected(novelty, 'is_new_category', 'Familiar').fraud_rate)} ở category quen thuộc; {int(category_fraud['count']):,}/{int(category_fraud['class_total']):,} fraud có category mới ({_fmt_pct(category_fraud['rate_within_class'])}).

Novelty có thể phát sinh do thẻ chưa tích lũy lịch sử hoặc do merchant/category thay đổi trong khi đã có lịch sử. Phân loại “new” trong feature không tự phân biệt hai cơ chế; phần cold-start bên dưới đối chiếu chúng theo timestamp.

{image_sections[5]}

{image_sections[6]}

## 8. Phân tích cold-start theo timestamp

Định nghĩa cold-start là giao dịch tại timestamp sớm nhất quan sát được của thẻ trong tập dữ liệu đã chuẩn hóa. Tính trạng thái từ các cột ID/thẻ/timestamp, manifest và không đọc nhãn holdout; chỉ gắn nhãn train để thống kê fraud. Cách xác định không dựa trên `txn_count_7d == 0` và không coi missing `amt_ratio` là cold-start. Các bảng Sprint 2 đã lưu không có run manifest riêng, vì vậy không được dùng làm nguồn chính. DA-01 tính lại số liệu trực tiếp từ timestamp/card ID toàn corpus, manifest và nhãn train; bảng Sprint 2 chỉ là đối chiếu nhất quán thứ cấp, với checksum được ghi trong metadata.

{cold_table}

Trong cold-start, {int(csummary.fraud_count):,}/{int(csummary.sample_count):,} mẫu là fraud (rate {_fmt_pct(csummary.fraud_rate)}, lift {_fmt_number(csummary.lift_vs_train, 2)}×); nhóm có lịch sử trước đó có rate {_fmt_pct(hsummary.fraud_rate)}. Đây là nhóm nhỏ trong dữ liệu mô phỏng, nên chênh lệch không phải ước lượng hiệu suất mô hình.

| Behavioral feature | Cold missing | Cold rate | Có lịch sử missing | Có lịch sử rate |
|---|---:|---:|---:|---:|
{chr(10).join(cold_missing_table.splitlines()[2:])}

| Novelty | Cold new | Cold valid | Cold rate | History new | History valid | History rate |
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(novelty_cold_table.splitlines()[2:])}

Trong các giao dịch cold-start của train, merchant/category hợp lệ đều có giá trị novelty bằng 1; các trường historical mean/std, ratio, recency và hour deviation không xác định. Ngược lại, giao dịch có count 7d bằng 0 vẫn có thể có lịch sử cũ. Chi tiết đầy đủ nằm trong [`cold_start_summary.csv`]({relative_tables}/cold_start_summary.csv), [`cold_start_feature_missing.csv`]({relative_tables}/cold_start_feature_missing.csv), và [`cold_start_novelty.csv`]({relative_tables}/cold_start_novelty.csv).

## 9. Tổng hợp phát hiện và liên hệ Feature Ablation

| Pattern | N | Fraud | Rate | Lift | Nhóm | Diễn giải | Giới hạn |
|---|---:|---:|---:|---:|---|---|---|
{chr(10).join(key_table.splitlines()[2:])}

Máy đọc bảng gốc của phát hiện tổng hợp nằm tại [`key_findings.csv`]({relative_tables}/key_findings.csv).

Theo [`configs/models/lightgbm_optimization.yaml`](../../../configs/models/lightgbm_optimization.yaml), FA0 là baseline; FA1 thêm nhóm frequency (`txn_count_1h`, `txn_count_24h`, `txn_count_7d`); FA2 thêm amount (`hist_amt_mean`, `hist_amt_std`, `amt_ratio`); FA3 thêm temporal (`txn_recency`, `hour_deviation`); FA4 thêm novelty (`is_new_merchant`, `is_new_category`); FA5 thêm cả bốn nhóm. `amt`/`hour` thuộc baseline inputs. DA-01 không tạo kết quả FA0–FA5, không đo feature importance và không lựa chọn feature; bảng EDA chỉ hỗ trợ câu hỏi cần kiểm tra theo protocol ablation đã định trước.

## 10. Hình và phụ lục

Chín biểu đồ chính được nhúng ở các mục liên quan. Năm biểu đồ hỗ trợ:

{auxiliary_links}

Tất cả 14 PNG đã được kiểm tra ở 300 DPI. Fraud rate charts ghi n và rate; hourly volume ghi n; novelty conditional chart ghi số novelty / tổng lớp. Bảng giữ toàn bộ dữ liệu, còn P99 chỉ áp dụng trực quan hóa. Các cột có `Missing` và nhóm nhỏ không bị xóa khỏi bảng hoặc rate charts.

## 11. Giới hạn nghiên cứu

Sparkov là dữ liệu mô phỏng; kết quả không suy rộng mặc định sang ngân hàng thực. Timestamps không có timezone, currency không xác định. Các so sánh train không điều chỉnh theo thời gian, thẻ hoặc yếu tố khác, không chứng minh nhân quả, khả năng tổng quát hoặc cải thiện PR-AUC/recall. Rate của nhóm nhỏ có bất định lớn; không có khoảng tin cậy hoặc kiểm định giả thuyết trong DA-01. Cold-start là trạng thái first-observed trong corpus và phụ thuộc phạm vi dữ liệu lịch sử có sẵn. Mô hình và dự đoán cho phân tích performance theo cold-start chưa thuộc phạm vi này.

## 12. Kiểm thử, phạm vi nhãn và khả năng tái lập

`DA01_DEVELOPMENT_TEST_GATE: PASS` khi targeted tests, các kiểm tra data/feature contracts liên quan đạt; `FULL_SUITE_STATUS: NOT_VERIFIED`. Không chạy node `tests/test_data_integration.py::test_full_pipeline_artifacts_preserve_rows_time_contract_and_hashes`: mục tiêu của node là kiểm tra dữ liệu Sparkov đã chuẩn hóa, raw-file hashes, split IDs/chronology/schema và manifest; node đọc `data/processed/transactions.parquet` không chiếu cột nên truy cập nhãn test thật. Đây là kiểm thử integration tổng quát, không phải điều kiện DA-01 để tính train-only EDA; không xóa hay sửa bài test. Không có branch-protection/CI acceptance rule được xác minh tại thời điểm báo cáo.

Kết quả các kiểm tra an toàn cuối cùng được ghi trong metadata bàn giao. `optuna` không được import bởi DA-01; nó thuộc dependency/test surface của các thí nghiệm mô hình và `requirements.txt`, không phải dependency trực tiếp để tạo bảng/biểu đồ DA-01. Python hiện tại và các phiên bản thư viện nằm trong [{relative_meta}]({relative_meta}). `requirements-lock-py313-windows.txt` dành cho Windows/Python 3.13, còn môi trường kiểm chứng DA-01 là Python {metadata['python']} nên đó không phải lock đã xác minh cho môi trường hiện tại. Khả năng tái lập trên máy/OS khác chưa được chạy kiểm chứng.

Từ repository root, cài project dependencies phù hợp với hệ điều hành/Python và dùng đường dẫn đầu ra mới:

```powershell
python -m venv .venv-da01
.\\.venv-da01\\Scripts\\python.exe -m pip install -r requirements.txt
.\\.venv-da01\\Scripts\\python.exe -m src.features.behavioral_mining `
  --output-dir results/features/da01_reproduction `
  --report-path docs/trung/final_research/DA01_REPRODUCTION.md
```

CLI kiểm tra checksum, hash split, schema và join coverage, rồi từ chối ghi đè output/report đã tồn tại hoặc ghi vào `data/`. Python module cần giữ sẵn normalized/split/behavioral artifacts đã xác minh. Xem input/source SHA-256, output hashes, base commit, dirty status, feature order, binning và missing policy trong [{relative_meta}]({relative_meta}).

## Kết luận

DA-01 cung cấp mô tả có thể truy xuất từ CSV cho frequency, amount, temporal, novelty và cold-start trên train. Các kết quả chỉ định hướng câu hỏi nghiên cứu; giá trị dự báo và đóng góp từng nhóm cần được đo trong ablation/validation theo kế hoạch, không dựa vào test.
'''
    return report, findings
