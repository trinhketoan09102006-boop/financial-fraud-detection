import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal
from src.features.behavioral_mining import FREQ, VARIABLES, cold_start_flags, cold_start_tables, descriptive, groups, join_train, rate
from src.features.behavioral import FEATURES


def data():
    trans=pd.DataFrame({'trans_num':['a','b','c','d'],'is_fraud':[0,1,0,1],'amt':[1.,2.,3.,4.],'hour':[0,1,1,23]})
    manifest=pd.DataFrame({'trans_num':['a','b','c','d','e'],'split':['train']*4+['test']})
    feature=pd.DataFrame({'trans_num':['a','b','c','d']})
    for col in FEATURES: feature[col]=[0.,1.,2.,3.]
    feature['txn_count_1h']=[0,1,2,5];feature['txn_count_24h']=[0,1,2,5];feature['txn_count_7d']=[0,1,2,5]
    feature['is_new_merchant']=[0,1,0,1];feature['is_new_category']=[1,0,0,1]
    feature['txn_recency']=[np.nan,1,2,3];feature['hist_amt_mean']=[np.nan,1,2,3];feature['hist_amt_std']=[np.nan,0,1,2];feature['amt_ratio']=[np.nan,1,2,3];feature['hour_deviation']=[np.nan,1,2,3]
    return trans,manifest,feature


def test_join_coverage_and_labels():
    a,m,f=data();out=join_train(a,m,f);assert len(out)==4 and out.trans_num.tolist()==a.trans_num.tolist()
    with pytest.raises(ValueError): join_train(pd.concat([a,a.iloc[:1]]),m,f)
    with pytest.raises(ValueError): join_train(a,m,f.iloc[:-1])
    bad=a.copy();bad.loc[0,'trans_num']=None
    with pytest.raises(ValueError): join_train(bad,m,f)
    bad=a.copy();bad.loc[0,'is_fraud']=2
    with pytest.raises(ValueError): join_train(bad,m,f)


def test_bins_conservation_and_missing():
    a,m,f=data();df=join_train(a,m,f)
    for c in FREQ:
        result=groups(df,c,bins=FREQ[c]); assert result.total.sum()==4 and result.fraud.sum()==2
    bins=groups(df,'txn_count_1h',bins=FREQ['txn_count_1h']);assert bins.total.tolist()==[1,1,1,1,0,0]
    assert np.isnan(rate(1,0)) and rate(1,4)==.25
    d=descriptive(df);x=d[(d.label==0)&(d.feature=='hist_amt_mean')].iloc[0];assert x.missing_count==1 and x.valid_count==1


def test_hourly_and_novelty_conditionals():
    a,m,f=data();df=join_train(a,m,f);h=groups(df,'hour',categories={i:str(i) for i in range(24)});assert h.total.sum()==4 and h.fraud.sum()==2
    assert h.loc[h.group.eq('1'),'fraud_rate'].iloc[0]==.5
    n=groups(df,'is_new_merchant',categories={0:'Familiar',1:'New'});assert n.loc[n.group.eq('New'),'fraud_rate'].iloc[0]==1
    assert (df.loc[df.is_fraud.eq(1),'is_new_merchant']==1).mean()==1


def test_reproducibility_and_train_label_isolation():
    a,m,f=data();base=join_train(a,m,f); shuffled=join_train(a.sample(frac=1,random_state=42),m,f.sample(frac=1,random_state=1));assert_frame_equal(base.sort_values('trans_num').reset_index(drop=True),shuffled.sort_values('trans_num').reset_index(drop=True));assert_frame_equal(descriptive(base).sort_values(['label','feature']).reset_index(drop=True),descriptive(shuffled).sort_values(['label','feature']).reset_index(drop=True))
    # A test-only manifest record is allowed, but supplying it as a labeled train record is rejected.
    with pytest.raises(ValueError): join_train(pd.concat([a,pd.DataFrame({'trans_num':['e'],'is_fraud':[1],'amt':[1.],'hour':[1]})],ignore_index=True),m,f)


def test_output_directory_isolation(tmp_path):
    from src.features.behavioral_mining import run, ROOT
    output=tmp_path/'existing';output.mkdir();(output/'keep.txt').write_text('safe')
    args=[tmp_path/'train',tmp_path/'features',tmp_path/'manifest',tmp_path/'processed',tmp_path/'metadata',tmp_path/'config']
    with pytest.raises(FileExistsError): run(*args,output,tmp_path/'report.md')
    assert (output/'keep.txt').read_text()=='safe'
    with pytest.raises(ValueError): run(*args,ROOT/'data'/'unsafe-output',tmp_path/'report.md')


def test_train_only_column_projection(monkeypatch):
    from src.features.behavioral_mining import load_train_frames
    calls=[]
    def fake_read(path, *, columns):
        calls.append((path,columns))
        return object()
    monkeypatch.setattr(pd, "read_parquet", fake_read)
    load_train_frames("train.parquet", "features/train.parquet", "processed.parquet")
    assert [x[0] for x in calls] == ["train.parquet", "features/train.parquet", "processed.parquet"]
    assert "is_fraud" in calls[0][1]
    assert all("is_fraud" not in cols for _,cols in calls[1:])
    assert all("test.parquet" not in path for path,_ in calls)


def test_all_frequency_boundaries_rates_and_conservation():
    trans, manifest, features = data()
    df = join_train(trans, manifest, features)
    for feature, bins in FREQ.items():
        result = groups(df, feature, bins=bins)
        assert result.total.sum() == len(df)
        assert result.fraud.sum() == int(df.is_fraud.sum())
        populated = result.loc[result.total.gt(0)]
        assert np.allclose(populated.fraud_rate, populated.fraud / populated.total)
        assert np.allclose(populated.lift, populated.fraud_rate / df.is_fraud.mean())
    one_hour = groups(df, 'txn_count_1h', bins=FREQ['txn_count_1h'])
    assert one_hour.total.tolist() == [1, 1, 1, 1, 0, 0]
    assert one_hour.fraud.tolist() == [0, 1, 0, 1, 0, 0]
    ratio = groups(df, 'amt_ratio', bins=[-np.inf, .5, 1, 2, 5, 10, np.inf])
    assert ratio.total.sum() == len(df) and ratio.fraud.sum() == int(df.is_fraud.sum())
    missing_ratio = ratio.loc[ratio.group.eq('Missing')].iloc[0]
    assert (missing_ratio.total, missing_ratio.fraud) == (1, 0)
    for feature, bins in FREQ.items():
        boundaries = bins[1:-1]
        values = pd.Series([*boundaries, bins[-2] + 1])
        boundary_frame = pd.DataFrame({'is_fraud': [0, 1] * (len(values)//2) + ([0] if len(values)%2 else []), feature: values})
        boundary_rows = groups(boundary_frame, feature, bins=bins)
        assert boundary_rows.loc[boundary_rows.total.gt(0), 'total'].tolist() == [1] * (len(bins) - 1)
        assert boundary_rows.total.sum() == len(values)

    ratio_values = [0, .5, .500001, 1, 1.000001, 2, 2.000001, 5, 5.000001, 10, 10.000001, np.nan]
    ratio_frame = pd.DataFrame({'is_fraud': [0, 1] * 6, 'amt_ratio': ratio_values})
    ratio_bins = groups(ratio_frame, 'amt_ratio', bins=[-np.inf, .5, 1, 2, 5, 10, np.inf])
    assert ratio_bins.total.tolist() == [2, 2, 2, 2, 2, 1, 1]
    assert ratio_bins.fraud.tolist() == [1, 1, 1, 1, 1, 0, 1]


def test_cold_start_uses_first_card_timestamp_and_keeps_train_only_labels():
    events = pd.DataFrame({
        'trans_num': ['a', 'b', 'c', 'd', 'e'],
        'cc_num': ['A', 'A', 'A', 'B', 'B'],
        'timestamp': pd.to_datetime([
            '2020-01-01', '2020-01-01', '2020-01-02',
            '2020-01-01', '2020-01-03',
        ]),
    })
    manifest = pd.DataFrame({
        'trans_num': events.trans_num,
        'split': ['train', 'train', 'train', 'train', 'test'],
    })
    flags = cold_start_flags(events, manifest)
    assert flags.trans_num.tolist() == ['a', 'b', 'c', 'd']
    assert flags.cold_start.tolist() == [True, True, False, True]
    trans, _, features = data()
    trans['cc_num'] = ['A', 'A', 'B', 'B']
    trans['timestamp'] = pd.to_datetime(['2020-01-01', '2020-01-02', '2020-01-01', '2020-01-03'])
    train_flags = flags
    df = join_train(trans.drop(columns=['cc_num', 'timestamp']), manifest.iloc[:4], features)
    summary, missing, novelty = cold_start_tables(df, train_flags)
    cold = summary.loc[summary.cold_start].iloc[0]
    assert (cold.sample_count, cold.fraud_count) == (3, 2)
    assert cold.fraud_rate == pytest.approx(2/3)
    first_missing = missing.loc[missing.cold_start & missing.feature.eq('amt_ratio')].iloc[0]
    assert (first_missing.missing_count, first_missing.missing_rate) == (1, pytest.approx(1/3))
    cat = novelty.loc[novelty.cold_start & novelty.feature.eq('is_new_category')].iloc[0]
    assert (cat.new_count, cat.valid_count, cat.novelty_rate) == (2, 3, pytest.approx(2/3))


@pytest.mark.parametrize('corruption', ['missing_timestamp', 'duplicate_event', 'coverage'])
def test_cold_start_rejects_bad_source_contract(corruption):
    events = pd.DataFrame({
        'trans_num': ['a', 'b'], 'cc_num': ['A', 'A'],
        'timestamp': pd.to_datetime(['2020-01-01', '2020-01-02']),
    })
    manifest = pd.DataFrame({'trans_num': ['a', 'b'], 'split': ['train', 'test']})
    if corruption == 'missing_timestamp':
        events.loc[0, 'timestamp'] = pd.NaT
    elif corruption == 'duplicate_event':
        events.loc[1, 'trans_num'] = 'a'
    else:
        events = events.iloc[:1]
    with pytest.raises(ValueError):
        cold_start_flags(events, manifest)


def test_output_path_rejects_unrelated_repository_directory(tmp_path):
    from src.features.behavioral_mining import ROOT, run
    args=[tmp_path/'train',tmp_path/'features',tmp_path/'manifest',tmp_path/'processed',tmp_path/'metadata',tmp_path/'config']
    with pytest.raises(ValueError, match='Unsafe output'):
        run(*args,ROOT/'results'/'eda'/'da01-unsafe',tmp_path/'report.md')


def test_report_markdown_escapes_pipe_headers_and_formats_missing_lift():
    from src.features.da01_reporting import _fmt_lift, _table

    table = _table(['P(Fraud | group)', 'N'], [['0.5', 3]])
    assert r'P(Fraud \| group)' in table
    assert '| 0.5 | 3 |' in table
    assert _fmt_lift(np.nan) == '—'
    assert _fmt_lift(0.5) == '0.50×'
