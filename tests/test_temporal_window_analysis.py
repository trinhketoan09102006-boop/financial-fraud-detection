import copy
import hashlib
import numpy as np
import pandas as pd
import pytest
from src.features.temporal_window_analysis import ROOT,DA,FA,load,validate,deltas,pinned_table,verify_text,main

def test_protocol_reuse_features_and_missing_counts():
    c,t,f,h,tm,fm,hm,l=load(); a,b,defs=validate(c,t,f,h,tm,fm,hm,l)
    assert list(a.index)==[f'TW{i}' for i in range(5)]
    assert defs.feature_count.tolist()==[9,10,10,10,12]
    assert pd.isna(a.loc['TW0','source_n']) and pd.isna(a.loc['TW4','source_n_fraud'])
    assert a.loc['TW0','n']==207468 and a.loc['TW4','n_fraud']==1171
    assert a.loc['TW0','count_source']=='feature_ablation.csv FA0'
    assert a.loc['TW4','count_source']=='feature_ablation.csv FA1'

def test_missing_duplicate_metrics_and_threshold():
    c,t,f,h,tm,fm,hm,l=load()
    for bad in (t.iloc[:-1],pd.concat([t,t.iloc[:1]]),t.assign(average_precision=2)):
        with pytest.raises(ValueError):validate(c,bad,f,h,tm,fm,hm,l)
    h=h.copy();h.loc[h.study.eq('temporal_window') & h.experiment_id.eq('TW1'),'threshold']=.9
    with pytest.raises(ValueError,match='Threshold'):validate(c,t,f,h,tm,fm,hm,l)

def test_reuse_identity_and_membership_rejection():
    c,t,f,h,tm,fm,hm,l=load();bad=copy.deepcopy(tm);bad['models']['TW4']['model_sha256']='broken'
    with pytest.raises(ValueError,match='identity'):validate(c,t,f,h,bad,fm,hm,l)
    bad=copy.deepcopy(tm);bad['models']['TW1']['features'][7]='incorrect'
    with pytest.raises(ValueError,match='Features'):validate(c,t,f,h,bad,fm,hm,l)
    f=f.copy();f.loc[f.experiment_id.eq('FA0'),'average_precision']=.1
    with pytest.raises(ValueError,match='Reuse metric'):validate(c,t,f,h,tm,fm,hm,l)

def test_deltas_and_zero_denominator():
    a=pd.DataFrame({'average_precision':[.5,.6]},index=['TW0','TW1']);x=deltas(a,'TW0')
    assert x.loc['TW1','ap_delta']==pytest.approx(.1) and x.loc['TW1','delta_pp']==pytest.approx(10) and x.loc['TW1','relative_percent']==pytest.approx(20)
    a.loc['TW0','average_precision']=0;assert np.isnan(deltas(a,'TW0').loc['TW1','relative_percent'])

def test_pinned_provenance_and_checksums():
    assert not pinned_table(DA,'frequency_fraud_rate.csv').empty
    assert not pinned_table(FA,'key_findings.csv').empty
    raw=b'one\ntwo\n';sha=lambda b:hashlib.sha256(b).hexdigest()
    assert verify_text(raw,sha(raw))=='EXACT_MATCH'
    assert verify_text(raw,sha(b'one\r\ntwo\r\n'))=='LINE_ENDING_EQUIVALENT'
    with pytest.raises(ValueError):verify_text(raw,sha(b'bad'))

def test_output_isolation():
    with pytest.raises(ValueError):main(['--output-dir',str(ROOT/'data'/'tw01')])

def test_report_links_and_output_hashes(tmp_path):
    import json,re
    out=tmp_path/'results'; report=tmp_path/'report.md';main(['--output-dir',str(out),'--report-path',str(report)])
    meta=json.loads((out/'metadata.json').read_text(encoding='utf-8'))
    for name,expected in meta['output_hashes'].items(): assert hashlib.sha256((out/name).read_bytes()).hexdigest()==expected
    assert hashlib.sha256(report.read_bytes()).hexdigest()==meta['report_sha256']
    assert all((report.parent/path).exists() for path in re.findall(r'\]\(([^)]+)\)',report.read_text(encoding='utf-8')))
    assert meta['model_binary_verification']=='NOT_VERIFIED' and not meta['test_labels_accessed']
    gap=pd.read_csv(out/'tables/generalization_gap.csv')
    assert np.allclose(gap.holdout_minus_tuning_ap,gap.holdout_ap-gap.tuning_ap)
    incremental=pd.read_csv(out/'tables/incremental_gain_vs_1h.csv')
    for _,group in incremental.groupby('split'):
        ref=group.loc[group.experiment_id.eq('TW1'),'average_precision'].iloc[0]
        assert np.allclose(group.ap_delta,group.average_precision-ref)
