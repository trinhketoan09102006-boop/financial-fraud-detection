import numpy as np
import pytest
from src.features.feature_ablation_analysis import (ROOT, calculate_baseline_deltas, calculate_generalization_gaps, load_experiment_results, validate_experiment_protocol, validate_feature_groups, main)

def sources():
    return load_experiment_results()

def test_actual_contract_and_membership():
    c,t,h,m,hm,l=sources()
    assert len(validate_feature_groups(c,m,l).query("experiment_id == 'FA5'")) == 19
    assert not validate_experiment_protocol(c,t,h,m,hm,l).empty

def test_coverage_duplicates_bounds_and_protocol():
    c,t,h,m,hm,l=sources()
    for bad in (t.iloc[:-1], __import__('pandas').concat([t,t.iloc[:1]]), t.assign(average_precision=2)):
        with pytest.raises(ValueError): validate_experiment_protocol(c,bad,h,m,hm,l)
    h=h.copy(); h.loc[h.index[0],'threshold']=0.999
    with pytest.raises(ValueError): validate_experiment_protocol(c,t,h,m,hm,l)

def test_delta_and_gap_zero_denominator():
    import pandas as pd
    a=pd.DataFrame({'experiment_id':['FA0','FA1'],'average_precision':[0.5,0.6]}); b=a.assign(average_precision=[0.4,0.65])
    d=calculate_baseline_deltas(a); assert d.ap_delta.iloc[1]==pytest.approx(.1); assert d.ap_delta_pp.iloc[1]==pytest.approx(10); assert d.ap_relative_percent.iloc[1]==pytest.approx(20)
    assert calculate_generalization_gaps(a,b).holdout_minus_tuning_ap.iloc[0]==pytest.approx(-.1)
    a.loc[0,'average_precision']=0; assert np.isnan(calculate_baseline_deltas(a).ap_relative_percent.iloc[1])

def test_unsafe_output_rejected():
    with pytest.raises(ValueError): main(['--output-dir',str(ROOT/'data'/'bad')])

def test_markdown_escapes_pipes_and_hash(tmp_path):
    import hashlib
    from src.features.fa01_reporting import markdown, sha
    text = markdown(['A | B','count'], [['x | y', 2]])
    assert r'A \| B' in text and r'x \| y' in text
    file = tmp_path/'content.txt'; file.write_bytes(b'FA-01')
    assert sha(file) == hashlib.sha256(b'FA-01').hexdigest()

def test_feature_order_and_membership_rejected():
    import copy
    c,t,h,m,hm,l=sources(); altered=copy.deepcopy(m)
    altered['models']['FA1']['numeric_features'][7:9] = reversed(altered['models']['FA1']['numeric_features'][7:9])
    with pytest.raises(ValueError, match='Feature membership/order'): validate_feature_groups(c,altered,l)
    altered=copy.deepcopy(m); altered['models']['FA2']['features'][7]='unexpected'
    with pytest.raises(ValueError, match='Feature membership/order'): validate_feature_groups(c,altered,l)

def test_protocol_and_model_identity_mismatch():
    import copy
    c,t,h,m,hm,l=sources(); bad=copy.deepcopy(hm); bad['protocol']['target_fpr']=.05
    with pytest.raises(ValueError, match='Protocol mismatch'): validate_experiment_protocol(c,t,h,m,bad,l)
    h=h.copy(); h.loc[h.experiment_id.eq('FA2'),'model_sha256']='bad'
    with pytest.raises(ValueError, match='Model identity'): validate_experiment_protocol(c,t,h,m,hm,l)

def test_checksum_exact_equivalent_and_mismatch():
    import hashlib
    from src.features.feature_ablation_analysis import verify_text_checksum
    raw=b'a\nb\n'; h=lambda b:hashlib.sha256(b).hexdigest()
    assert verify_text_checksum(raw,h(raw))=='EXACT_MATCH'
    assert verify_text_checksum(raw,h(b'a\r\nb\r\n'))=='LINE_ENDING_EQUIVALENT'
    with pytest.raises(ValueError, match='checksum mismatch'): verify_text_checksum(raw,h(b'other'))

def test_pinned_da01_findings_and_missing_commit():
    from src.features.feature_ablation_analysis import load_da01_findings
    import subprocess
    assert not load_da01_findings().empty
    with pytest.raises(subprocess.CalledProcessError): load_da01_findings(commit='0000000000000000000000000000000000000000')
