"""FA-01 aggregate-only analysis; never reads transaction data or trains models."""
from __future__ import annotations
import argparse
import hashlib
import io
import json
import subprocess
from pathlib import Path
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
DA01 = 'c6be9cb0c80a361ebd0b17c1009252c05ff7e535'
SPLIT = 'aabb7d14153b48bc353dc84d25b624cce1b74f321edb74edfc6138ba08faf5b8'
IDS = [f'FA{i}' for i in range(6)]
NAMES = ['baseline', 'frequency', 'amount', 'temporal', 'novelty', 'all']

def verify_text_checksum(raw, expected):
    digest=lambda b:hashlib.sha256(b).hexdigest()
    if digest(raw)==expected: return 'EXACT_MATCH'
    if digest(raw.replace(b'\r\n',b'\n').replace(b'\n',b'\r\n'))==expected: return 'LINE_ENDING_EQUIVALENT'
    raise ValueError('Text checksum mismatch')

def load_experiment_results(root=ROOT):
    root = Path(root)
    config = yaml.safe_load((root/'configs/models/lightgbm_optimization.yaml').read_text())
    base = root/'results/lightgbm/sparkov'
    tuning = pd.read_csv(base/'feature_ablation/fa_tuning_v1/feature_ablation.csv')
    holdout = pd.read_csv(base/'development_holdout/lightgbm_extended_v1/holdout_results.csv')
    holdout = holdout.loc[holdout.study.eq('feature_ablation')].copy()
    read = lambda p: json.loads((base/p).read_text(encoding='utf-8'))
    return config, tuning, holdout, read('feature_ablation/fa_tuning_v1/run_metadata.json'), read('development_holdout/lightgbm_extended_v1/run_metadata.json'), read('study_locks/lightgbm_extended_v1.json')

def validate_feature_groups(config, metadata, lock):
    groups = config['feature_groups']; defs = config['feature_ablation']
    expected = {'frequency':['txn_count_1h','txn_count_24h','txn_count_7d'], 'amount':['hist_amt_mean','hist_amt_std','amt_ratio'], 'temporal':['txn_recency','hour_deviation'], 'novelty':['is_new_merchant','is_new_category']}
    if groups != expected or [defs[x] for x in IDS] != [[],['frequency'],['amount'],['temporal'],['novelty'],list(expected)]: raise ValueError('Feature group configuration mismatch')
    models = {x['experiment_id']:x for x in lock['models'] if x['study']=='feature_ablation'}
    base = metadata['models']['FA0']; numeric = base['numeric_features']; categorical = base['categorical_features']
    if len(numeric)!=7 or len(categorical)!=2: raise ValueError('Baseline feature count mismatch')
    rows=[]
    for exp in IDS:
        m=metadata['models'][exp]; selected=[f for g in defs[exp] for f in groups[g]]
        features=m['features']; model_numeric=m['numeric_features']
        if len(model_numeric)!=len(numeric)+len(selected) or model_numeric[:len(numeric)]!=numeric or set(model_numeric[len(numeric):])!=set(selected) or len(set(model_numeric))!=len(model_numeric) or features!=model_numeric+categorical or models[exp]['features']!=features or models[exp]['numeric_features']!=model_numeric or m['categorical_features']!=categorical: raise ValueError('Feature membership/order mismatch: '+exp)
        for i,f in enumerate(features): rows.append({'experiment_id':exp,'position':i,'feature':f,'group':next((g for g,fs in groups.items() if f in fs),'baseline')})
    return pd.DataFrame(rows)

def validate_experiment_protocol(config, tuning, holdout, meta, hmeta, lock):
    for frame in (tuning,holdout):
        if frame.experiment_id.duplicated().any() or set(frame.experiment_id)!=set(IDS): raise ValueError('Experiment coverage or duplicate IDs')
        for col in ['average_precision','roc_auc','precision','recall','f1','fpr','threshold']:
            if frame[col].isna().any() or not frame[col].between(0,1).all(): raise ValueError('Invalid metric: '+col)
        if not (frame.tp+frame.fp+frame.tn+frame.fn).eq(frame.n).all() or not (frame.tp+frame.fn).eq(frame.n_fraud).all(): raise ValueError('Confusion matrix mismatch')
    if not (config['protocol']==meta['protocol']==hmeta['protocol']==lock['protocol']): raise ValueError('Protocol mismatch')
    for key in ('split_hash','development_split_hash'):
        if not meta[key]==hmeta[key]==lock[key] or not tuning[key].eq(meta[key]).all(): raise ValueError('Split mismatch')
    if meta['split_hash']!=SPLIT or meta['dataset']!='sparkov' or hmeta['test_used'] or meta['test_used']: raise ValueError('Dataset/test policy mismatch')
    if not tuning.seed.eq(42).all() or not tuning.sampling_strategy.eq('none').all() or not tuning.threshold_source.eq('tuning').all() or not holdout.threshold_source.eq('tuning').all(): raise ValueError('Seed, sampling or threshold protocol mismatch')
    if not tuning.n.eq(meta['tuning_rows']).all() or not tuning.n_fraud.eq(meta['tuning_fraud']).all() or not holdout.n.eq(hmeta['holdout_rows']).all() or not holdout.n_fraud.eq(hmeta['holdout_fraud']).all(): raise ValueError('Sample counts mismatch')
    locked={m['experiment_id']:m for m in lock['models'] if m['study']=='feature_ablation'}
    params=meta['models']['FA0']['params']
    for exp in IDS:
        a=tuning.set_index('experiment_id').loc[exp]; b=holdout.set_index('experiment_id').loc[exp]; m=meta['models'][exp]; lm=locked[exp]
        if m['params']!=params or m['params']!=lm['params'] or params['random_state']!=42 or params['class_weight'] is not None: raise ValueError('Model parameters mismatch')
        if not np.isclose(a.threshold,b.threshold,rtol=0,atol=1e-14) or not np.isclose(a.threshold,m['threshold'],rtol=0,atol=1e-14) or not np.isclose(a.threshold,lm['threshold'],rtol=0,atol=1e-14): raise ValueError('Threshold mismatch')
        if m['model_sha256']!=lm['model_sha256'] or m['model_sha256']!=b.model_sha256 or m['model_path']!=b.model_path: raise ValueError('Model identity mismatch')
        if int(a.feature_count)!=len(m['features']) or int(b.feature_count)!=len(m['features']): raise ValueError('Feature count mismatch')
        if not np.isclose(a.average_precision,b.tuning_ap,rtol=0,atol=1e-14): raise ValueError('Tuning AP mismatch')
    return pd.DataFrame([{'item':k,'value':str(v),'verification':'declared metadata; binary not verified' if k=='model_identity' else 'cross-checked'} for k,v in {'dataset':meta['dataset'],'split_hash':meta['split_hash'],'development_split_hash':meta['development_split_hash'],'fit_rows':meta['fit_rows'],'fit_fraud':meta['fit_fraud'],'tuning_rows':meta['tuning_rows'],'tuning_fraud':meta['tuning_fraud'],'holdout_rows':hmeta['holdout_rows'],'holdout_fraud':hmeta['holdout_fraud'],'cutoff':meta['cutoff'],'seed':42,'sampling':'none','target_fpr':config['protocol']['target_fpr'],'threshold_source':'tuning','metric':'sklearn average_precision_score','model_identity':'matching declared SHA256 and paths'}.items()])

def calculate_baseline_deltas(frame):
    out=frame.copy(); baseline=float(out.loc[out.experiment_id.eq('FA0'),'average_precision'].iloc[0]); out['ap_delta']=out.average_precision-baseline; out['ap_delta_pp']=100*out.ap_delta; out['ap_relative_percent']=100*out.ap_delta/baseline if baseline else np.nan; return out

def calculate_generalization_gaps(tuning,holdout):
    a=tuning[['experiment_id','average_precision']].rename(columns={'average_precision':'tuning_ap'}); b=holdout[['experiment_id','average_precision']].rename(columns={'average_precision':'holdout_ap'}); x=a.merge(b,on='experiment_id',validate='one_to_one'); x['holdout_minus_tuning_ap']=x.holdout_ap-x.tuning_ap; return x

def rank_feature_groups(tuning):
    x=tuning[['experiment_id','average_precision']].copy(); x['tuning_rank']=x.average_precision.rank(method='min',ascending=False).astype(int); return x.sort_values('tuning_rank')

def load_da01_table(name, root=ROOT, commit=DA01):
    def get(path): return subprocess.check_output(['git','show',f'{commit}:{path}'],cwd=root)
    p=f'results/features/da01/tables/{name}'; raw=get(p); meta=json.loads(get('results/features/da01/metadata.json'))
    expected=meta['output_sha256'][f'tables/{name}']; verify_text_checksum(raw,expected)
    if meta['split_hash']!=SPLIT: raise ValueError('DA01 split mismatch')
    return pd.read_csv(io.BytesIO(raw))

def load_da01_findings(root=ROOT, commit=DA01):
    return load_da01_table('key_findings.csv',root,commit)

def build_da01_relationship(findings,tuning,holdout,descriptive=None):
    td=calculate_baseline_deltas(tuning).set_index('experiment_id'); hd=calculate_baseline_deltas(holdout).set_index('experiment_id'); rows=[]
    for exp,name in zip(IDS[1:],NAMES[1:]):
        group={'frequency':'Frequency','amount':'Amount','temporal':'Temporal','novelty':'Novelty','all':None}[name]
        f=findings.loc[findings.feature_group.isin(['Frequency','Amount','Temporal','Novelty','Cold-start'])] if group is None else findings.loc[findings.feature_group.eq(group)]
        evidence='; '.join(f.behavioral_pattern.astype(str))
        if group=='Temporal' and descriptive is not None:
            a=descriptive.loc[descriptive.feature.eq('txn_recency')].set_index('label'); b=descriptive.loc[descriptive.feature.eq('hour_deviation')].set_index('label')
            evidence=f"Median recency fraud/non-fraud {a.loc[1,'median']:.1f}/{a.loc[0,'median']:.1f} seconds; median hour deviation {b.loc[1,'median']:.3f}/{b.loc[0,'median']:.3f} hours"
        rows.append({'experiment_id':exp,'group':name,'da01_evidence':evidence,'tuning_ap_delta':td.loc[exp,'ap_delta'],'holdout_ap_delta':hd.loc[exp,'ap_delta'],'limitation':'Retrospective association; DA-01 train includes tuning; no causal or independent evidence.'})
    return pd.DataFrame(rows)

def main(argv=None):
    p=argparse.ArgumentParser(); p.add_argument('--output-dir',type=Path,default=ROOT/'results/features/fa01'); p.add_argument('--report-path',type=Path,default=ROOT/'docs/trung/final_research/FA01_FEATURE_ABLATION_ANALYSIS_REPORT.md'); args=p.parse_args(argv); out=args.output_dir.resolve(); report=args.report_path.resolve(); data=(ROOT/'data').resolve(); protected=[data,(ROOT/'results/lightgbm').resolve(),(ROOT/'results/features/da01').resolve()]
    in_repo = out == ROOT.resolve() or ROOT.resolve() in out.parents
    allowed = out.parent == (ROOT/'results/features').resolve() and out.name.startswith('fa01')
    if (in_repo and not allowed) or any(out==x or x in out.parents for x in protected) or (out.exists() and (not out.is_dir() or any(out.iterdir()))): raise ValueError('Unsafe or nonempty output directory')
    if report.exists() or report == out or out in report.parents or any(report==x or x in report.parents for x in protected) or (ROOT.resolve() in report.parents and (ROOT/'docs/trung/final_research').resolve() not in report.parents): raise ValueError('Unsafe or existing report path')
    config,t,h,meta,hm,lock=load_experiment_results(); audit=validate_experiment_protocol(config,t,h,meta,hm,lock); definitions=validate_feature_groups(config,meta,lock); findings=load_da01_findings(); descriptive=load_da01_table('descriptive_statistics_by_class.csv'); relationship=build_da01_relationship(findings,t,h,descriptive)
    t=t.sort_values('experiment_id'); h=h.sort_values('experiment_id'); td=calculate_baseline_deltas(t).assign(split='tuning'); hd=calculate_baseline_deltas(h).assign(split='development_holdout'); gaps=calculate_generalization_gaps(t,h)
    tables={'experiment_protocol_audit':audit,'feature_group_definitions':definitions,'tuning_metrics':t,'development_holdout_metrics':h,'metric_comparison':gaps,'delta_vs_baseline':pd.concat([td,hd],ignore_index=True),'feature_group_ranking':rank_feature_groups(t),'generalization_gap':gaps,'da01_ablation_relationship':relationship,'key_findings':relationship}
    (out/'tables').mkdir(parents=True)
    for name,table in tables.items(): table.to_csv(out/'tables'/f'{name}.csv',index=False)
    from src.features.fa01_reporting import generate
    generate(out, report, ROOT, DA01, meta, hm, lock)
    print(f'Generated {len(tables)} tables at {out}; model binaries not checked; test labels not read.')

if __name__=='__main__': main()
