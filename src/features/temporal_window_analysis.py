"""Analyze existing temporal-window aggregates without loading models or labels."""
from pathlib import Path
import argparse, hashlib, io, json, subprocess
import numpy as np
import pandas as pd
import yaml

ROOT=Path(__file__).resolve().parents[2]
DA='c6be9cb0c80a361ebd0b17c1009252c05ff7e535'
FA='f071e18ddb6c79b90934dd9f1ed75452e48cdba1'
SPLIT='aabb7d14153b48bc353dc84d25b624cce1b74f321edb74edfc6138ba08faf5b8'
IDS=[f'TW{i}' for i in range(5)]
METRICS=['average_precision','roc_auc','precision','recall','f1','fpr','alert_rate','threshold','tp','fp','tn','fn']

def pinned(commit,path):
    return subprocess.check_output(['git','show',f'{commit}:{path}'],cwd=ROOT)

def digest(b): return hashlib.sha256(b).hexdigest()

def verify_text(raw,expected):
    if digest(raw)==expected:return 'EXACT_MATCH'
    if digest(raw.replace(b'\r\n',b'\n').replace(b'\n',b'\r\n'))==expected:return 'LINE_ENDING_EQUIVALENT'
    raise ValueError('Checksum mismatch')

def pinned_table(commit,name):
    prefix='results/features/'+('da01' if commit==DA else 'fa01')+'/'
    meta=json.loads(pinned(commit,prefix+'metadata.json')); raw=pinned(commit,prefix+'tables/'+name)
    verify_text(raw,meta['output_sha256']['tables/'+name])
    if meta['split_hash']!=SPLIT:raise ValueError('Pinned split mismatch')
    return pd.read_csv(io.BytesIO(raw))

def load():
    p=ROOT/'results/lightgbm/sparkov'; config=yaml.safe_load((ROOT/'configs/models/lightgbm_optimization.yaml').read_text()); read=lambda f:json.loads((p/f).read_text(encoding='utf-8'))
    t=pd.read_csv(p/'temporal_window/tw_tuning_v1/temporal_window.csv'); f=pd.read_csv(p/'feature_ablation/fa_tuning_v1/feature_ablation.csv'); h=pd.read_csv(p/'development_holdout/lightgbm_extended_v1/holdout_results.csv')
    return config,t,f,h,read('temporal_window/tw_tuning_v1/run_metadata.json'),read('feature_ablation/fa_tuning_v1/run_metadata.json'),read('development_holdout/lightgbm_extended_v1/run_metadata.json'),read('study_locks/lightgbm_extended_v1.json')

def validate(config,t,f,h,tm,fm,hm,lock):
    hold=h[h.study.eq('temporal_window')].copy(); fa=h[h.study.eq('feature_ablation')].set_index('experiment_id');
    for x in (t,hold):
        if x.experiment_id.duplicated().any() or set(x.experiment_id)!=set(IDS):raise ValueError('TW coverage mismatch')
    if not config['protocol']==tm['protocol']==fm['protocol']==hm['protocol']==lock['protocol']:raise ValueError('Protocol mismatch')
    if any(x['split_hash']!=SPLIT or x['development_split_hash']!=tm['development_split_hash'] for x in (fm,hm,lock)):raise ValueError('Split mismatch')
    if tm['split_hash']!=SPLIT or tm['test_used'] or hm['test_used']:raise ValueError('Test policy or split mismatch')
    if (fm['fit_rows'],fm['fit_fraud'],fm['tuning_rows'],fm['tuning_fraud'],hm['holdout_rows'],hm['holdout_fraud'])!=(829872,4797,207468,1171,259335,1538):raise ValueError('Sample contract mismatch')
    if not t.seed.eq(42).all() or not t.sampling_strategy.eq('none').all() or not t.target_fpr.eq(.01).all():raise ValueError('Seed/sampling/FPR mismatch')
    t=t.set_index('experiment_id').loc[IDS].copy(); hold=hold.set_index('experiment_id').loc[IDS].copy(); f=f.set_index('experiment_id'); locked={x['experiment_id']:x for x in lock['models'] if x['study']=='temporal_window'}
    groups=config['feature_groups']['frequency']; base=tm['models']['TW0']; numeric=base['numeric_features']; cats=base['categorical_features']; params=base['params']; definitions=[]
    for i,exp in enumerate(IDS):
        selected=[] if i==0 else groups if i==4 else [groups[i-1]]; m=tm['models'][exp]; lm=locked[exp]; features=numeric+selected+cats
        if m['features']!=features or lm['features']!=features or len(features)!=int(t.loc[exp,'feature_count']) or m['params']!=params or lm['params']!=params:raise ValueError('Features or params mismatch: '+exp)
        if m['model_sha256']!=lm['model_sha256'] or m['model_sha256']!=hold.loc[exp,'model_sha256'] or m['model_path']!=hold.loc[exp,'model_path']:raise ValueError('Model identity mismatch: '+exp)
        if not np.isclose(t.loc[exp,'threshold'],hold.loc[exp,'threshold'],rtol=0,atol=1e-14) or not np.isclose(m['threshold'],hold.loc[exp,'threshold'],rtol=0,atol=1e-14):raise ValueError('Threshold mismatch')
        for col in METRICS[:8]:
            if not (0<=t.loc[exp,col]<=1 and 0<=hold.loc[exp,col]<=1):raise ValueError('Metric out of bounds')
        for frame,n,nf in [(t,207468,1171),(hold,259335,1538)]:
            row=frame.loc[exp]
            if int(row.tp+row.fp+row.tn+row.fn)!=n or int(row.tp+row.fn)!=nf:raise ValueError('Confusion counts mismatch')
        definitions.append({'experiment_id':exp,'features':', '.join(features),'feature_count':len(features),'run_source':t.loc[exp,'run_source'],'model_sha256_declared':m['model_sha256']})
    for tw,faid in [('TW0','FA0'),('TW4','FA1')]:
        for col in METRICS:
            if not np.isclose(t.loc[tw,col],f.loc[faid,col],rtol=0,atol=1e-13) or not np.isclose(hold.loc[tw,col],fa.loc[faid,col],rtol=0,atol=1e-13):raise ValueError('Reuse metric mismatch')
        if tm['models'][tw]['model_sha256']!=fm['models'][faid]['model_sha256'] or hold.loc[tw,'model_sha256']!=fa.loc[faid,'model_sha256'] or tm['models'][tw]['model_path']!=fm['models'][faid]['model_path'] or hold.loc[tw,'model_path']!=fa.loc[faid,'model_path'] or tm['models'][tw]['features']!=fm['models'][faid]['features']:raise ValueError('Reuse identity mismatch')
    t['source_n']=t.n;t['source_n_fraud']=t.n_fraud;t['count_source']='temporal_window.csv';
    for tw,faid in [('TW0','FA0'),('TW4','FA1')]:
        if not pd.isna(t.loc[tw,'n']) or not pd.isna(t.loc[tw,'n_fraud']):raise ValueError('Unexpected reuse missingness')
        t.loc[tw,'n']=f.loc[faid,'n'];t.loc[tw,'n_fraud']=f.loc[faid,'n_fraud'];t.loc[tw,'count_source']='feature_ablation.csv '+faid
    return t,hold,pd.DataFrame(definitions)

def deltas(frame,reference):
    x=frame.copy(); base=x.loc[reference,'average_precision']; x['ap_delta']=x.average_precision-base;x['delta_pp']=100*x.ap_delta;x['relative_percent']=100*x.ap_delta/base if base else np.nan;return x

def main(argv=None):
    ap=argparse.ArgumentParser();ap.add_argument('--output-dir',type=Path,default=ROOT/'results/features/tw01');ap.add_argument('--report-path',type=Path,default=ROOT/'docs/trung/final_research/TW01_TEMPORAL_WINDOW_ANALYSIS_REPORT.md');args=ap.parse_args(argv);out=args.output_dir.resolve();report=args.report_path.resolve()
    if (ROOT.resolve() in out.parents and not (out.parent==(ROOT/'results/features').resolve() and out.name.startswith('tw01'))) or out.exists() or report.exists() or out in report.parents or (ROOT.resolve() in report.parents and (ROOT/'docs/trung/final_research').resolve() not in report.parents):raise ValueError('Unsafe or existing output')
    c,t,f,h,tm,fm,hm,lock=load();t,h,defs=validate(c,t,f,h,tm,fm,hm,lock); da=pinned_table(DA,'frequency_fraud_rate.csv'); dafind=pinned_table(DA,'key_findings.csv'); fafind=pinned_table(FA,'key_findings.csv')
    comparison=pd.DataFrame({'tuning_ap':t.average_precision,'holdout_ap':h.average_precision});comparison['holdout_minus_tuning_ap']=comparison.holdout_ap-comparison.tuning_ap
    consistency=pd.DataFrame([{'temporal_id':tw,'fa_id':faid,'tuning_ap':t.loc[tw,'average_precision'],'holdout_ap':h.loc[tw,'average_precision'],'model_sha256_declared':tm['models'][tw]['model_sha256'],'reuse_status':'same declared model; not an independent run'} for tw,faid in [('TW0','FA0'),('TW4','FA1')]])
    best=t.loc[['TW1','TW2','TW3'],'average_precision'].idxmax()
    key=pd.DataFrame([{'finding':'highest_tuning_single_window','experiment_id':best,'tuning_ap':t.loc[best,'average_precision'],'holdout_ap':h.loc[best,'average_precision'],'limitation':'Single temporal protocol; no independent repeats or significance inference.'},{'finding':'combined_vs_1h','experiment_id':'TW4','tuning_ap':t.loc['TW4','average_precision'],'holdout_ap':h.loc['TW4','average_precision'],'tuning_delta_vs_tw1':t.loc['TW4','average_precision']-t.loc['TW1','average_precision'],'holdout_delta_vs_tw1':h.loc['TW4','average_precision']-h.loc['TW1','average_precision'],'limitation':'Descriptive comparison; holdout is not used for selection.'}])
    tabs={'temporal_window_definitions':defs,'tuning_metrics':t.reset_index(),'development_holdout_metrics':h.reset_index(),'metric_comparison':comparison.reset_index(),'delta_vs_baseline':pd.concat([deltas(t,'TW0').assign(split='tuning'),deltas(h,'TW0').assign(split='holdout')]).reset_index(),'incremental_gain_vs_1h':pd.concat([deltas(t,'TW1').assign(split='tuning'),deltas(h,'TW1').assign(split='holdout')]).reset_index(),'temporal_window_ranking':comparison.assign(tuning_rank=comparison.tuning_ap.rank(ascending=False,method='min'),holdout_rank_descriptive=comparison.holdout_ap.rank(ascending=False,method='min')).reset_index(),'generalization_gap':comparison.reset_index(),'da01_window_relationship':da,'fa01_consistency':consistency,'key_findings':key,'experiment_protocol_audit':pd.DataFrame([{'item':k,'value':str(v)} for k,v in {'split_hash':SPLIT,'development_split_hash':tm['development_split_hash'],'cutoff':tm['cutoff'],'model_binary_verification':'NOT_VERIFIED','reuse':'TW0=FA0; TW4=FA1; metadata and aggregate checks'}.items()])}
    (out/'tables').mkdir(parents=True)
    for name,frame in tabs.items():frame.to_csv(out/'tables'/f'{name}.csv',index=False)
    from src.features.tw01_reporting import generate
    generate(out,report,t,h,tm,fm,hm,lock)

if __name__=='__main__':main()
