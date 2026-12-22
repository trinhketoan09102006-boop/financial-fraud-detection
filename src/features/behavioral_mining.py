"""DA-01: reproducible train-only behavioral exploration without modifying inputs."""
from __future__ import annotations
import argparse
import hashlib
import json
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import yaml
from src.data.split import stable_split_hash
from src.features.behavioral import FEATURES, EXPECTED_HASH, ROOT

VARIABLES = ['txn_count_1h','txn_count_24h','txn_count_7d','amt','hist_amt_mean','hist_amt_std','amt_ratio','hour','txn_recency','hour_deviation','is_new_merchant','is_new_category']
FREQ = {'txn_count_1h':[-np.inf,0,1,2,5,np.inf], 'txn_count_24h':[-np.inf,0,2,5,10,20,np.inf], 'txn_count_7d':[-np.inf,0,5,15,30,60,np.inf]}
RATIO = [-np.inf,0.5,1,2,5,10,np.inf]
COLORS = {0:'#2878a8',1:'#d84a45'}


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(4*1024*1024),b''): h.update(chunk)
    return h.hexdigest()


def rate(numerator, denominator):
    return numerator / denominator if denominator else np.nan


def join_train(transactions, manifest, behavioral):
    for df in (transactions, manifest, behavioral):
        if df.trans_num.isna().any() or df.trans_num.duplicated().any(): raise ValueError('Missing or duplicate trans_num')
    if manifest['split'].isna().any() or not set(manifest['split']).issubset({'train','validation','test'}): raise ValueError('Invalid split labels')
    expected=set(manifest.loc[manifest['split'].eq('train'),'trans_num'])
    if set(transactions.trans_num)!=expected or set(behavioral.trans_num)!=expected: raise ValueError('Train ID coverage mismatch')
    if not transactions.is_fraud.notna().all() or not transactions.is_fraud.isin([0,1]).all(): raise ValueError('Invalid binary label')
    if transactions[['amt', 'hour']].isna().any().any() or (transactions.amt<=0).any(): raise ValueError('Invalid train amount/hour values')
    merged=transactions.merge(behavioral,on='trans_num',validate='one_to_one',sort=False)
    if len(merged)!=len(expected): raise ValueError('Join count mismatch')
    if not merged.hour.isin(range(24)).all(): raise ValueError('Invalid hour')
    for c in VARIABLES:
        if np.isinf(merged[c].to_numpy(dtype=float,na_value=np.nan)).any(): raise ValueError(f'Infinite values: {c}')
    for c in ['is_new_merchant','is_new_category']:
        if not merged[c].dropna().isin([0,1]).all(): raise ValueError(f'Invalid novelty: {c}')
    if merged[['txn_count_1h','txn_count_24h','txn_count_7d']].isna().any().any(): raise ValueError('Missing count')
    if not ((merged.txn_count_1h>=0)&(merged.txn_count_1h<=merged.txn_count_24h)&(merged.txn_count_24h<=merged.txn_count_7d)).all(): raise ValueError('Invalid count order')
    for c in ['amt','hist_amt_mean','hist_amt_std','amt_ratio']:
        if (merged[c].dropna()<0).any(): raise ValueError(f'Negative amount feature: {c}')
    if (merged.txn_recency.dropna()<=0).any() or not merged.hour_deviation.dropna().between(0,12).all(): raise ValueError('Invalid temporal feature')
    return merged


def groups(df, feature, bins=None, categories=None):
    values=df[feature]
    if bins is not None:
        group=pd.cut(values,bins=bins,include_lowest=True,right=True).astype('object')
        order=[str(x) for x in pd.IntervalIndex.from_breaks(bins,closed='right')]
    else:
        group=values.map(categories).astype('object'); order=list(categories.values())
    group=group.where(values.notna(),'Missing').map(str)
    baseline=df.is_fraud.mean(); rows=[]
    for key in order+['Missing']:
        part=df.loc[group.eq(key),'is_fraud']; total=len(part); fraud=int(part.sum())
        rows.append({'feature':feature,'group':key,'total':total,'fraud':fraud,'non_fraud':total-fraud,'fraud_rate':rate(fraud,total),'lift':rate(rate(fraud,total),baseline) if total and baseline else np.nan,'small_sample':total<100})
    out=pd.DataFrame(rows)
    if int(out.total.sum())!=len(df) or int(out.fraud.sum())!=int(df.is_fraud.sum()): raise ValueError(f'Group conservation failed: {feature}')
    return out


def cold_start_flags(events, manifest):
    """Return train IDs whose timestamp is the first observed for their card."""
    required = {'trans_num', 'cc_num', 'timestamp'}
    if not required.issubset(events.columns):
        raise ValueError('Cold-start events are missing required columns')
    if not {'trans_num', 'split'}.issubset(manifest.columns):
        raise ValueError('Cold-start manifest is missing required columns')
    if events[list(required)].isna().any().any() or events.trans_num.duplicated().any():
        raise ValueError('Cold-start events contain nulls or duplicate IDs')
    if manifest.trans_num.isna().any() or manifest.trans_num.duplicated().any():
        raise ValueError('Cold-start manifest contains nulls or duplicate IDs')
    if set(events.trans_num) != set(manifest.trans_num):
        raise ValueError('Cold-start event/manifest ID coverage mismatch')
    joined = events[['trans_num', 'cc_num', 'timestamp']].merge(
        manifest[['trans_num', 'split']], on='trans_num', validate='one_to_one'
    )
    first = joined.groupby('cc_num', sort=False).timestamp.transform('min')
    joined['cold_start'] = joined.timestamp.eq(first)
    train = joined.loc[joined.split.eq('train'), ['trans_num', 'cold_start']].copy()
    expected = set(manifest.loc[manifest.split.eq('train'), 'trans_num'])
    if set(train.trans_num) != expected:
        raise ValueError('Cold-start train ID coverage mismatch')
    return train


def cold_start_tables(df, flags):
    """Summarize cold-start labels, feature missingness, and novelty on train."""
    if flags.trans_num.isna().any() or flags.trans_num.duplicated().any():
        raise ValueError('Cold-start flags contain null or duplicate IDs')
    if set(flags.cold_start.dropna().unique()) - {True, False}:
        raise ValueError('Cold-start flags are not binary')
    if df.trans_num.duplicated().any() or set(df.trans_num) != set(flags.trans_num):
        raise ValueError('Cold-start labels/features do not cover train IDs')
    joined = df.merge(flags, on='trans_num', validate='one_to_one')
    baseline = joined.is_fraud.mean()
    summary = []
    missing = []
    novelty = []
    for cold in (True, False):
        part = joined.loc[joined.cold_start.eq(cold)]
        total = len(part)
        fraud = int(part.is_fraud.sum())
        summary.append({
            'cold_start': cold,
            'sample_count': total,
            'fraud_count': fraud,
            'non_fraud_count': total - fraud,
            'fraud_rate': rate(fraud, total),
            'lift_vs_train': rate(rate(fraud, total), baseline) if total and baseline else np.nan,
        })
        for feature in VARIABLES:
            absent = int(part[feature].isna().sum())
            missing.append({
                'cold_start': cold, 'feature': feature, 'sample_count': total,
                'missing_count': absent, 'missing_rate': rate(absent, total),
            })
        for feature in ('is_new_merchant', 'is_new_category'):
            valid = part[feature].dropna()
            novelty.append({
                'cold_start': cold, 'feature': feature, 'sample_count': total,
                'valid_count': len(valid), 'missing_count': total - len(valid),
                'new_count': int(valid.eq(1).sum()),
                'novelty_rate': rate(int(valid.eq(1).sum()), len(valid)),
            })
    return pd.DataFrame(summary), pd.DataFrame(missing), pd.DataFrame(novelty)


def descriptive(df, columns=VARIABLES):
    rows=[]
    for label,part in df.groupby('is_fraud',sort=True):
        for c in columns:
            a=part[c].dropna(); q=a.quantile([.25,.5,.75,.95,.99]) if len(a) else pd.Series({x:np.nan for x in [.25,.5,.75,.95,.99]})
            rows.append({'label':int(label),'feature':c,'sample_count':len(part),'valid_count':len(a),'missing_count':len(part)-len(a),'missing_rate':rate(len(part)-len(a),len(part)),'mean':a.mean(),'std':a.std(),'min':a.min(),'p25':q.loc[.25],'median':q.loc[.5],'p75':q.loc[.75],'p95':q.loc[.95],'p99':q.loc[.99],'max':a.max()})
    return pd.DataFrame(rows)


def display_limit_statistics(df, columns):
    """Record exactly how train P99 display limits affect each class histogram."""
    rows=[]
    for feature in dict.fromkeys(columns):
        values=df[feature].dropna()
        cap=float(values.quantile(.99)) if len(values) else np.nan
        for label in (0,1):
            group=df.loc[df.is_fraud.eq(label),feature]
            valid=group.dropna()
            shown=valid.loc[valid.between(0,cap,inclusive='both')] if pd.notna(cap) else valid.iloc[:0]
            rows.append({
                'feature':feature,'label':label,'sample_count':int(df.is_fraud.eq(label).sum()),
                'valid_count':len(valid),'missing_count':int(group.isna().sum()),
                'p99_cap':cap,'displayed_count':len(shown),
                'omitted_count':len(valid)-len(shown),
                'omitted_rate':rate(len(valid)-len(shown),len(valid)),
            })
    return pd.DataFrame(rows)


def plot_rates(table, title, xlabel, path):
    z=table[table.total>0];fig,ax=plt.subplots(figsize=(max(8,len(z)*1.25),5.5)); bars=ax.bar(z.group,100*z.fraud_rate,color='#7451a0');ax.set_title(title);ax.set_xlabel(xlabel);ax.set_ylabel('Tỷ lệ gian lận (%)');ax.tick_params(axis='x',rotation=25)
    for bar,(_,row) in zip(bars,z.iterrows()):
        small='\nN<100' if bool(row.small_sample) else ''
        ax.annotate(f"n={int(row.total):,}\n{row.fraud_rate:.2%}{small}",(bar.get_x()+bar.get_width()/2,bar.get_height()),ha='center',va='bottom',fontsize=7)
    ax.margins(y=.22);fig.tight_layout();fig.savefig(path,dpi=300);plt.close(fig)


def distributions(df, columns, title, path):
    fig,axes=plt.subplots(1,len(columns),figsize=(5*len(columns),4.5),squeeze=False)
    for ax,c in zip(axes[0],columns):
        valid_all=df[c].dropna(); cap=float(valid_all.quantile(.99)); cap=cap if cap>0 else 1
        for label in [0,1]:
            all_values=df.loc[df.is_fraud.eq(label),c].dropna()
            shown=all_values.loc[all_values.between(0,cap,inclusive='both')]
            omitted=len(all_values)-len(shown)
            omitted_rate=rate(omitted,len(all_values))
            ax.hist(shown,bins=40,range=(0,cap),density=True,histtype='step',color=COLORS[label],label=f"{'Fraud' if label else 'Non-fraud'}: n hiển thị={len(shown):,}/{len(all_values):,}; >P99 bỏ={omitted_rate:.2%}")
        missing_rate=float(df[c].isna().mean())
        ax.set_title(c);ax.set_xlabel(f'Giá trị 0–P99 train (P99={cap:.4g}; thiếu={missing_rate:.2%})');ax.set_ylabel('Mật độ có điều kiện trong phần hiển thị');ax.legend(fontsize=6)
    fig.suptitle(title);fig.tight_layout();fig.savefig(path,dpi=300);plt.close(fig)


def amount_ratio_distribution(df, path):
    """Show the P99 view and all valid ratios, including zero, on log1p scale."""
    values = df['amt_ratio']
    cap = float(values.quantile(.99))
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for label in (0, 1):
        group = df.loc[df.is_fraud.eq(label), 'amt_ratio']
        valid = group.dropna()
        shown = valid.loc[valid.le(cap)]
        name = 'Fraud' if label else 'Non-fraud'
        axes[0].hist(shown, bins=40, range=(0, cap), density=True, histtype='step', color=COLORS[label], label=f'{name}: {len(shown):,}/{len(valid):,} hợp lệ')
        axes[1].hist(np.log1p(valid), bins=50, density=True, histtype='step', color=COLORS[label], label=f'{name}: {len(valid):,} hợp lệ; thiếu {group.isna().sum():,}/{len(group):,}')
    axes[0].set(title=f'A. Đến P99 train = {cap:.3f}', xlabel='amt_ratio (không đơn vị)', ylabel='Mật độ trong phần hiển thị')
    axes[1].set(title='B. Toàn bộ giá trị hợp lệ', xlabel='log1p(amt_ratio); 0 → 0', ylabel='Mật độ trên thang log1p')
    for ax in axes: ax.legend(fontsize=7)
    fig.tight_layout();fig.savefig(path,dpi=300);plt.close(fig)



def load_train_frames(train_path, feature_path, processed_path):
    # The only selected target column is from the train split, never processed or test.
    transactions=pd.read_parquet(train_path,columns=['trans_num','is_fraud','amt','hour'])
    behavioral=pd.read_parquet(feature_path,columns=['trans_num']+FEATURES)
    processed=pd.read_parquet(processed_path,columns=['trans_num','amt','hour','cc_num','timestamp'])
    return transactions,behavioral,processed


def run(train_path, feature_path, manifest_path, processed_path, metadata_path, split_config, output, report_path):
    train_path,feature_path,manifest_path,processed_path,metadata_path,split_config,output,report_path=map(Path,(train_path,feature_path,manifest_path,processed_path,metadata_path,split_config,output,report_path))
    output=output.resolve();report_path=report_path.resolve(); data_root=(ROOT/'data').resolve()
    results_root=(ROOT/'results/features').resolve()
    docs_root=(ROOT/'docs/trung/final_research').resolve()
    in_repo=output==ROOT.resolve() or ROOT.resolve() in output.parents
    allowed_repo_output=output.parent==results_root and output.name.startswith('da01')
    if (in_repo and not allowed_repo_output) or output==data_root or data_root in output.parents or report_path==data_root or data_root in report_path.parents or report_path==output or output in report_path.parents: raise ValueError('Unsafe output location')
    report_in_repo=report_path==ROOT.resolve() or ROOT.resolve() in report_path.parents
    if report_in_repo and docs_root not in report_path.parents: raise ValueError('Report must be under docs/trung/final_research')
    if output.exists() and any(output.iterdir()): raise FileExistsError('Output directory must be empty')
    if report_path.exists(): raise FileExistsError('Report already exists')
    meta=json.loads(metadata_path.read_text(encoding='utf-8-sig')); config=yaml.safe_load(split_config.read_text(encoding='utf-8'))
    if meta['feature_version']!='behavioral_v1' or meta['feature_order']!=FEATURES: raise ValueError('Feature version/order mismatch')
    if meta['split_hash']!=EXPECTED_HASH or config['split_hash']!=EXPECTED_HASH or config['cutoff_policy']!='nearest_row_count': raise ValueError('Split contract mismatch')
    if digest(processed_path)!=meta['inputs']['processed_sha256'] or digest(manifest_path)!=meta['inputs']['manifest_sha256'] or digest(feature_path)!=meta['outputs']['train']['sha256']: raise ValueError('Artifact checksum mismatch')
    m=pd.read_parquet(manifest_path,columns=['trans_num','split'])
    if stable_split_hash(m)!=EXPECTED_HASH: raise ValueError('Manifest hash mismatch')
    sc=pq.read_schema(feature_path)
    if sc.names!=['trans_num']+FEATURES or sc.field('trans_num').type!=pa.string() or any(sc.field(c).type!=(pa.int32() if i<3 else pa.float64()) for i,c in enumerate(FEATURES)): raise ValueError('Feature schema mismatch')
    src_schema=pq.read_schema(train_path)
    if src_schema.field('trans_num').type!=pa.string() or src_schema.field('amt').type!=pa.float64() or src_schema.field('hour').type!=pa.int8() or src_schema.field('is_fraud').type!=pa.int8(): raise ValueError('Train schema mismatch')
    processed_schema=pq.read_schema(processed_path)
    if processed_schema.field('trans_num').type!=pa.string() or processed_schema.field('cc_num').type!=pa.string() or processed_schema.field('timestamp').type!=pa.timestamp('ns'): raise ValueError('Processed ID/card/timestamp schema mismatch')
    transactions,behavioral,processed=load_train_frames(train_path,feature_path,processed_path)
    # Compare source values without reading the processed target column.
    if processed.trans_num.isna().any() or processed.trans_num.duplicated().any(): raise ValueError('Invalid processed transaction IDs')
    check=transactions[['trans_num','amt','hour']].merge(processed,on='trans_num',how='left',validate='one_to_one',suffixes=('_train','_processed'),indicator=True)
    if not check['_merge'].eq('both').all() or not check['amt_train'].eq(check['amt_processed']).all() or not check['hour_train'].eq(check['hour_processed']).all(): raise ValueError('Train and processed data mismatch')
    df=join_train(transactions,m,behavioral)
    if len(df)!=config['rows']['train'] or len(df)!=meta['outputs']['train']['rows']: raise ValueError('Unexpected train row count')
    cold_flags=cold_start_flags(processed[['trans_num','cc_num','timestamp']],m)
    del processed,check
    output.mkdir(parents=True,exist_ok=True); tables=output/'tables';figures=output/'figures';tables.mkdir();figures.mkdir();report_path.parent.mkdir(parents=True,exist_ok=True)
    desc=descriptive(df);desc.to_csv(tables/'descriptive_statistics_by_class.csv',index=False)
    freq=pd.concat([groups(df,c,bins=b) for c,b in FREQ.items()],ignore_index=True);freq.to_csv(tables/'frequency_fraud_rate.csv',index=False)
    for c in FREQ:plot_rates(freq[freq.feature.eq(c)],f'Tỷ lệ gian lận theo {c}',c,figures/f'fraud_rate_by_frequency_{c[10:]}.png')
    distributions(df,list(FREQ),'Tần suất giao dịch theo lớp',figures/'frequency_distribution_by_class.png')
    amount=['amt','hist_amt_mean','hist_amt_std','amt_ratio'];desc[desc.feature.isin(amount)].to_csv(tables/'amount_statistics.csv',index=False)
    ratio=groups(df,'amt_ratio',bins=RATIO);ratio.to_csv(tables/'amount_ratio_fraud_rate.csv',index=False)
    distributions(df,['amt'],'Chi tiêu hiện tại theo lớp',figures/'amount_distribution_by_class.png');amount_ratio_distribution(df,figures/'amount_ratio_distribution.png');distributions(df,['hist_amt_mean','hist_amt_std'],'Lịch sử số tiền theo lớp',figures/'historical_amount_distribution.png')
    hour=groups(df,'hour',categories={i:str(i) for i in range(24)});hour.to_csv(tables/'hourly_fraud_rate.csv',index=False);desc[desc.feature.isin(['hour','txn_recency','hour_deviation'])].to_csv(tables/'temporal_statistics.csv',index=False)
    plot_rates(hour,'Tỷ lệ gian lận theo giờ','Giờ theo nguồn (không khai báo múi giờ)',figures/'fraud_rate_by_hour.png')
    volume=hour.loc[hour.group.ne('Missing')].copy();volume['hour_value']=volume.group.astype(int);volume=volume.sort_values('hour_value')
    fig,ax=plt.subplots(figsize=(12,5));bars=ax.bar(volume.group,volume.total,color='#2878a8');ax.set(title='Số giao dịch theo giờ — train',xlabel='Giờ theo nguồn (không khai báo múi giờ)',ylabel='Số giao dịch');
    for bar,(_,row) in zip(bars,volume.iterrows()):ax.annotate(f"n={int(row.total):,}",(bar.get_x()+bar.get_width()/2,bar.get_height()),ha='center',va='bottom',fontsize=7)
    ax.margins(y=.12);fig.tight_layout();fig.savefig(figures/'transaction_volume_by_hour.png',dpi=300);plt.close(fig)
    distributions(df,['txn_recency'],'Thời gian từ giao dịch trước (giây)',figures/'recency_distribution_by_class.png');distributions(df,['hour_deviation'],'Độ lệch giờ (giờ)',figures/'hour_deviation_distribution_by_class.png')
    nov=pd.concat([groups(df,c,categories={0:'Familiar',1:'New'}) for c in ['is_new_merchant','is_new_category']],ignore_index=True);nov.to_csv(tables/'novelty_fraud_rate.csv',index=False)
    nr=[]
    for c in ['is_new_merchant','is_new_category']:
        for label in [0,1]:
            part=df.loc[df.is_fraud.eq(label),c]
            for val in [0,1]:nr.append({'feature':c,'label':label,'value':val,'count':int(part.eq(val).sum()),'class_total':len(part),'rate_within_class':rate(int(part.eq(val).sum()),len(part))})
            nr.append({'feature':c,'label':label,'value':'Missing','count':int(part.isna().sum()),'class_total':len(part),'rate_within_class':rate(int(part.isna().sum()),len(part))})
    pd.DataFrame(nr).to_csv(tables/'novelty_distribution_by_class.csv',index=False)
    fig,axes=plt.subplots(1,2,figsize=(11,5));
    for ax,c in zip(axes,['is_new_merchant','is_new_category']):
        z=nov[(nov.feature==c)&(nov.total>0)];bars=ax.bar(z.group,100*z.fraud_rate,color='#7451a0');ax.set_title(c);ax.set_ylabel('P(Fraud | nhóm) (%)');
        for b,(_,row) in zip(bars,z.iterrows()):ax.annotate(f"n={int(row.total):,}\n{row.fraud_rate:.2%}",(b.get_x()+b.get_width()/2,b.get_height()),ha='center',va='bottom',fontsize=7)
        ax.margins(y=.25)
    fig.tight_layout();fig.savefig(figures/'fraud_rate_by_novelty.png',dpi=300);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,5)); tab=pd.DataFrame(nr);tab=tab[tab.value.eq(1)]; x=np.arange(2);width=.35
    for i,label in enumerate([0,1]):
        rows=[tab[(tab.feature==c)&(tab.label==label)].iloc[0] for c in ['is_new_merchant','is_new_category']]
        v=[row.rate_within_class for row in rows];bars=ax.bar(x+(i-.5)*width,np.array(v)*100,width,label='Fraud' if label else 'Non-fraud',color=COLORS[label])
        for bar,row in zip(bars,rows):ax.annotate(f"n={int(row['class_total']):,}\n{row.rate_within_class:.2%}",(bar.get_x()+bar.get_width()/2,bar.get_height()),ha='center',va='bottom',fontsize=7)
    ax.set_xticks(x,['Merchant mới','Category mới']);ax.set_ylabel('P(Novelty | lớp) (%)');ax.set_title('Tỷ lệ novelty theo lớp');ax.legend();ax.margins(y=.25);fig.tight_layout();fig.savefig(figures/'novelty_distribution_by_class.png',dpi=300);plt.close(fig)
    distributions(df,VARIABLES[:3]+['amt_ratio','txn_recency','hour_deviation'],'Đặc trưng hành vi theo lớp',figures/'behavioral_feature_distribution_by_class.png')
    display_cols=VARIABLES[:3]+['amt','hist_amt_mean','hist_amt_std','amt_ratio','txn_recency','hour_deviation']
    display_limits=display_limit_statistics(df,display_cols)
    display_limits.to_csv(tables/'distribution_display_limits.csv',index=False)
    cold_summary,cold_missing,cold_novelty=cold_start_tables(df,cold_flags)
    cold_summary.to_csv(tables/'cold_start_summary.csv',index=False)
    cold_missing.to_csv(tables/'cold_start_feature_missing.csv',index=False)
    cold_novelty.to_csv(tables/'cold_start_novelty.csv',index=False)
    from src.features.da01_reporting import build_report
    git_head=subprocess.run(['git','rev-parse','HEAD'],cwd=ROOT,capture_output=True,text=True,check=True).stdout.strip()
    git_status=subprocess.run(['git','status','--porcelain','--untracked-files=all'],cwd=ROOT,capture_output=True,text=True,check=True).stdout
    source_files={
        'src/features/behavioral_mining.py':ROOT/'src/features/behavioral_mining.py',
        'src/features/da01_reporting.py':ROOT/'src/features/da01_reporting.py',
        'src/features/behavioral.py':ROOT/'src/features/behavioral.py',
        'tests/test_behavioral_mining.py':ROOT/'tests/test_behavioral_mining.py',
        'src/data/split.py':ROOT/'src/data/split.py',
        'configs/split.yaml':ROOT/'configs/split.yaml',
        'configs/models/lightgbm_optimization.yaml':ROOT/'configs/models/lightgbm_optimization.yaml',
    }
    info={
        'base_source_sha':git_head,
        'working_tree_status':'dirty' if git_status else 'clean',
        'working_tree_clean':not bool(git_status),
        'analysis_source_status':'uncommitted working-tree source; identified by SHA-256 below',
        'source_files_sha256':{name:digest(path) for name,path in source_files.items()},
        'split_hash':EXPECTED_HASH,
        'analysis_split':'train',
        'sample_count':len(df),
        'fraud_count':int(df.is_fraud.sum()),
        'non_fraud_count':int((df.is_fraud==0).sum()),
        'fraud_rate':float(df.is_fraud.mean()),
        'imbalance_nonfraud_per_fraud':float((df.is_fraud==0).sum()/df.is_fraud.sum()),
        'features':VARIABLES,
        'behavioral_feature_order':FEATURES,
        'input_sha256':{
            'train':digest(train_path),'processed':digest(processed_path),
            'manifest':digest(manifest_path),'behavioral_train':digest(feature_path),
            'behavioral_metadata':digest(metadata_path),
            'split_config':digest(split_config),
        },
        'test_label_policy':'read is_fraud only from train split; processed/test labels not selected',
        'cold_start_definition':'timestamp equals earliest observed timestamp for the card in normalized corpus; train labels only in summary',
        'cold_start_cross_check':None,
        'missing_policy':'undefined history retained as NaN; missing groups reported separately; no imputation',
        'binning':{
            'frequency':{k:[str(x) for x in v] for k,v in FREQ.items()},
            'amt_ratio':[str(x) for x in RATIO],
            'closure':'right-closed, include lowest edge',
            'small_sample_threshold':100,
        },
        'python':platform.python_version(),'pandas':pd.__version__,'pyarrow':pa.__version__,
        'numpy':np.__version__,'matplotlib':matplotlib.__version__,'pyyaml':yaml.__version__,
        'direct_da01_dependencies':['numpy','pandas','pyarrow','matplotlib','PyYAML'],
        'optuna_required_for_da01':False,
        'generated_utc':datetime.now(timezone.utc).isoformat(),
        'randomness':'none',
    }
    # Sprint 2 has no run manifest; use its stored aggregates only as a cross-check.
    prior_summary=ROOT/'results/features/sprint2/cold_start_train_fraud.csv'
    prior_missing=ROOT/'results/features/sprint2/cold_start_missing_rates.csv'
    prior=pd.read_csv(prior_summary,index_col=0)
    prior_miss=pd.read_csv(prior_missing,index_col=[0,1])
    current_cold=cold_summary.set_index('cold_start')
    current_missing=cold_missing.set_index(['cold_start','feature'])
    for flag in (False,True):
        old=prior.loc[flag]
        now=current_cold.loc[flag]
        if int(old['size'])!=int(now['sample_count']) or int(old['sum'])!=int(now['fraud_count']) or not np.isclose(old['mean'],now['fraud_rate'],rtol=0,atol=1e-12):
            raise ValueError('DA-01 cold-start result differs from Sprint 2 train summary')
        for feature in FEATURES:
            old_rate=prior_miss.loc[('train',flag),feature]
            new_rate=current_missing.loc[(flag,feature),'missing_rate']
            if not np.isclose(old_rate,new_rate,rtol=0,atol=1e-12):
                raise ValueError(f'DA-01 cold-start missingness differs from Sprint 2: {feature}/{flag}')
    info['cold_start_cross_check']={
        'status':'PASS','sprint2_train_summary_sha256':digest(prior_summary),
        'sprint2_missing_rates_sha256':digest(prior_missing),'independently_recomputed':True,
    }
    report,findings=build_report(output,report_path,info)
    report_path.write_text(report,encoding='utf-8')
    result_paths=sorted([path for path in output.rglob('*') if path.is_file() and path.name!='metadata.json'])
    info['output_sha256']={path.relative_to(output).as_posix():digest(path) for path in result_paths}
    info['output_sha256'][f'report:{report_path.name}']=digest(report_path)
    (output/'metadata.json').write_text(json.dumps(info,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    print(json.dumps({'base_source_sha':git_head,'split_hash':EXPECTED_HASH,'analysis_split':'train','sample_count':len(df),'fraud_count':info['fraud_count'],'non_fraud_count':info['non_fraud_count'],'fraud_rate':info['fraud_rate'],'findings':len(findings),'cold_start_cross_check':'PASS','output_files':len(result_paths)+1,'generated_utc':info['generated_utc']},ensure_ascii=False,indent=2))

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--train',type=Path,default=ROOT/'data/splits/train.parquet');p.add_argument('--features',type=Path,default=ROOT/'data/features/behavioral_v1/train.parquet');p.add_argument('--manifest',type=Path,default=ROOT/'data/splits/split_manifest.parquet');p.add_argument('--processed',type=Path,default=ROOT/'data/processed/transactions.parquet');p.add_argument('--metadata',type=Path,default=ROOT/'data/features/behavioral_v1/metadata.json');p.add_argument('--split-config',type=Path,default=ROOT/'configs/split.yaml');p.add_argument('--output-dir',type=Path,default=ROOT/'results/features/da01');p.add_argument('--report-path',type=Path,default=ROOT/'docs/trung/final_research/DA01_BEHAVIORAL_DATA_ANALYSIS_REPORT.md');args=p.parse_args();run(args.train,args.features,args.manifest,args.processed,args.metadata,args.split_config,args.output_dir,args.report_path)

if __name__=='__main__':main()
