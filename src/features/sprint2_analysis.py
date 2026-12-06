"""Aggregate Sprint 2 train-only class statistics and full-split cold-start counts."""
import argparse
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from src.features.behavioral import FEATURES, ROOT
from src.features.validate_behavioral import validate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=ROOT/'results/features/sprint2', help='Empty output directory for aggregate results')
    out = parser.parse_args().output_dir.resolve()
    protected = (ROOT/'data').resolve()
    if out == ROOT.resolve() or out == protected or protected in out.parents:
        raise ValueError('Output directory cannot be the repository root or inside data')
    if out.exists() and any(out.iterdir()):
        raise FileExistsError('Sprint 2 output directory is not empty')
    validate(ROOT/'data/features/behavioral_v1')
    out.mkdir(parents=True,exist_ok=True)
    features=pd.concat([pd.read_parquet(ROOT/f'data/features/behavioral_v1/{s}.parquet') for s in ('train','validation','test')],ignore_index=True)
    data=pd.read_parquet(ROOT/'data/processed/transactions.parquet',columns=['trans_num','cc_num','timestamp','amt'])
    manifest=pd.read_parquet(ROOT/'data/splits/split_manifest.parquet')
    merged=data.merge(manifest,on='trans_num',validate='one_to_one').merge(features,on='trans_num',validate='one_to_one')
    merged['cold']=merged.timestamp.eq(merged.groupby('cc_num').timestamp.transform('min'))
    summary=merged.groupby(['split','cold'],observed=True).agg(rows=('trans_num','size'),amount_mean=('amt','mean'),amount_median=('amt','median'),merchant_novelty=('is_new_merchant','mean'),category_novelty=('is_new_category','mean'),recency_median=('txn_recency','median')).reset_index()
    summary['split_rate']=summary['rows']/summary.groupby('split')['rows'].transform('sum'); summary.to_csv(out/'cold_start_by_split.csv',index=False)
    missing=merged.groupby(['split','cold'],observed=True)[FEATURES].agg(lambda s: s.isna().mean()); missing.to_csv(out/'cold_start_missing_rates.csv')
    train=merged.loc[merged['split']=='train'].copy(); labels=pd.read_parquet(ROOT/'data/splits/train.parquet',columns=['trans_num','is_fraud']); train=train.merge(labels,on='trans_num',validate='one_to_one')
    train.groupby('cold',observed=True).is_fraud.agg(['size','sum','mean']).to_csv(out/'cold_start_train_fraud.csv')
    rows=[]
    for label,part in train.groupby('is_fraud'):
        for feature in FEATURES:
            a=part[feature]; q=a.quantile([.25,.75,.95,.99]); rows.append({'label':int(label),'feature':feature,'rows':len(a),'valid':int(a.notna().sum()),'missing':int(a.isna().sum()),'missing_rate':a.isna().mean(),'mean':a.mean(),'median':a.median(),'std':a.std(),'p25':q.loc[.25],'p75':q.loc[.75],'p95':q.loc[.95],'p99':q.loc[.99],'zero_rate':a.eq(0).mean(),'novelty_rate':a.eq(1).mean() if feature in ('is_new_merchant','is_new_category') else np.nan})
    stats=pd.DataFrame(rows);stats.to_csv(out/'train_feature_by_class.csv',index=False)
    a=stats.set_index(['feature','label']); diff=[]
    for f in FEATURES:
        diff.append({'feature':f,'mean_fraud_minus_normal':a.loc[(f,1),'mean']-a.loc[(f,0),'mean'],'median_fraud_minus_normal':a.loc[(f,1),'median']-a.loc[(f,0),'median']})
    pd.DataFrame(diff).to_csv(out/'train_class_differences.csv',index=False)
    for method in ('pearson','spearman'):
        c=train[FEATURES].corr(method=method);c.to_csv(out/f'train_{method}.csv'); fig,ax=plt.subplots(figsize=(9,8));im=ax.imshow(c,vmin=-1,vmax=1,cmap='coolwarm');ax.set_xticks(range(10),FEATURES,rotation=75,ha='right');ax.set_yticks(range(10),FEATURES);fig.colorbar(im,ax=ax);fig.tight_layout();fig.savefig(out/f'{method}_heatmap.png',dpi=120);plt.close(fig)
    fig,axes=plt.subplots(2,5,figsize=(18,7))
    for ax,f in zip(axes.flat,FEATURES):
        cap=train[f].quantile(.99); vals=[train.loc[train.is_fraud==k,f].dropna().clip(upper=cap).to_numpy() for k in (0,1)];ax.boxplot(vals,showfliers=False,tick_labels=['normal','fraud']);ax.set_title(f,fontsize=8)
    fig.suptitle('Train: clipped to train P99, outliers hidden');fig.tight_layout();fig.savefig(out/'train_class_boxplots.png',dpi=120);plt.close(fig)
    fig,ax=plt.subplots(); stats[stats.feature.isin(['is_new_merchant','is_new_category'])].pivot(index='feature',columns='label',values='novelty_rate').plot.bar(ax=ax);ax.set_ylabel('Fraction');fig.tight_layout();fig.savefig(out/'train_novelty_by_class.png',dpi=120);plt.close(fig)
    fig,ax=plt.subplots();summary.pivot(index='split',columns='cold',values='rows').plot.bar(ax=ax);ax.set_ylabel('Transactions');fig.tight_layout();fig.savefig(out/'cold_start_counts.png',dpi=120);plt.close(fig)
    print(json.dumps({'cold_rows':int(merged.cold.sum()),'rows':len(merged),'train_labels':train.is_fraud.value_counts().to_dict()}))

if __name__=='__main__':main()
