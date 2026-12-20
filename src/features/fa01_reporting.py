"""FA-01 figures, report and provenance from aggregate tables only."""
import hashlib
import io
import json
import os
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow
import yaml

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def markdown(headers, rows):
    clean=lambda x: str(x).replace('|',r'\|').replace('\n',' ')
    return '\n'.join(['| '+' | '.join(map(clean,headers))+' |','| '+' | '.join(['---']*len(headers))+' |']+['| '+' | '.join(map(clean,row))+' |' for row in rows])

def generate(out, report, root, da01, meta, hmeta, lock):
    out=Path(out); report=Path(report); root=Path(root); tables=out/'tables'; figdir=out/'figures'; figdir.mkdir()
    read=lambda n:pd.read_csv(tables/(n+'.csv'))
    t=read('tuning_metrics').set_index('experiment_id'); h=read('development_holdout_metrics').set_index('experiment_id'); gaps=read('generalization_gap').set_index('experiment_id'); rel=read('da01_ablation_relationship').set_index('experiment_id'); ids=[f'FA{i}' for i in range(6)]; t=t.loc[ids]; h=h.loc[ids]; gaps=gaps.loc[ids]
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10})
    colors=['#4b5563','#157a6e','#d47736','#596ec4','#ae5a88','#233f70']
    def bars(name,title,series,ylabel,baseline=None):
        fig,ax=plt.subplots(figsize=(9,5.5)); x=np.arange(6); n=len(series); width=.7/n
        for j,(label,values) in enumerate(series):
            pos=x+(j-(n-1)/2)*width; rect=ax.bar(pos,values,width,label=label,color=colors if n==1 else ['#287b78','#c6763a'][j]);
            for b,v in zip(rect,values): ax.annotate(f'{v:.3f}',(b.get_x()+b.get_width()/2,v),xytext=(0,4 if v>=0 else -12),textcoords='offset points',ha='center',fontsize=8)
        if baseline is not None: ax.axhline(baseline,color='#555',linestyle='--',label='FA0')
        ax.axhline(0,color='#333',linewidth=.6); ax.set_xticks(x,ids); ax.set(title=title,ylabel=ylabel); ax.margins(y=.22)
        if len(series)>1 or baseline is not None: ax.legend()
        fig.tight_layout();fig.savefig(figdir/name,dpi=300);plt.close(fig)
    bars('ap_comparison_tuning.png','Average Precision — tuning',[('Tuning',t.average_precision)],'AP',t.average_precision.FA0)
    bars('ap_comparison_holdout.png','Average Precision — development holdout',[('Holdout',h.average_precision)],'AP',h.average_precision.FA0)
    bars('ap_comparison_across_splits.png','Average Precision theo tập',[('Tuning',t.average_precision),('Development holdout',h.average_precision)],'AP')
    bars('ap_delta_vs_baseline.png','Chênh lệch AP so với FA0',[('Tuning',(t.average_precision-t.average_precision.FA0)*100),('Development holdout',(h.average_precision-h.average_precision.FA0)*100)],'Điểm phần trăm')
    bars('feature_group_ranking.png','Xếp hạng theo AP tuning',[('Tuning rank',t.average_precision.rank(method='min',ascending=False))],'Hạng (1 là cao nhất)')
    bars('generalization_gap.png','AP holdout trừ AP tuning',[('Gap',gaps.holdout_minus_tuning_ap)],'Chênh lệch AP')
    bars('precision_recall_comparison.png','Precision và recall tại threshold tuning — holdout',[('Precision',h.precision),('Recall',h.recall)],'Giá trị')
    bars('recall_fpr_comparison.png','Recall và FPR tại threshold tuning — holdout',[('Recall',h.recall),('FPR',h.fpr)],'Giá trị')
    def gitfile(path): return subprocess.check_output(['git','show',f'{da01}:{path}'],cwd=root)
    da_meta=json.loads(gitfile('results/features/da01/metadata.json'))
    def da_csv(name):
        raw=gitfile('results/features/da01/tables/'+name); expected=da_meta['output_sha256']['tables/'+name]; hh=lambda x:hashlib.sha256(x).hexdigest()
        if hh(raw)!=expected and hh(raw.replace(b'\r\n',b'\n').replace(b'\n',b'\r\n'))!=expected: raise ValueError('DA-01 checksum mismatch: '+name)
        return pd.read_csv(io.BytesIO(raw))
    desc=da_csv('descriptive_statistics_by_class.csv'); finding=da_csv('key_findings.csv'); cold=da_csv('cold_start_summary.csv')
    recency = desc.loc[desc.feature.eq('txn_recency')].set_index('label')
    deviation = desc.loc[desc.feature.eq('hour_deviation')].set_index('label')
    rel.loc['FA3','da01_evidence'] = f"Median recency fraud/non-fraud {recency.loc[1,'median']:.1f}/{recency.loc[0,'median']:.1f} giây; median hour deviation {deviation.loc[1,'median']:.3f}/{deviation.loc[0,'median']:.3f} giờ"
    def row(pattern): return finding.loc[finding.behavioral_pattern.eq(pattern)].iloc[0]
    def fmt(v): return f'{v:.6f}'
    metric_rows=[]
    for split,frame in [('Tuning',t),('Development holdout',h)]:
        for exp,r in frame.iterrows(): metric_rows.append([split,exp,fmt(r.average_precision),fmt(r.roc_auc),fmt(r.precision),fmt(r.recall),fmt(r.f1),fmt(r.fpr),fmt(r.threshold),int(r.tp),int(r.fp),int(r.tn),int(r.fn),f'{r.train_seconds:.3f}' if split=='Tuning' else '—'])
    delta_rows=[]
    for exp in ids:
        a=t.loc[exp,'average_precision']-t.loc['FA0','average_precision']; b=h.loc[exp,'average_precision']-h.loc['FA0','average_precision']; delta_rows.append([exp,fmt(a),f'{100*a:.3f}',f'{100*a/t.loc["FA0","average_precision"]:.2f}%',fmt(b),f'{100*b:.3f}',f'{100*b/h.loc["FA0","average_precision"]:.2f}%',fmt(gaps.loc[exp,'holdout_minus_tuning_ap'])])
    feature=read('feature_group_definitions'); feature_rows=[[e,len(feature[feature.experiment_id.eq(e)]),', '.join(feature.loc[feature.experiment_id.eq(e)&feature.group.ne('baseline'),'feature']) or 'Baseline'] for e in ids]
    def image(name,caption): return f'![{caption}]({Path(os.path.relpath(figdir/name,report.parent)).as_posix()})\n\n*{caption}*'
    descrow=lambda feat,label:desc.loc[desc.feature.eq(feat)&desc.label.eq(label)].iloc[0]
    amount=row('amt_ratio > 10'); f1=row('1h frequency: 3–5 giao dịch trước anchor'); merchant=row('Merchant mới'); category=row('Category mới'); coldrow=cold.loc[cold.cold_start.eq(True)].iloc[0]
    params=meta['models']['FA0']['params']; report.parent.mkdir(parents=True,exist_ok=True)
    text=f'''# FA-01 — Phân tích feature ablation trên Sparkov

## 1. Tóm tắt và câu hỏi nghiên cứu

So sánh FA0–FA5 theo average precision (AP) trên tuning và development holdout. Đây là mô tả trên Sparkov mô phỏng, với một protocol theo thời gian; không suy rộng trực tiếp sang ngân hàng thực. Các so sánh không chứng minh quan hệ nhân quả hay ý nghĩa thống kê.

## 2. Nguồn và protocol

Original split `{meta['split_hash']}`; development split `{meta['development_split_hash']}`. Fit {meta['fit_rows']:,} giao dịch/{meta['fit_fraud']:,} fraud; tuning {meta['tuning_rows']:,}/{meta['tuning_fraud']:,}; holdout {hmeta['holdout_rows']:,}/{hmeta['holdout_fraud']:,}. Cutoff fit/tuning: `{meta['cutoff']}`. Development holdout là validation đã sử dụng trong Sprint 2, không phải final test độc lập. Không đọc nhãn locked test.

Seed 42, sampling none; threshold được chọn trên tuning tại target FPR {100*meta['protocol']['target_fpr']:.0f}%. Target trên tuning không bảo đảm FPR holdout bằng 1%. Model identity đối chiếu bằng SHA và đường dẫn trong metadata; binary chưa được kiểm chứng. Các hyperparameters cố định theo metadata: `{json.dumps(params,ensure_ascii=False,sort_keys=True)}`.

## 3. Nhóm feature

Baseline gồm bảy numeric ({', '.join(meta['models']['FA0']['numeric_features'])}) và hai categorical ({', '.join(meta['models']['FA0']['categorical_features'])}) source features; `amt` và `hour` thuộc baseline. Tổng số source features không phải số cột sau encoding. FA1–FA4 lần lượt thêm một nhóm vào baseline; đây là add-one-group, không phải leave-one-group-out từ full model.

{markdown(['Experiment','Số source features','Features thêm'],feature_rows)}

## 4. Metrics và kết quả

AP theo `sklearn.metrics.average_precision_score`, không đồng nhất với diện tích PR tính bằng hình thang; AP tính từ điểm số trên toàn bộ các ngưỡng. Precision, recall, F1 và FPR lấy tại threshold đã chọn trên tuning. Thời gian huấn luyện chỉ có trong tuning CSV, không phải thời gian đánh giá holdout.

{markdown(['Tập','ID','AP','ROC-AUC','Precision','Recall','F1','FPR','Threshold','TP','FP','TN','FN','Train giây'],metric_rows)}

{image('ap_comparison_tuning.png','Hình 1. AP tuning; đường gạch là FA0.')}

{image('ap_comparison_holdout.png','Hình 2. AP development holdout, dùng mô tả.')}

{image('ap_comparison_across_splits.png','Hình 3. So sánh AP theo tập.')}

## 5. Chênh lệch so với baseline và gap

Delta tuyệt đối = AP nhóm − AP FA0 trên cùng tập. Điểm phần trăm = 100 × delta; cải thiện tương đối = 100 × delta / AP FA0. Không cộng các delta nhóm đơn để suy ra FA5.

{markdown(['ID','Δ tuning','Tuning pp','Tuning tương đối','Δ holdout','Holdout pp','Holdout tương đối','Holdout − tuning'],delta_rows)}

Xếp hạng chính theo tuning AP: {' > '.join(t.average_precision.sort_values(ascending=False).index)}. Xếp hạng holdout mô tả: {' > '.join(h.average_precision.sort_values(ascending=False).index)}. Gap dương không tự chứng minh khả năng tổng quát; gap âm không tự chứng minh overfitting. Hai tập có thể khác thời gian, prevalence và độ khó.

{image('ap_delta_vs_baseline.png','Hình 4. Delta AP theo điểm phần trăm; giá trị âm được giữ.')}

{image('feature_group_ranking.png','Hình 5. Xếp hạng tuning; 1 là cao nhất.')}

{image('generalization_gap.png','Hình 6. Holdout AP trừ tuning AP.')}

## 6. Frequency

FA1 là nhóm đơn có AP tuning cao nhất trong thí nghiệm này. DA-01 ghi nhóm 3–5 giao dịch trong 1h có {int(f1.sample_count):,} mẫu, {int(f1.fraud_count):,} fraud, rate {f1.fraud_rate:.3%}; các cửa sổ 1h, 24h và 7d có thể có xu hướng khác nhau. Không kết luận cửa sổ tốt nhất trước TW-01.

## 7. Amount

FA2 tăng {(t.loc['FA2','average_precision']-t.loc['FA0','average_precision'])*100:.3f} điểm phần trăm trên tuning và giảm {(h.loc['FA0','average_precision']-h.loc['FA2','average_precision'])*100:.3f} điểm phần trăm trên holdout so với FA0. DA-01 ghi `amt_ratio > 10` có {int(amount.sample_count):,} mẫu, {int(amount.fraud_count):,} fraud, rate {amount.fraud_rate:.3%}. Association đơn biến không bảo đảm incremental predictive contribution. Redundancy với amount baseline, temporal shift và interactions là giả thuyết cần kiểm tra; chưa xác định nguyên nhân.

## 8. Temporal và novelty

Behavioral temporal gồm `txn_recency`, `hour_deviation`; `hour` là baseline. DA-01 median recency fraud/non-fraud là {descrow('txn_recency',1)['median']:,.1f}/{descrow('txn_recency',0)['median']:,.1f} giây; median hour deviation tương ứng {descrow('hour_deviation',1)['median']:.3f}/{descrow('hour_deviation',0)['median']:.3f} giờ. Đây là mô tả, không chứng minh tác động độc lập.

Merchant mới có fraud rate {merchant.fraud_rate:.3%} ({int(merchant.sample_count):,} mẫu); category mới {category.fraud_rate:.3%} ({int(category.sample_count):,} mẫu). Cold-start có {int(coldrow.sample_count):,} mẫu và {int(coldrow.fraud_count):,} fraud; novelty có thể liên quan lịch sử ngắn và không đồng nghĩa fraud. FA4 chỉ thêm hai source features và đạt AP như bảng trên trong protocol này.

## 9. Full behavioral và liên hệ DA-01

FA5 có AP tuning {t.loc['FA5','average_precision']:.6f} so với FA0 {t.loc['FA0','average_precision']:.6f}; so với các nhóm đơn, chênh lệch tuning lần lượt: {', '.join(f'{e}: {t.loc["FA5","average_precision"]-t.loc[e,"average_precision"]:+.6f}' for e in ids[1:5])}. Kết quả không chứng minh synergy, không khẳng định mọi feature đều cần thiết hay FA5 là production model.

{markdown(['Nhóm','Bằng chứng DA-01','Δ tuning','Δ holdout','Giới hạn'],[[r.group,r.da01_evidence,fmt(r.tuning_ap_delta),fmt(r.holdout_ap_delta),r.limitation] for r in rel.itertuples()])}

DA-01 dùng original train bao gồm tuning subset; bằng chứng này chỉ dùng giải thích hồi cứu và không độc lập với tuning. Không dùng development holdout để chọn lại feature set, hyperparameters hay threshold.

{image('precision_recall_comparison.png','Hình 7. Precision và recall holdout tại threshold tuning; không phải PR curve.')}

{image('recall_fpr_comparison.png','Hình 8. Recall và FPR holdout tại threshold tuning; không phải ROC curve.')}

## 10. Giới hạn và bàn giao

Không có confidence interval hay kiểm định significance riêng cho FA0–FA5. Add-one-group không đo đóng góp biên từng nhóm trong full model. TW-01 cần hỏi cửa sổ 1h, 24h, 7d nào có AP tuning cao nhất và kết hợp có cải thiện so với từng cửa sổ không. DA-02 cần xem feature importance có phù hợp ablation và tại sao gain thấp vẫn có thể đi cùng cải thiện AP ở cấp nhóm.

## 11. Tái lập

Từ repository root, có DA-01 commit `{da01}` trong Git object store, chạy vào đường dẫn mới:

```powershell
python -m src.features.feature_ablation_analysis --output-dir results/features/fa01_reproduction --report-path docs/trung/final_research/FA01_REPRODUCTION.md
```

CLI từ chối ghi đè. Không cần DA-01 merge và không cần model binary để đọc aggregate. Xem `metadata.json` cùng thư mục output để đối chiếu hash.
'''
    report.write_text(text,encoding='utf-8')
    inputs=['configs/models/lightgbm_optimization.yaml','results/lightgbm/sparkov/feature_ablation/fa_tuning_v1/feature_ablation.csv','results/lightgbm/sparkov/feature_ablation/fa_tuning_v1/run_metadata.json','results/lightgbm/sparkov/development_holdout/lightgbm_extended_v1/holdout_results.csv','results/lightgbm/sparkov/development_holdout/lightgbm_extended_v1/run_metadata.json','results/lightgbm/sparkov/study_locks/lightgbm_extended_v1.json']
    head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip(); status=subprocess.check_output(['git','status','--porcelain'],cwd=root,text=True)
    source=['src/features/feature_ablation_analysis.py','src/features/fa01_reporting.py']
    provenance={}
    expected_hashes=dict(lock['locked_files']); expected_hashes['results/lightgbm/sparkov/development_holdout/lightgbm_extended_v1/holdout_results.csv']=hmeta['metrics_sha256']; expected_hashes['results/lightgbm/sparkov/study_locks/lightgbm_extended_v1.json']=hmeta['study_lock_sha256']
    for p in inputs:
        expected=expected_hashes.get(p); raw=(root/p).read_bytes(); observed=hashlib.sha256(raw).hexdigest(); transformed=hashlib.sha256(raw.replace(b'\r\n',b'\n').replace(b'\n',b'\r\n')).hexdigest()
        state='NOT_VERIFIED' if expected is None else 'EXACT_MATCH' if observed==expected else 'LINE_ENDING_EQUIVALENT' if transformed==expected else 'CONTENT_MISMATCH'
        if state=='CONTENT_MISMATCH': raise ValueError('Input checksum mismatch: '+p)
        provenance[p]={'expected_sha256':expected,'observed_sha256':observed,'crlf_sha256':transformed,'status':state}
    metadata={'base_main_sha':head,'current_source_sha':head,'source_identity':'working tree source hashes below; uncommitted','working_tree_status':'dirty' if status else 'clean','da01_commit':da01,'source_sha256':{p:sha(root/p) for p in source},'input_sha256':{p:sha(root/p) for p in inputs},'input_provenance':provenance,'da01_descriptive_git_blob_sha256':hashlib.sha256(gitfile('results/features/da01/tables/descriptive_statistics_by_class.csv')).hexdigest(),'da01_checksum_policy':'exact raw bytes or LF to CRLF equivalent; original bytes retained','output_sha256':{p.relative_to(out).as_posix():sha(p) for p in out.rglob('*') if p.is_file()},'report_sha256':sha(report),'split_hash':meta['split_hash'],'development_split_hash':meta['development_split_hash'],'experiment_ids':ids,'protocol_verification':'PASS: metadata and aggregate consistency; binary NOT_VERIFIED','metric_definitions':{'AP':'sklearn average_precision_score','gap':'holdout AP minus tuning AP','delta_pp':'100*(AP-FA0 AP)'},'python':platform.python_version(),'pandas':pd.__version__,'numpy':np.__version__,'matplotlib':matplotlib.__version__,'pyarrow':pyarrow.__version__,'pyyaml':yaml.__version__,'artifact_binary_verification':'NOT_VERIFIED','test_label_access':'not read','model_retraining':'not performed','generated_utc':datetime.now(timezone.utc).isoformat(),'reproduction_command':'python -m src.features.feature_ablation_analysis --output-dir results/features/fa01_reproduction --report-path docs/trung/final_research/FA01_REPRODUCTION.md'}
    (out/'metadata.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
