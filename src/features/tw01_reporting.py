"""Render figures, Vietnamese report and provenance for TW-01."""
from pathlib import Path
import hashlib,json,os,platform,subprocess
from datetime import datetime,timezone
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from src.features.temporal_window_analysis import ROOT,DA,FA,SPLIT,IDS,digest,pinned,pinned_table

def table(headers,rows):
    clean=lambda x:str(x).replace('|',r'\|').replace('\n',' ')
    return '\n'.join(['| '+' | '.join(map(clean,headers))+' |','| '+' | '.join(['---']*len(headers))+' |']+['| '+' | '.join(map(clean,row))+' |' for row in rows])

def generate(out,report,t,h,tm,fm,hm,lock):
    figures=out/'figures';figures.mkdir();colors=['#555f70','#20816f','#d77c30','#715eb2','#1e4a77']
    def bar(name,title,series,ylabel,baseline=None):
        fig,ax=plt.subplots(figsize=(9,5.2)); x=np.arange(5); width=.7/len(series)
        for i,(label,values) in enumerate(series):
            rect=ax.bar(x+(i-(len(series)-1)/2)*width,values,width,label=label,color=colors if len(series)==1 else ['#278576','#c87935'][i])
            for b,v in zip(rect,values):ax.annotate(f'{v:.3f}',(b.get_x()+b.get_width()/2,v),xytext=(0,4 if v>=0 else -12),textcoords='offset points',ha='center',fontsize=8)
        ax.axhline(0,color='#333',linewidth=.6)
        if baseline is not None:ax.axhline(baseline,color='#555',linestyle='--',label='TW0')
        ax.set_xticks(x,IDS);ax.set(title=title,ylabel=ylabel);ax.margins(y=.23)
        if len(series)>1 or baseline is not None:ax.legend()
        fig.tight_layout();fig.savefig(figures/name,dpi=300);plt.close(fig)
    bar('tw_ap_tuning.png','AP theo cửa sổ — tuning',[('Tuning',t.average_precision)],'Average Precision',t.loc['TW0','average_precision'])
    bar('tw_ap_holdout.png','AP theo cửa sổ — development holdout',[('Holdout',h.average_precision)],'Average Precision',h.loc['TW0','average_precision'])
    bar('tw_ap_across_splits.png','Average Precision theo tập',[('Tuning',t.average_precision),('Holdout',h.average_precision)],'Average Precision')
    bar('tw_delta_vs_baseline.png','Chênh lệch AP so với TW0',[('Tuning',100*(t.average_precision-t.loc['TW0','average_precision'])),('Holdout',100*(h.average_precision-h.loc['TW0','average_precision']))],'Điểm phần trăm')
    bar('tw_window_ranking.png','Xếp hạng AP tuning (1 là cao nhất)',[('Hạng',t.average_precision.rank(ascending=False,method='min'))],'Hạng')
    bar('tw_generalization_gap.png','AP holdout trừ AP tuning',[('Gap',h.average_precision-t.average_precision)],'Chênh lệch AP')
    bar('tw_incremental_gain_vs_1h.png','Chênh lệch AP so với TW1 (1h)',[('Tuning',100*(t.average_precision-t.loc['TW1','average_precision'])),('Holdout',100*(h.average_precision-h.loc['TW1','average_precision']))],'Điểm phần trăm')
    bar('tw_precision_recall.png','Precision và recall — holdout',[('Precision',h.precision),('Recall',h.recall)],'Giá trị')
    bar('tw_recall_fpr.png','Recall và FPR — holdout',[('Recall',h.recall),('FPR',h.fpr)],'Giá trị')
    def img(name,caption):return f"![{caption}]({Path(os.path.relpath(figures/name,report.parent)).as_posix()})\n\n*{caption}*"
    metric=[]
    for split,frame in [('Tuning',t),('Development holdout',h)]:
        for exp,r in frame.iterrows():metric.append([split,exp,*[f'{r[c]:.6f}' for c in ['average_precision','roc_auc','precision','recall','f1','fpr','alert_rate','threshold']],*[int(r[c]) for c in ['tp','fp','tn','fn']],f'{r.train_seconds:.3f}' if split=='Tuning' else '—'])
    delta=[]
    for e in IDS:
        a=t.loc[e,'average_precision']; b=h.loc[e,'average_precision']; d0=a-t.loc['TW0','average_precision']; d1=a-t.loc['TW1','average_precision']; hd=b-h.loc['TW0','average_precision']; delta.append([e,f'{d0:+.6f}',f'{100*d0:+.3f}',f'{100*d0/t.loc["TW0","average_precision"]:+.2f}%',f'{d1:+.6f}',f'{100*d1:+.3f}',f'{100*d1/t.loc["TW1","average_precision"]:+.2f}%',f'{hd:+.6f}',f'{b-a:+.6f}'])
    da=pinned_table(DA,'frequency_fraud_rate.csv'); refs=da[(da.feature.eq('txn_count_1h'))&(da.group.eq('(2.0, 5.0]'))].iloc[0]
    tdelta=t.loc['TW4','average_precision']-t.loc['TW1','average_precision']; hdelta=h.loc['TW4','average_precision']-h.loc['TW1','average_precision']
    report.parent.mkdir(parents=True,exist_ok=True)
    text=f'''# TW-01 — Phân tích cửa sổ thời gian

## 1. Tóm tắt và câu hỏi nghiên cứu

So sánh AP và metrics theo threshold cho 1h, 24h, 7d và tổ hợp trên Sparkov synthetic. Trong ba cửa sổ đơn, tuning AP cao nhất là {t.loc[['TW1','TW2','TW3'],'average_precision'].idxmax()}; trong năm cấu hình, tuning AP cao nhất là {t.average_precision.idxmax()}. So sánh không chứng minh nguyên nhân hoặc ý nghĩa thống kê.

## 2. Nguồn và protocol

Split gốc `{SPLIT}`; development split `{tm['development_split_hash']}`; cutoff `{tm['cutoff']}`. Fit {tm['fit_rows']:,}/{fm['fit_fraud']:,} fraud; tuning {tm['tuning_rows']:,}/{fm['tuning_fraud']:,} fraud; development holdout {hm['holdout_rows']:,}/{hm['holdout_fraud']:,} fraud. Seed 42, sampling none, hyperparameters cố định. Threshold lấy từ tuning với target FPR 1%; FPR holdout không bị ràng buộc bằng 1%. Holdout là validation development, không phải final independent test; không đọc nhãn locked test.

TW0 tái sử dụng FA0, TW4 tái sử dụng FA1; model SHA/path/features và các aggregate metrics khớp ở mức metadata. Đây không phải các lần lặp độc lập. Binary chưa được kiểm chứng. `n` và `n_fraud` trống trong CSV TW0/TW4 được giữ ở các cột `source_n`, `source_n_fraud`; số dùng trong bảng được lấy từ FA0/FA1 và cột `count_source` ghi nguồn.

## 3. Định nghĩa

TW0 baseline 9 source features; TW1 thêm txn_count_1h; TW2 thêm txn_count_24h; TW3 thêm txn_count_7d; TW4 thêm cả ba. Số source features không phải số cột sau encoding. AP là `average_precision_score`, không phải PR-AUC hình thang; precision/recall/F1/FPR phụ thuộc threshold. Thời gian training chỉ có ở nguồn tuning, gồm các model reuse.

{table(['Tập','ID','AP','ROC-AUC','Precision','Recall','F1','FPR','Alert rate','Threshold','TP','FP','TN','FN','Train giây'],metric)}

## 4. Tuning, holdout và delta

Delta tuyệt đối = AP cấu hình trừ AP tham chiếu trên cùng tập; điểm phần trăm = 100×delta và cải thiện tương đối = 100×delta/AP tham chiếu. Holdout chỉ mô tả, không dùng chọn lại feature hoặc threshold.

{table(['ID','Δ tuning vs TW0','pp vs TW0','Tương đối vs TW0','Δ tuning vs TW1','pp vs TW1','Tương đối vs TW1','Δ holdout vs TW0','Holdout − tuning'],delta)}

Tổ hợp TW4 trừ 1h TW1 là {tdelta:+.6f} AP trên tuning ({100*tdelta:+.3f} điểm phần trăm), và {hdelta:+.6f} trên holdout ({100*hdelta:+.3f} điểm phần trăm). Chênh lệch không chứng minh synergy. Xếp hạng tuning: {' > '.join(t.average_precision.sort_values(ascending=False).index)}; holdout mô tả: {' > '.join(h.average_precision.sort_values(ascending=False).index)}. Gap dương hay âm không đủ chứng minh generalization hay overfitting.

{img('tw_ap_tuning.png','Hình 1. AP tuning; TW0 làm đường tham chiếu.')}

{img('tw_ap_holdout.png','Hình 2. AP development holdout, chỉ mô tả.')}

{img('tw_ap_across_splits.png','Hình 3. AP theo tập.')}

{img('tw_delta_vs_baseline.png','Hình 4. Delta AP so với TW0, điểm phần trăm.')}

{img('tw_window_ranking.png','Hình 5. Thứ hạng tuning, 1 là cao nhất.')}

{img('tw_generalization_gap.png','Hình 6. Holdout AP trừ tuning AP.')}

{img('tw_incremental_gain_vs_1h.png','Hình 7. Delta AP so với TW1, điểm phần trăm.')}

## 5. Precision, recall, FPR và alert rate

Bảng trên trình bày metrics tại threshold tuning. Đây là điểm vận hành riêng của mỗi model, không phải PR hay ROC curve. Chênh lệch cần được xem cùng số lượng cảnh báo và FPR; không chọn lại threshold trên holdout.

Trên development holdout, TW4 so với TW1 phát hiện thêm {int(h.loc['TW4','tp']-h.loc['TW1','tp']):,} fraud và tạo thêm {int(h.loc['TW4','fp']-h.loc['TW1','fp']):,} false positives. TW1 có precision {h.loc['TW1','precision']:.4f}, F1 {h.loc['TW1','f1']:.4f} và FPR {h.loc['TW1','fpr']:.4f}, so với {h.loc['TW4','precision']:.4f}, {h.loc['TW4','f1']:.4f} và {h.loc['TW4','fpr']:.4f} của TW4 tại các threshold đã khóa. Trade-off này chỉ mô tả kết quả holdout; không dùng để chọn lại feature hoặc threshold.

{img('tw_precision_recall.png','Hình 8. Precision và recall trên holdout.')}

{img('tw_recall_fpr.png','Hình 9. Recall và FPR trên holdout.')}

## 6. Liên hệ DA-01 và FA-01

DA-01 ghi nhóm 3–5 giao dịch 1h có {int(refs.total):,} mẫu, {int(refs.fraud):,} fraud và fraud rate {refs.fraud_rate:.3%}; các nhóm 24h và 7d không nhất thiết cùng xu hướng. FA-01 xác nhận nhóm frequency FA1 tương ứng TW4 và baseline FA0 tương ứng TW0, không phải independent replication. DA-01 dùng original train bao gồm tuning subset, nên không phải bằng chứng độc lập. Association không bảo đảm đóng góp dự báo hay quan hệ nhân quả.

## 7. Thảo luận, giới hạn và bàn giao

Đây là một temporal split trên dữ liệu mô phỏng; không có repeated seeds, khoảng tin cậy riêng hay kiểm định significance cho TW. Không kết luận cửa sổ 1h luôn tốt nhất ngoài dữ liệu và protocol hiện tại; không tuyên bố model production. DA-02 cần kiểm tra feature importance và mối liên hệ với ablation, không suy ra importance từ AP đơn lẻ.

## 8. Tái lập

Cần các commit DA-01 `{DA}` và FA-01 `{FA}` trong Git object store. Nếu clone chỉ lấy một branch hoặc không có các object này, trước tiên fetch hai branch nghiên cứu từ origin, sau đó kiểm tra sự hiện diện của cả hai commit. Commit SHA được ghim không tự tải object từ GitHub.

```powershell
git fetch origin refs/heads/trung/da01-behavioral-mining:refs/remotes/origin/trung/da01-behavioral-mining refs/heads/trung/fa01-feature-ablation-analysis:refs/remotes/origin/trung/fa01-feature-ablation-analysis
git cat-file -e '{DA}^{{commit}}'
git cat-file -e '{FA}^{{commit}}'
```

Từ repository root, dùng đường dẫn mới:

```powershell
python -m src.features.temporal_window_analysis --output-dir results/features/tw01_reproduction --report-path docs/trung/final_research/TW01_REPRODUCTION.md
```
'''
    report.write_text(text,encoding='utf-8')
    paths=['configs/models/lightgbm_optimization.yaml','src/models/run_temporal_window.py','src/models/lightgbm_study.py','results/lightgbm/sparkov/temporal_window/tw_tuning_v1/temporal_window.csv','results/lightgbm/sparkov/temporal_window/tw_tuning_v1/run_metadata.json','results/lightgbm/sparkov/feature_ablation/fa_tuning_v1/feature_ablation.csv','results/lightgbm/sparkov/feature_ablation/fa_tuning_v1/run_metadata.json','results/lightgbm/sparkov/development_holdout/lightgbm_extended_v1/holdout_results.csv','results/lightgbm/sparkov/development_holdout/lightgbm_extended_v1/run_metadata.json','results/lightgbm/sparkov/study_locks/lightgbm_extended_v1.json']
    input_audit={}
    for p in paths:
        raw=(ROOT/p).read_bytes();expected=lock['locked_files'].get(p)
        if p.endswith('holdout_results.csv'):expected=hm['metrics_sha256']
        if p.endswith('study_locks/lightgbm_extended_v1.json'):expected=hm['study_lock_sha256']
        transformed=digest(raw.replace(b'\r\n',b'\n').replace(b'\n',b'\r\n')); observed=digest(raw); status='NOT_VERIFIED' if not expected else 'EXACT_MATCH' if observed==expected else 'LINE_ENDING_EQUIVALENT' if transformed==expected else 'CONTENT_MISMATCH'
        if status=='CONTENT_MISMATCH':raise ValueError('Source hash mismatch '+p)
        input_audit[p]={'sha256':observed,'expected':expected,'crlf_sha256':transformed,'status':status}
    head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    pinned_paths={DA:['docs/trung/final_research/DA01_BEHAVIORAL_DATA_ANALYSIS_REPORT.md','results/features/da01/tables/frequency_fraud_rate.csv','results/features/da01/tables/key_findings.csv','results/features/da01/metadata.json'],FA:['docs/trung/final_research/FA01_FEATURE_ABLATION_ANALYSIS_REPORT.md','results/features/fa01/tables/key_findings.csv','results/features/fa01/metadata.json']}
    pinned_hashes={commit:{path:digest(pinned(commit,path)) for path in paths} for commit,paths in pinned_paths.items()}
    meta={'main_sha':head,'da01_commit':DA,'fa01_commit':FA,'pinned_git_blob_sha256':pinned_hashes,'working_tree_status':subprocess.check_output(['git','status','--short'],cwd=ROOT,text=True),'input_hashes':input_audit,'source_hashes':{p:digest((ROOT/p).read_bytes()) for p in ['src/features/temporal_window_analysis.py','src/features/tw01_reporting.py']},'output_hashes':{p.relative_to(out).as_posix():digest(p.read_bytes()) for p in out.rglob('*') if p.is_file()},'report_sha256':digest(report.read_bytes()),'split_hash':SPLIT,'development_split_hash':tm['development_split_hash'],'protocol_verification':'metadata and aggregate checks','reuse':'TW0=FA0, TW4=FA1; not independent runs','metric_definitions':{'AP':'sklearn average_precision_score','gap':'holdout AP minus tuning AP'},'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__,'matplotlib':matplotlib.__version__,'pyyaml':yaml.__version__,'model_binary_verification':'NOT_VERIFIED','test_labels_accessed':False,'models_retrained':False,'generated_utc':datetime.now(timezone.utc).isoformat(),'reproduction_command':'python -m src.features.temporal_window_analysis --output-dir results/features/tw01_reproduction --report-path docs/trung/final_research/TW01_REPRODUCTION.md'}
    (out/'metadata.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
