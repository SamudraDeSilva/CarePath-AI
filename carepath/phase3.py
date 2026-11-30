"""Synthetic research only. No live actions."""
from pathlib import Path
import json,hashlib,shutil,warnings
import numpy as np
import pandas as pd
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (roc_auc_score,average_precision_score,brier_score_loss,log_loss,precision_score,recall_score,f1_score,accuracy_score,confusion_matrix,roc_curve,precision_recall_curve)
from sklearn.calibration import calibration_curve
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from .phase2 import BASE,FEATURES,SEED,preprocessor
from .foundation import connect,audit,integrity
ROOT=Path(__file__).resolve().parents[1]; VERSION='0.3.0'; MODEL_ID='M-PRED-030'
GRIDS={'Logistic Regression':[{'C':.1},{'C':1.}], 'Decision Tree':[{'max_depth':4},{'max_depth':7}], 'Random Forest':[{'max_depth':6},{'max_depth':10}], 'XGBoost':[{'max_depth':3},{'max_depth':5}], 'LightGBM':[{'num_leaves':15},{'num_leaves':31}], 'CatBoost':[{'depth':4},{'depth':6}], 'Neural Network':[{'hidden_layer_sizes':(32,)},{'hidden_layer_sizes':(64,32)}]}
ALGORITHMS=tuple(GRIDS)
def make_model(n,p):
    if n=='Logistic Regression': return LogisticRegression(**p,max_iter=400,random_state=SEED)
    if n=='Decision Tree': return DecisionTreeClassifier(**p,min_samples_leaf=100,random_state=SEED)
    if n=='Random Forest': return RandomForestClassifier(**p,n_estimators=60,min_samples_leaf=30,n_jobs=2,random_state=SEED)
    if n=='XGBoost': return XGBClassifier(**p,n_estimators=80,learning_rate=.06,subsample=.9,colsample_bytree=.9,eval_metric='logloss',n_jobs=2,random_state=SEED,tree_method='hist')
    if n=='LightGBM': return LGBMClassifier(**p,n_estimators=80,learning_rate=.05,min_child_samples=100,verbosity=-1,n_jobs=2,random_state=SEED,deterministic=True,force_col_wise=True)
    if n=='CatBoost': return CatBoostClassifier(**p,iterations=80,learning_rate=.07,verbose=False,thread_count=2,random_seed=SEED,allow_writing_files=False)
    if n=='Neural Network': return MLPClassifier(**p,alpha=.02,max_iter=50,batch_size=256,random_state=SEED,tol=.0003,n_iter_no_change=7)
    raise ValueError(n)
def load_splits(root=ROOT):
    parts={n:pd.read_csv(Path(root)/'data/splits'/f'{n}.csv').sort_values(['index_at','appointment_id']).reset_index(drop=True) for n in ('train','validation','test')}
    for p in parts.values():
        if set(p.columns)!=set(FEATURES)|{'appointment_id','patient_id','index_at','no_show'} or not p.appointment_id.is_unique or not p.no_show.isin([0,1]).all(): raise ValueError('Invalid Phase 2 inputs')
    ids=[set(p.appointment_id) for p in parts.values()]
    if any(ids[i]&ids[j] for i in range(3) for j in range(i+1,3)): raise ValueError('Overlap')
    for a,b in [('train','validation'),('validation','test')]:
        if pd.to_datetime(parts[a].index_at,utc=True).max()+pd.Timedelta(days=2)>=pd.to_datetime(parts[b].index_at,utc=True).min(): raise ValueError('Label availability gap violated')
    return parts
def temporal_folds(frame):
    times=pd.to_datetime(frame.index_at,utc=True)
    for lo,hi in [(.5,.75),(.75,1.)]:
        start=times.iloc[int(len(frame)*lo)]; end=times.iloc[int(len(frame)*hi)] if hi<1 else times.max()+pd.Timedelta(seconds=1)
        yield np.flatnonzero(times+pd.Timedelta(days=2)<start),np.flatnonzero((times>=start)&(times<end))
def validation_parts(frame):
    times=pd.to_datetime(frame.index_at,utc=True); cut=times.iloc[len(frame)//2]
    return np.flatnonzero(times+pd.Timedelta(days=2)<cut),np.flatnonzero(times>=cut)
def raw_prob(model,X):
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',message='X does not have valid feature names'); return np.asarray(model.predict_proba(X)[:,1],float)
def logit(p):
    p=np.clip(np.asarray(p),1e-6,1-1e-6); return np.log(p/(1-p)).reshape(-1,1)
def calibrate(p,y): return LogisticRegression(C=1000,max_iter=300).fit(logit(p),y)
def calibrated(cal,p): return cal.predict_proba(logit(p))[:,1]
def threshold_for_recall(y,p,target=.8):
    precision,recall,threshold=precision_recall_curve(y,p); eligible=np.flatnonzero(recall[:-1]>=target)
    if not len(eligible): raise ValueError('No valid threshold')
    return float(threshold[max(eligible,key=lambda j:(precision[j],threshold[j]))])
def metrics(y,p,t):
    y=np.asarray(y,int); p=np.asarray(p,float); pred=p>=t; tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    return dict(n=len(y),positives=int(y.sum()),prevalence=float(y.mean()),roc_auc=float(roc_auc_score(y,p)) if len(set(y))>1 else None,pr_auc=float(average_precision_score(y,p)) if len(set(y))>1 else None,brier=float(brier_score_loss(y,p)),log_loss=float(log_loss(y,p,labels=[0,1])),accuracy=float(accuracy_score(y,pred)),precision=float(precision_score(y,pred,zero_division=0)),recall=float(recall_score(y,pred,zero_division=0)),f1=float(f1_score(y,pred,zero_division=0)),flagged_rate=float(pred.mean()),tn=int(tn),fp=int(fp),fn=int(fn),tp=int(tp),threshold=float(t))
def predict(bundle,frame):
    cols=bundle['features']; missing=set(cols)-set(frame.columns)
    if missing or not len(frame): raise ValueError(f'Missing features or empty input: {sorted(missing)}')
    x=bundle['preprocessor'].transform(frame[cols]); p=calibrated(bundle['calibrator'],raw_prob(bundle['model'],x)); t=bundle['threshold']
    return pd.DataFrame({'no_show_probability':p,'risk_band':np.select([p<t/2,p<t,p<bundle['very_high']],['low','moderate','high'],default='very_high'),'support_review_flag':p>=t},index=frame.index)
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def fit_experiments(root=ROOT):
    root=Path(root); out=root/'reports/phase3'; models=root/'models/phase3'; out.mkdir(parents=True,exist_ok=True); models.mkdir(parents=True,exist_ok=True)
    parts=load_splits(root); train,val,test=[parts[n] for n in ('train','validation','test')]; ci,si=validation_parts(val)
    y=train.no_show.astype(int).to_numpy(); vy=val.no_show.astype(int).to_numpy(); ty=test.no_show.astype(int).to_numpy(); tuning=[]; records=[]; fitted=[]
    for mode in ('baseline','survey'):
        cols=BASE if mode=='baseline' else FEATURES; cv=[]
        for tr,va in temporal_folds(train):
            pp=preprocessor(mode=='survey'); cv.append((pp.fit_transform(train.iloc[tr][cols]),y[tr],pp.transform(train.iloc[va][cols]),y[va]))
        pp=preprocessor(mode=='survey'); x=pp.fit_transform(train[cols]); vx=pp.transform(val[cols])
        for name in ALGORITHMS:
            scores=[]
            for j,params in enumerate(GRIDS[name]):
                fold=[]
                for a,ay,b,by in cv:
                    m=make_model(name,params); m.fit(a,ay); fold.append(average_precision_score(by,raw_prob(m,b)))
                scores.append(float(np.mean(fold))); tuning.append(dict(mode=mode,algorithm=name,candidate=j,parameters=json.dumps(params),fold1_pr_auc=fold[0],fold2_pr_auc=fold[1],mean_pr_auc=scores[-1]))
            best=int(np.argmax(scores)); m=make_model(name,GRIDS[name][best]); m.fit(x,y)
            vp=raw_prob(m,vx); cal=calibrate(vp[ci],vy[ci]); cp=calibrated(cal,vp); t=threshold_for_recall(vy[si],cp[si]); vh=min(1.,max(t+1e-8,float(np.quantile(cp[si],.9))))
            bundle=dict(version=VERSION,mode=mode,algorithm=name,features=list(cols),preprocessor=pp,model=m,calibrator=cal,threshold=t,very_high=vh,parameters=GRIDS[name][best],training_rows=len(train),calibration_rows=len(ci),selection_rows=len(si),synthetic_only=True)
            vm=metrics(vy[si],cp[si],t); records.append(dict(mode=mode,algorithm=name,split='validation_selection',**vm)); fitted.append((bundle,vm)); print(f'{mode} {name}: validation AP={vm["pr_auc"]:.4f} AUC={vm["roc_auc"]:.4f}',flush=True)
    key=lambda v:(v[1]['pr_auc'],-v[1]['brier']); winner=max(fitted,key=key)[0]; mode_winners={mode:max([v for v in fitted if v[0]['mode']==mode],key=key)[0] for mode in ('baseline','survey')}
    manifest=dict(version=VERSION,selection_rule='maximum validation-selection average precision; tie-break lower Brier',winner_algorithm=winner['algorithm'],winner_mode=winner['mode'],mode_winners={k:v['algorithm'] for k,v in mode_winners.items()},calibration_rows=len(ci),selection_rows=len(si),validation_gap_rows=len(val)-len(ci)-len(si),threshold=winner['threshold'],very_high=winner['very_high'],synthetic_only=True,split_sha256={n:sha(root/'data/splits'/f'{n}.csv') for n in parts})
    (out/'selection_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8'); joblib.dump(winner,models/'prediction_model.joblib',compress=3)
    for mode,b in mode_winners.items(): joblib.dump(b,models/f'{mode}_champion.joblib',compress=3)
    pd.DataFrame(tuning).to_csv(out/'temporal_cv.csv',index=False); pred_table=test[['appointment_id','patient_id','index_at','no_show']].copy()
    for b,_ in fitted:
        p=predict(b,test).no_show_probability.to_numpy(); records.append(dict(mode=b['mode'],algorithm=b['algorithm'],split='test',**metrics(ty,p,b['threshold']))); pred_table[b['mode']+'_'+b['algorithm'].lower().replace(' ','_')]=p
    pd.DataFrame(records).to_csv(out/'model_comparison.csv',index=False); pred_table.to_csv(out/'test_probabilities.csv',index=False)
    score=predict(winner,test); p=score.no_show_probability.to_numpy(); t=winner['threshold']; raw=raw_prob(winner['model'],winner['preprocessor'].transform(test[winner['features']]))
    pd.concat([test[['appointment_id','patient_id','index_at','no_show']],score],axis=1).to_csv(out/'champion_predictions.csv',index=False)
    unseen=~test.patient_id.isin(set(train.patient_id)|set(val.patient_id)); sub=[]
    for group,mask in [('unseen_patient',unseen),('seen_patient',~unseen),('survey_responded',test.survey_responded.eq(1)),('survey_missing',test.survey_responded.eq(0))]:
        if mask.any(): sub.append(dict(group_type='cohort',group=group,**metrics(ty[mask],p[mask],t)))
    for col in ('age_band','department','area_deprivation_proxy','vehicle_available','sms_opt_in'):
        for g in sorted(test[col].unique()):
            mask=test[col].eq(g); sub.append(dict(group_type=col,group=str(g),**metrics(ty[mask],p[mask],t)))
    pd.DataFrame(sub).to_csv(out/'subgroup_metrics.csv',index=False)
    rng=np.random.default_rng(SEED); groups=list(test.groupby('patient_id').indices.values()); boot=[]
    for _ in range(200):
        idx=np.concatenate([groups[i] for i in rng.integers(0,len(groups),len(groups))]); boot.append([roc_auc_score(ty[idx],p[idx]),average_precision_score(ty[idx],p[idx]),recall_score(ty[idx],p[idx]>=t)])
    bounds={k:[float(v) for v in np.percentile(np.array(boot)[:,i],[2.5,97.5])] for i,k in enumerate(['roc_auc','pr_auc','recall'])}
    summary=dict(manifest=manifest,test=metrics(ty,p,t),uncalibrated_brier=float(brier_score_loss(ty,raw)),bootstrap_95_ci=bounds,mode_champion_test={mode:metrics(ty,predict(b,test).no_show_probability,b['threshold']) for mode,b in mode_winners.items()},targets={'roc_auc_0.85':bool(roc_auc_score(ty,p)>=.85),'recall_0.80':bool(recall_score(ty,p>=t)>=.8)},risk_counts=score.risk_band.value_counts().to_dict())
    (out/'metrics.json').write_text(json.dumps(summary,indent=2),encoding='utf-8'); return summary

def integrate_predictions(root=ROOT):
    root=Path(root); source=root/'database/carepath_ai_phase2.db'; db=root/'database/carepath_ai_phase3.db'; bundle=joblib.load(root/'models/phase3/prediction_model.joblib'); test=load_splits(root)['test']; scored=predict(bundle,test)
    tmp=db.with_suffix('.tmp.db'); tmp.unlink(missing_ok=True); shutil.copyfile(source,tmp)
    try:
        with connect(tmp) as conn:
            before={table:conn.execute(f'SELECT count(*) FROM {table}').fetchone()[0] for table in ('communications','interventions','transport_bookings')}
            conn.execute('INSERT INTO model_registry(model_id,model_kind,version,artifact_path,validation_status) VALUES(?,?,?,?,?)',(MODEL_ID,'predictive',VERSION,'models/phase3/prediction_model.joblib','synthetic_validated'))
            conn.executemany('INSERT INTO predictions(prediction_id,appointment_id,model_id,predicted_at,no_show_probability,explanation_json,is_simulated) VALUES(?,?,?,?,?,?,1)',((f'PR3-{r.appointment_id}',r.appointment_id,MODEL_ID,r.index_at,float(q.no_show_probability),json.dumps({'risk_band':q.risk_band,'support_review_flag':bool(q.support_review_flag),'historical_replay':True,'synthetic_only':True,'explanation_status':'pending_phase4'})) for r,q in zip(test.itertuples(),scored.itertuples())))
            audit(conn,'S-ANALYST','synthetic_prediction_replay','model',MODEL_ID,{'rows':len(test),'not_live':True}); result=integrity(conn)
            result['predictions']=conn.execute('SELECT count(*) FROM predictions WHERE model_id=?',(MODEL_ID,)).fetchone()[0]; result['actions_unchanged']=all(conn.execute(f'SELECT count(*) FROM {table}').fetchone()[0]==n for table,n in before.items())
            if result['integrity_check']!='ok' or result['foreign_key_violations'] or result['predictions']!=len(test) or not result['actions_unchanged']: raise RuntimeError(result)
        tmp.replace(db)
    finally: tmp.unlink(missing_ok=True)
    return result

def plots(root=ROOT):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    root=Path(root); out=root/'reports/phase3'; b=joblib.load(root/'models/phase3/prediction_model.joblib'); test=load_splits(root)['test']; y=test.no_show.to_numpy(); p=predict(b,test).no_show_probability.to_numpy(); raw=raw_prob(b['model'],b['preprocessor'].transform(test[b['features']])); t=b['threshold']
    def save(name): plt.tight_layout(); plt.savefig(out/name,dpi=150,bbox_inches='tight'); plt.close()
    plt.figure(figsize=(7,5)); a,c,_=roc_curve(y,p); plt.plot(a,c,label=f'Champion AUC {roc_auc_score(y,p):.3f}'); plt.plot([0,1],[0,1],'--'); plt.xlabel('False positive rate'); plt.ylabel('True positive rate'); plt.title('Held-out ROC (synthetic)'); plt.legend(); save('roc.png')
    plt.figure(figsize=(7,5)); a,c,_=precision_recall_curve(y,p); plt.plot(c,a,label=f'AP {average_precision_score(y,p):.3f}'); plt.axhline(y.mean(),ls='--',label='Prevalence'); plt.xlabel('Recall'); plt.ylabel('Precision'); plt.title('Held-out precision–recall'); plt.legend(); save('precision_recall.png')
    plt.figure(figsize=(7,5))
    for label,q in [('Calibrated',p),('Raw',raw)]:
        a,c=calibration_curve(y,q,n_bins=10,strategy='quantile'); plt.plot(c,a,'o-',label=label)
    plt.plot([0,1],[0,1],'--'); plt.xlabel('Mean predicted probability'); plt.ylabel('Observed no-show fraction'); plt.title('Held-out calibration'); plt.legend(); save('calibration.png')
    plt.figure(figsize=(5,4)); cm=confusion_matrix(y,p>=t); plt.imshow(cm,cmap='Blues')
    for i in range(2):
        for j in range(2): plt.text(j,i,f'{cm[i,j]:,}',ha='center',va='center',color='white' if cm[i,j]>cm.max()/2 else 'black')
    plt.xticks([0,1],['Not flagged','Flagged']); plt.yticks([0,1],['Attended','No-show']); plt.title('Champion confusion matrix'); save('confusion.png')
    records=pd.read_csv(out/'model_comparison.csv'); a=records[records.split.eq('test')].pivot(index='algorithm',columns='mode',values='pr_auc').reindex(ALGORITHMS); ax=a.plot.barh(figsize=(8,5)); ax.set_xlabel('Average precision'); ax.set_title('Baseline vs survey (held-out test)'); save('model_comparison.png')
