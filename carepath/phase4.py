"""Explain the fixed synthetic champion. No live actions."""
import json, shutil
from pathlib import Path
import numpy as np
import pandas as pd
import joblib, shap
from scipy.special import expit
from .phase3 import ROOT, MODEL_ID, load_splits, predict, sha
from .foundation import connect, integrity, audit
RUN_ID='XAI-040'; TOL=1e-7
METHOD='TreeSHAP tree-path-dependent; calibrated log-odds'
NOTICE='Synthetic model association, not a causal effect or eligibility decision.'
def load_bundle(root=ROOT):
    b=joblib.load(Path(root)/'models/phase3/prediction_model.joblib')
    if b['algorithm']!='LightGBM' or b['version']!='0.3.0' or not b['synthetic_only']: raise ValueError('Unsupported model')
    return b

def explain(b,frame):
    if frame.empty or set(b['features'])-set(frame): raise ValueError('Missing features or empty input')
    names=list(b['preprocessor'].get_feature_names_out()); features=b['features']; groups=[]
    for n in names:
        f=n.removeprefix('num__').removeprefix('missingindicator_') if n.startswith('num__') else max((f for f in features if n.startswith('cat__'+f+'_')),key=len)
        if f not in features: raise ValueError(n)
        groups.append(f)
    X=b['preprocessor'].transform(frame[features]); e=shap.TreeExplainer(b['model'],feature_perturbation='tree_path_dependent',model_output='raw')(X)
    raw=np.asarray(e.values); base=np.asarray(e.base_values).reshape(-1); margin=b['model'].booster_.predict(X,raw_score=True,num_threads=2); native=b['model'].booster_.predict(X,pred_contrib=True,num_threads=2)
    errors={'raw':float(np.max(np.abs(base+raw.sum(1)-margin))), 'native':float(np.max(np.abs(native-np.column_stack([raw,base]))))}
    if raw.shape!=X.shape or not np.isfinite(raw).all() or max(errors.values())>TOL: raise ValueError('SHAP parity failed')
    if np.any((expit(margin)<=1e-6)|(expit(margin)>=1-1e-6)): raise ValueError('Calibration clipping active; affine explanation unsupported')
    a=float(b['calibrator'].coef_[0,0]); c=float(b['calibrator'].intercept_[0]); cb=a*base+c; cs=a*raw
    grouped=np.column_stack([cs[:,np.array(groups)==f].sum(1) for f in features]); p=predict(b,frame).no_show_probability.to_numpy(); reconstructed=expit(cb+grouped.sum(1)); errors['probability']=float(np.max(np.abs(p-reconstructed)))
    if errors['probability']>TOL: raise ValueError('Calibrated reconstruction failed')
    return dict(names=names,groups=groups,features=features,X=X,raw=raw,base=base,margin=margin,cs=cs,cb=cb,grouped=grouped,p=p,reconstructed=reconstructed,errors=errors)

def value(v): return None if pd.isna(v) else v.item() if isinstance(v,np.generic) else v

def individual(frame,r,i):
    row=frame.iloc[i]; contributions=[dict(feature=f,value=value(row[f]),log_odds=float(v)) for f,v in zip(r['features'],r['grouped'][i])]; ranked=sorted(contributions,key=lambda d:abs(d['log_odds']),reverse=True); pos=[x for x in ranked if x['log_odds']>1e-10][:3]; neg=[x for x in ranked if x['log_odds']<-1e-10][:3]
    def phrase(xs): return '; '.join(f"{x['feature'].replace('_',' ')} ({'not reported' if x['value'] is None else x['value']})" for x in xs) or 'None'
    p=float(r['p'][i]); base=float(r['cb'][i]); ref=float(expit(base))
    return dict(method=METHOD,synthetic_only=True,base_log_odds=base,reference_probability=ref,predicted_probability=p,reconstructed_probability=float(r['reconstructed'][i]),contributions=contributions,top_increasing=pos,top_decreasing=neg,notice=NOTICE,summary=f'Estimated no-show risk {p:.1%}; model reference {ref:.1%}. Factors increasing the model score: {phrase(pos)}. Factors decreasing it: {phrase(neg)}. {NOTICE}')

def get_explanation(db,appointment_id):
    with connect(db) as c: row=c.execute('SELECT e.payload_json FROM prediction_explanations e JOIN predictions p USING(prediction_id) WHERE p.appointment_id=? AND e.run_id=?',(appointment_id,RUN_ID)).fetchone()
    if row is None: raise KeyError(appointment_id)
    return json.loads(row[0])

def importance(v,n): return pd.DataFrame(dict(feature=n,mean_abs_log_odds=np.abs(v).mean(0),mean_signed_log_odds=v.mean(0))).sort_values('mean_abs_log_odds',ascending=False)

def plots(frame,r,out,examples):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    def save(name): plt.tight_layout(); plt.savefig(out/name,dpi=150,bbox_inches='tight'); plt.close('all')
    g=importance(r['grouped'],r['features']).head(15).iloc[::-1]; plt.figure(figsize=(8,6)); plt.barh(g.feature.str.replace('_',' '),g.mean_abs_log_odds); plt.xlabel('Mean absolute grouped contribution (calibrated log-odds)'); plt.title('Global importance | synthetic held-out appointments'); save('global_importance.png')
    shap.plots.beeswarm(shap.Explanation(values=r['cs'],base_values=r['cb'],data=r['X'],feature_names=r['names']),max_display=16,show=False); plt.title('TreeSHAP | calibrated log-odds'); save('beeswarm.png')
    for name,i in examples.items():
        shap.plots.waterfall(shap.Explanation(values=r['grouped'][i],base_values=r['cb'][i],feature_names=[f.replace('_',' ') for f in r['features']]),max_display=11,show=False); plt.title(name.replace('_',' ').title()+' | calibrated log-odds'); save(f'waterfall_{name}.png')
    for f in ['attendance_confidence','prior_no_show_rate','distance_km']:
        x=frame[f]; m=x.notna(); plt.figure(figsize=(7,4.5)); plt.scatter(x[m],r['grouped'][m.to_numpy(),r['features'].index(f)],s=7,alpha=.25); plt.axhline(0,color='gray',ls='--'); plt.xlabel(f.replace('_',' ')); plt.ylabel('Grouped calibrated log-odds contribution'); plt.title(f'SHAP dependence | {int((~m).sum())} missing omitted'); save(f'dependence_{f}.png')

def integrate(root,frame,payloads,manifest):
    src=root/'database/carepath_ai_phase3.db'; dest=root/'database/carepath_ai_phase4.db'; tmp=dest.with_suffix('.tmp.db'); tmp.unlink(missing_ok=True); shutil.copyfile(src,tmp)
    try:
        with connect(tmp) as c:
            c.executescript((root/'carepath/phase4_schema.sql').read_text(encoding='utf-8')); tables=('communications','interventions','intervention_decisions','transport_referrals','transport_bookings','predictions'); before={t:c.execute(f'SELECT count(*) FROM {t}').fetchone()[0] for t in tables}
            c.execute('INSERT INTO xai_runs VALUES(?,?,?,?)',(RUN_ID,MODEL_ID,'0.4.0',json.dumps(manifest)))
            rows={r['appointment_id']:r for r in c.execute('SELECT * FROM predictions WHERE model_id=?',(MODEL_ID,))}
            if set(rows)!=set(frame.appointment_id) or len(payloads)!=len(frame): raise ValueError('Coverage mismatch')
            for aid,p in zip(frame.appointment_id,payloads):
                row=rows[aid]; pid=row['prediction_id']; c.execute('INSERT INTO prediction_explanations VALUES(?,?,?,?,?,1)',(RUN_ID,pid,p['predicted_probability'],p['reconstructed_probability'],json.dumps(p,allow_nan=False)))
                meta=json.loads(row['explanation_json']); meta.update(explanation_status='available_phase4',xai_run_id=RUN_ID); c.execute('UPDATE predictions SET explanation_json=? WHERE prediction_id=?',(json.dumps(meta),pid))
            audit(c,'S-ANALYST','synthetic_shap_replay','model',MODEL_ID,{'run_id':RUN_ID,'rows':len(frame),'not_live':True}); checks=integrity(c); checks['explanations']=c.execute('SELECT count(*) FROM prediction_explanations').fetchone()[0]; checks['operational_counts_unchanged']=all(c.execute(f'SELECT count(*) FROM {t}').fetchone()[0]==n for t,n in before.items())
            if checks['integrity_check']!='ok' or checks['foreign_key_violations'] or checks['explanations']!=len(frame) or not checks['operational_counts_unchanged']: raise RuntimeError(checks)
        tmp.replace(dest)
    finally: tmp.unlink(missing_ok=True)
    return checks

def run(root=ROOT):
    root=Path(root); out=root/'reports/phase4'; out.mkdir(parents=True,exist_ok=True); b=load_bundle(root); frame=load_splits(root)['test']; mp=root/'models/phase3/prediction_model.joblib'; src=root/'database/carepath_ai_phase3.db'; manifest=dict(method=METHOD,synthetic_only=True,model_sha256=sha(mp),source_db_sha256=sha(src),test_sha256=sha(root/'data/splits/test.csv'),shap_version=shap.__version__,rows=len(frame))
    r=explain(b,frame); g=importance(r['grouped'],r['features']); g.to_csv(out/'global_grouped.csv',index=False); importance(r['cs'],r['names']).to_csv(out/'global_transformed.csv',index=False); ids=frame[['appointment_id','patient_id','index_at']].reset_index(drop=True)
    for name,v,cols in [('grouped',r['grouped'],r['features']),('transformed',r['cs'],r['names'])]: pd.concat([ids,pd.DataFrame(v,columns=cols)],axis=1).to_csv(out/f'{name}_contributions.csv',index=False)
    pd.concat([ids,pd.DataFrame(dict(raw_base=r['base'],raw_margin=r['margin'],calibrated_base=r['cb'],predicted_probability=r['p'],reconstructed_probability=r['reconstructed']))],axis=1).to_csv(out/'reconstruction.csv',index=False); pd.DataFrame({'transformed_feature':r['names'],'original_feature':r['groups']}).to_csv(out/'feature_mapping.csv',index=False)
    p=r['p']; missing=np.flatnonzero(frame.survey_responded.eq(0)); examples={'highest_risk':int(np.argmax(p)),'lowest_risk':int(np.argmin(p)),'missing_survey':int(missing[np.argmax(p[missing])])}; payloads=[individual(frame,r,i) for i in range(len(frame))]; (out/'example_explanations.json').write_text(json.dumps({k:{'appointment_id':frame.iloc[i].appointment_id,**payloads[i]} for k,i in examples.items()},indent=2,allow_nan=False),encoding='utf-8'); plots(frame,r,out,examples); checks=integrate(root,frame,payloads,manifest)
    s=dict(manifest=manifest,database=checks,transformed_features=len(r['names']),grouped_features=len(r['features']),errors=r['errors'],reference_probability=float(expit(r['cb'][0])),missing_survey_rows=len(missing),top_features=g.head(10).to_dict('records'),example_ids={k:frame.iloc[i].appointment_id for k,i in examples.items()},model_unchanged=sha(mp)==manifest['model_sha256'],source_database_unchanged=sha(src)==manifest['source_db_sha256']); (out/'explanation_summary.json').write_text(json.dumps(s,indent=2,allow_nan=False),encoding='utf-8'); return s
