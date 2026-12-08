"""Synthetic-only point-treatment causal research. Oracle access is isolated to evaluation."""
from pathlib import Path
import hashlib, json, shutil
import numpy as np
import pandas as pd
import networkx as nx
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import GroupKFold
from sklearn.metrics import log_loss, brier_score_loss
from threadpoolctl import threadpool_limits
from .phase2 import ARMS, FEATURES, NUM_BASE, NUM_SURVEY, CAT_BASE
from .foundation import connect, integrity, audit
ROOT=Path(__file__).resolve().parents[1]; RUN_ID='CAUSAL-050'; SEED=20261126
CONTROL=ARMS[0]; ACTIVE=ARMS[1:]; ALLOW=tuple(FEATURES)
IDS=['appointment_id','patient_id','index_at','split']
OBS=IDS+['active_at_index','treatment','no_show']+list(ALLOW)
ASSIGN=['sms_opt_in','prior_no_show_rate','vehicle_available','transport_difficulty','financial_difficulty','timing_conflict','caring_responsibility']
METHODS=['unadjusted','ipw','hajek','g_computation','dml_aipw','dr_cate','causal_forest']
NOTICE='Synthetic research only; not clinical effectiveness, individual outcomes or eligibility decisions.'
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1048576),b''): h.update(b)
    return h.hexdigest()
def load_observed(root=ROOT):
    f=pd.read_csv(Path(root)/'data/appointments.csv',usecols=OBS)
    f=f.loc[f.active_at_index.eq(1)].sort_values(['index_at','appointment_id']).reset_index(drop=True)
    if f.appointment_id.duplicated().any() or not f.no_show.isin([0,1]).all() or set(f.treatment)!=set(ARMS): raise ValueError('Invalid observed cohort')
    return f
def causal_graph():
    g=nx.DiGraph(); g.add_edges_from([('baseline','barriers'),('baseline','history'),('baseline','assignment'),('baseline','no_show'),('latent_patient','history'),('latent_patient','no_show'),('barriers','reported_barriers'),('barriers','no_show'),('barriers','confidence'),('survey_response','reported_barriers'),('baseline','survey_response'),('barriers','survey_response'),('confidence','no_show'),('history','assignment'),('history','no_show'),('reported_barriers','assignment'),('assignment','no_show')]); return g
def assignment_matrix(f): return f[ASSIGN].fillna(0).to_numpy(float)
def preprocessor():
    return ColumnTransformer([('num',make_pipeline(SimpleImputer(strategy='median',add_indicator=True),StandardScaler()),NUM_BASE+NUM_SURVEY),('cat',OneHotEncoder(handle_unknown='ignore',sparse_output=False),CAT_BASE)],sparse_threshold=0)
def fit_nuisance(f,target):
    prep=preprocessor(); x=prep.fit_transform(f[list(ALLOW)]); z=prep.transform(target[list(ALLOW)])
    t=f.treatment.map({a:i for i,a in enumerate(ARMS)}).to_numpy(); y=f.no_show.to_numpy(int)
    prop=LogisticRegression(C=1.,max_iter=500).fit(assignment_matrix(f),t)
    m=[]
    for j in range(4):
        model=HistGradientBoostingClassifier(max_iter=65,max_leaf_nodes=15,min_samples_leaf=60,l2_regularization=5.,learning_rate=.06,random_state=SEED).fit(x[t==j],y[t==j]); m.append(model.predict_proba(z)[:,1])
    return prop.predict_proba(assignment_matrix(target)),np.column_stack(m)
def scores(t,y,e,m,clip=.025): return m+np.eye(4)[t]*(y[:,None]-m)/np.maximum(e,clip)
def cluster_ci(v,groups):
    v=np.asarray(v,float); n=len(v); mean=float(v.mean()); s=pd.Series(v-mean).groupby(np.asarray(groups)).sum().to_numpy(); k=len(s); se=float(np.sqrt(k/(k-1)*np.sum(s*s))/n) if k>1 else np.nan
    return mean,se,mean-1.96*se,mean+1.96*se
class HonestOrthogonalForest:
    """Custom R-loss causal forest, independent patient subsamples for partition and local moment estimation. Not EconML."""
    def __init__(self,n_trees=80,seed=SEED): self.n_trees=n_trees; self.seed=seed
    def fit(self,x,yr,tr,groups):
        rng=np.random.default_rng(self.seed); _,groups=np.unique(np.asarray(groups),return_inverse=True); unique=np.unique(groups); self.trees=[]; self.honesty=[]
        for k in range(self.n_trees):
            a,b=np.array_split(rng.choice(unique,size=int(.8*len(unique)),replace=False),2); si=np.flatnonzero(np.isin(groups,a)); ei=np.flatnonzero(np.isin(groups,b))
            tree=DecisionTreeRegressor(max_depth=4,min_samples_leaf=120,max_features=.5,random_state=self.seed+k).fit(x[si],yr[si]/tr[si],sample_weight=tr[si]**2)
            leaves=tree.apply(x[ei]); num=tr[ei]*yr[ei]; den=tr[ei]**2; fallback=float(num.sum()/den.sum()); vals={}
            for l in np.unique(leaves):
                mask=leaves==l; d=den[mask].sum()
                if mask.sum()>=35 and d>=4: vals[int(l)]=float(num[mask].sum()/d)
            self.trees.append((tree,vals,fallback)); self.honesty.append(len(np.intersect1d(a,b))==0)
        return self
    def predict(self,x): return np.mean([np.array([v.get(int(l),f) for l in t.apply(x)]) for t,v,f in self.trees],axis=0)
def balance(f,t,e):
    pp=preprocessor(); z=pp.fit_transform(f[list(ALLOW)]); names=pp.get_feature_names_out(); rows=[]
    for j in range(1,4):
        a=t==j; b=t==0; sd=np.sqrt((z[a].var(0)+z[b].var(0))/2); sd[sd<1e-12]=np.nan
        before=(z[a].mean(0)-z[b].mean(0))/sd; after=(np.average(z[a],axis=0,weights=1/e[a,j])-np.average(z[b],axis=0,weights=1/e[b,0]))/sd
        rows.extend((ARMS[j],n,u,v) for n,u,v in zip(names,before,after) if np.isfinite(u) and np.isfinite(v))
    return pd.DataFrame(rows,columns=['arm','feature','smd_before','smd_after'])
def fit_observed(f):
    f=f[OBS].copy(); dev=f[f.split.isin(['train','validation'])].reset_index(drop=True); test=f[f.split.eq('test')].reset_index(drop=True)
    if dev.index_at.max()>=test.index_at.min(): raise ValueError('Nonchronological split')
    td=dev.treatment.map({a:i for i,a in enumerate(ARMS)}).to_numpy(); yd=dev.no_show.to_numpy(float); t=test.treatment.map({a:i for i,a in enumerate(ARMS)}).to_numpy(); y=test.no_show.to_numpy(float)
    ed=np.zeros((len(dev),4)); md=ed.copy(); coverage=np.zeros(len(dev),int); folds=[]
    with threadpool_limits(limits=2):
        for fold,(tr,va) in enumerate(GroupKFold(n_splits=3).split(dev,groups=dev.patient_id)):
            ed[va],md[va]=fit_nuisance(dev.iloc[tr],dev.iloc[va]); coverage[va]+=1; folds.append(dict(fold=fold,train_rows=len(tr),validation_rows=len(va),patient_overlap=len(set(dev.patient_id.iloc[tr])&set(dev.patient_id.iloc[va]))))
        print('Development cross-fitting completed', flush=True); e,m=fit_nuisance(dev,test); print('Held-out nuisance predictions completed', flush=True); pseudo=scores(td,yd,ed,md); held=scores(t,y,e,m)
        prep=preprocessor(); xd=prep.fit_transform(dev[list(ALLOW)]); xt=prep.transform(test[list(ALLOW)]); cf=test[IDS].copy(); cf['observed_arm']=test.treatment; cf['observed_no_show']=y.astype(int)
        for j,a in enumerate(ARMS): cf['estimated_propensity_'+a]=e[:,j]; cf['risk_'+a]=m[:,j]
        ate=[]; sub=[]; sens=[]; overlap=[]; fm={}; g=test.patient_id.to_numpy(); sg={'all':np.ones(len(test),bool),'survey_reported':test.survey_responded.eq(1).to_numpy(),'survey_missing':test.survey_responded.eq(0).to_numpy(),'reported_transport_barrier':test.transport_difficulty.eq(1).to_numpy(),'reported_no_transport_barrier':test.transport_difficulty.eq(0).to_numpy(),'reported_timing_barrier':test.timing_conflict.eq(1).to_numpy(),'reported_no_timing_barrier':test.timing_conflict.eq(0).to_numpy(),'age_65_plus':test.age.ge(65).to_numpy()}
        for j,a in enumerate(ARMS):
            mask=t==j; w=1/np.maximum(e[mask,j],.025); overlap.append(dict(arm=a,observed_n=int(mask.sum()),min_propensity=float(e[:,j].min()),p01=float(np.quantile(e[:,j],.01)),p99=float(np.quantile(e[:,j],.99)),max_propensity=float(e[:,j].max()),max_weight=float(w.max()),ess=float(w.sum()**2/(w@w)),below_clip=int((e[:,j]<.025).sum())))
        for j,a in enumerate(ACTIVE,1):
            print('Estimating heterogeneous effects:', a, flush=True)
            dr=held[:,j]-held[:,0]; dr_dev=pseudo[:,j]-pseudo[:,0]; cate=HistGradientBoostingRegressor(max_iter=75,max_leaf_nodes=12,min_samples_leaf=120,l2_regularization=8,learning_rate=.06,random_state=SEED+j).fit(xd,dr_dev).predict(xt)
            pair=(td==0)|(td==j); q=np.clip(ed[pair,j]/(ed[pair,j]+ed[pair,0]),.025,.975); w=(td[pair]==j).astype(float); mu=q*md[pair,j]+(1-q)*md[pair,0]
            forest=HonestOrthogonalForest(seed=SEED+j).fit(xd[pair],yd[pair]-mu,w-q,dev.patient_id.to_numpy()[pair]); fp=forest.predict(xt); fm[a]=dict(trees=len(forest.trees),all_honest=all(forest.honesty),development_pair_rows=int(pair.sum()))
            gc=m[:,j]-m[:,0]; aw=(t==j)/np.maximum(e[:,j],.025); bw=(t==0)/np.maximum(e[:,0],.025); est,se,lo,hi=cluster_ci(dr,g)
            vals={'unadjusted':y[t==j].mean()-y[t==0].mean(),'ipw':((aw-bw)*y).mean(),'hajek':(aw@y)/aw.sum()-(bw@y)/bw.sum(),'g_computation':gc.mean(),'dml_aipw':est,'dr_cate':cate.mean(),'causal_forest':fp.mean()}
            for method,val in vals.items(): ate.append(dict(arm=a,method=method,estimate=float(val),se=se if method=='dml_aipw' else np.nan,ci_low=lo if method=='dml_aipw' else np.nan,ci_high=hi if method=='dml_aipw' else np.nan,n_target=len(test)))
            for name,mask in sg.items():
                v,s,l,h=cluster_ci(dr[mask],g[mask]); sub.append(dict(arm=a,subgroup=name,n=int(mask.sum()),dml_aipw=v,ci_low=l,ci_high=h,dr_cate=float(cate[mask].mean()),causal_forest=float(fp[mask].mean()),g_computation=float(gc[mask].mean())))
            for clip in [.01,.025,.05,.10,.15]:
                z=scores(t,y,e,m,clip); sens.append((a,'propensity_floor',clip,float((z[:,j]-z[:,0]).mean()),len(test)))
            for delta in [-.05,-.02,0,.02,.05]: sens.append((a,'additive_confounding_bias',delta,est-delta,len(test)))
            prior=test.prior_no_show_rate.to_numpy(); neg=np.average(prior[t==j],weights=aw[t==j])-np.average(prior[t==0],weights=bw[t==0]); sens.append((a,'negative_control_prior_no_show_rate',0.,float(neg),len(test)))
            for threshold in [.05,.10,.15]:
                mask=(e[:,j]>=threshold)&(e[:,0]>=threshold)
                if mask.any(): sens.append((a,'overlap_restriction_changed_target',threshold,float(dr[mask].mean()),int(mask.sum())))
            cf['gcomp_effect_'+a]=gc; cf['dr_cate_'+a]=cate; cf['forest_cate_'+a]=fp; cf['dml_score_'+a]=dr
        risk=cf[['risk_'+a for a in ARMS]].to_numpy(); cf['lowest_modelled_risk_arm']=np.array(ARMS)[risk.argmin(1)]; cf['modelled_risk_reduction']=risk[:,0]-risk.min(1); bal=balance(test,t,np.maximum(e,.025))
    meta=dict(synthetic_only=True,seed=SEED,development_rows=len(dev),target_rows=len(test),development_patients=int(dev.patient_id.nunique()),target_patients=int(test.patient_id.nunique()),patients_shared_across_time=len(set(dev.patient_id)&set(test.patient_id)),folds=folds,oof_coverage_exact=bool((coverage==1).all()),feature_allowlist=list(ALLOW),assignment_features=ASSIGN,forest=fm,propensity_log_loss=float(log_loss(t,e,labels=list(range(4)))),observed_outcome_brier=float(brier_score_loss(y,m[np.arange(len(y)),t])),oracle_used_for_fitting=False,estimand='Held-out active appointment mean risk difference vs usual care; negative favours offer')
    return dict(counterfactuals=cf,ate=pd.DataFrame(ate),cate=pd.DataFrame(sub),sensitivity=pd.DataFrame(sens,columns=['arm','test','parameter','estimate','n']),overlap=pd.DataFrame(overlap),balance=bal,meta=meta,subgroups=sg)
def benchmark(root,r):
    oracle=pd.read_csv(Path(root)/'data/causal_oracle.csv',usecols=['appointment_id']+['p_'+a for a in ARMS]); cf=r['counterfactuals']; aligned=cf[['appointment_id']].merge(oracle,on='appointment_id',how='left',validate='one_to_one')
    if aligned.isna().any().any() or not aligned.appointment_id.equals(cf.appointment_id): raise ValueError('Oracle mismatch')
    rows=[]; het=[]; sub=[]
    for a in ACTIVE:
        truth=(aligned['p_'+a]-aligned['p_'+CONTROL]).to_numpy(); true=float(truth.mean())
        for v in r['ate'].query('arm == @a').itertuples(): rows.append(dict(arm=a,method=v.method,estimate=v.estimate,oracle_ate=true,bias=v.estimate-true,absolute_error=abs(v.estimate-true),oracle_in_ci=bool(v.ci_low<=true<=v.ci_high) if np.isfinite(v.ci_low) else None))
        for method,col in [('g_computation','gcomp_effect_'),('dr_cate','dr_cate_'),('causal_forest','forest_cate_')]:
            pred=cf[col+a].to_numpy(); het.append(dict(arm=a,method=method,pehe_rmse_vs_latent_oracle=float(np.sqrt(np.mean((pred-truth)**2))),mae=float(np.mean(abs(pred-truth))),correlation=float(np.corrcoef(pred,truth)[0,1])))
        for name,mask in r['subgroups'].items(): sub.append(dict(arm=a,subgroup=name,oracle_ate=float(truth[mask].mean())))
    subgroup=r['cate'].merge(pd.DataFrame(sub),on=['arm','subgroup'],validate='one_to_one'); subgroup['dml_bias']=subgroup.dml_aipw-subgroup.oracle_ate
    return dict(oracle_ate_comparison=pd.DataFrame(rows),oracle_heterogeneity=pd.DataFrame(het),oracle_subgroups=subgroup)

def integrate(root,r,b,manifest):
    src=root/'database/carepath_ai_phase4.db'; dest=root/'database/carepath_ai_phase5.db'; tmp=dest.with_suffix('.tmp.db'); tmp.unlink(missing_ok=True); shutil.copyfile(src,tmp)
    try:
        with connect(tmp) as c:
            c.executescript((root/'carepath/phase5_schema.sql').read_text()); tables=[x[0] for x in c.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' AND name NOT LIKE 'causal_%'")]; counts={t:c.execute(f'SELECT count(*) FROM {t}').fetchone()[0] for t in tables}
            c.execute('INSERT INTO causal_runs VALUES(?,?,?,1)',(RUN_ID,'0.5.0',json.dumps(manifest,allow_nan=False)))
            for v in r['ate'].merge(b['oracle_ate_comparison'][['arm','method','oracle_ate']],on=['arm','method']).itertuples():
                c.execute('INSERT INTO causal_effects VALUES(?,?,?,?,?,?,?,?)',(RUN_ID,v.arm,v.method,v.estimate,None if pd.isna(v.ci_low) else v.ci_low,None if pd.isna(v.ci_high) else v.ci_high,v.oracle_ate,v.n_target))
            cf=r['counterfactuals']
            for a in ARMS:
                rows=zip(cf.appointment_id,cf['estimated_propensity_'+a],cf['risk_'+a],cf['gcomp_effect_'+a] if a!=CONTROL else np.zeros(len(cf)),cf['dr_cate_'+a] if a!=CONTROL else [None]*len(cf),cf['forest_cate_'+a] if a!=CONTROL else [None]*len(cf))
                c.executemany('INSERT INTO causal_counterfactuals VALUES(?,?,?,?,?,?,?,?,1)',((RUN_ID,v[0],a,*v[1:]) for v in rows))
            for v in b['oracle_subgroups'].to_dict('records'): c.execute('INSERT INTO causal_subgroups VALUES(?,?,?,?,?)',(RUN_ID,v['arm'],v['subgroup'],v['n'],json.dumps(v,allow_nan=False)))
            c.executemany('INSERT INTO causal_sensitivity VALUES(?,?,?,?,?,?)',((RUN_ID,v.arm,v.test,v.parameter,v.estimate,v.n) for v in r['sensitivity'].itertuples()))
            audit(c,'S-ANALYST','synthetic_causal_analysis','causal_run',RUN_ID,{'not_live':True,'rows':len(cf)})
            checks=integrity(c); checks['prior_counts_preserved']=all(c.execute(f'SELECT count(*) FROM {t}').fetchone()[0]==n+(t=='audit_events') for t,n in counts.items()); checks['counterfactual_rows']=c.execute('SELECT count(*) FROM causal_counterfactuals').fetchone()[0]
            if checks['integrity_check']!='ok' or checks['foreign_key_violations'] or not checks['prior_counts_preserved'] or checks['counterfactual_rows']!=4*len(cf): raise RuntimeError(checks)
        tmp.replace(dest)
    finally: tmp.unlink(missing_ok=True)
    return checks

def get_counterfactual(db,appointment_id):
    with connect(db) as c: rows=c.execute('SELECT arm,estimated_propensity,potential_risk,gcomp_effect,dr_cate,forest_cate FROM causal_counterfactuals WHERE run_id=? AND appointment_id=? ORDER BY arm',(RUN_ID,appointment_id)).fetchall()
    if not rows: raise KeyError(appointment_id)
    return {'appointment_id':appointment_id,'synthetic_only':True,'notice':NOTICE,'arms':[dict(v) for v in rows]}

def plots(out,r,b):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    def save(name): plt.tight_layout(); plt.savefig(out/(name+'.png'),dpi=140,bbox_inches='tight'); plt.close('all')
    g=causal_graph(); pos={'baseline':(0,3),'latent_patient':(0,1),'barriers':(1,4),'survey_response':(1,2.8),'history':(1,1),'confidence':(2,4),'reported_barriers':(2,2.7),'assignment':(3,2),'no_show':(4,2)}
    plt.figure(figsize=(12,6)); nx.draw_networkx(g,pos,node_size=3000,node_color='#b9e4dc',font_size=9,arrowsize=18,edge_color='#64748b'); plt.title('Point-treatment DAG | assumed simulator structure'); plt.axis('off'); save('causal_dag')
    df=b['oracle_ate_comparison']; fig,ax=plt.subplots(figsize=(10,5));
    for off,method in zip(np.linspace(-.3,.3,len(METHODS)),METHODS):
        sub=df[df.method.eq(method)]; ax.scatter(np.arange(3)+off,100*sub.estimate,label=method,s=38)
    ax.scatter(np.arange(3),100*df[df.method.eq('dml_aipw')].oracle_ate,marker='D',c='black',label='oracle',s=65); ax.axhline(0,c='gray',ls='--'); ax.set_xticks(range(3),ACTIVE); ax.set_ylabel('Risk difference (percentage points)'); ax.legend(ncol=3,fontsize=8); ax.set_title('Observed-data estimates vs simulation oracle'); save('ate_comparison')
    cf=r['counterfactuals']; plt.figure(figsize=(9,5));
    for a in ARMS: plt.hist(cf['estimated_propensity_'+a],bins=35,histtype='step',density=True,label=a)
    plt.xlabel('Estimated assignment probability'); plt.ylabel('Density'); plt.legend(); plt.title('Held-out propensity overlap'); save('propensity_overlap')
    bal=r['balance']; bal=bal[bal.arm.eq('transport_offer')]; bal=bal.reindex(bal.smd_before.abs().nlargest(15).index); plt.figure(figsize=(9,6)); plt.scatter(bal.smd_before.abs(),bal.feature,label='unweighted'); plt.scatter(bal.smd_after.abs(),bal.feature,label='IPW'); plt.axvline(.1,c='gray',ls='--'); plt.xlabel('Absolute standardised mean difference'); plt.legend(); save('covariate_balance_transport')
    s=b['oracle_subgroups']; s=s[(s.arm=='transport_offer') & s.subgroup.str.contains('transport')]; plt.figure(figsize=(8,4)); x=np.arange(len(s)); plt.bar(x-.18,100*s.oracle_ate,.36,label='oracle'); plt.bar(x+.18,100*s.causal_forest,.36,label='causal forest'); plt.xticks(x,s.subgroup,rotation=10); plt.ylabel('Risk difference (pp)'); plt.legend(); save('transport_cate')

def run(root=ROOT):
    root=Path(root); out=root/'reports/phase5'; out.mkdir(parents=True,exist_ok=True); src=root/'database/carepath_ai_phase4.db'; source_hash=sha(src)
    r=fit_observed(load_observed(root)); frozen={}
    for k in ['counterfactuals','ate','cate','sensitivity','overlap','balance']:
        p=out/(k+'.csv'); r[k].to_csv(p,index=False); frozen[p.name]=sha(p)
    (out/'fit_manifest.json').write_text(json.dumps({**r['meta'],'frozen_observed_outputs':frozen,'observed_sha256':sha(root/'data/appointments.csv')},indent=2),encoding='utf-8')
    b=benchmark(root,r)
    for k,v in b.items(): v.to_csv(out/(k+'.csv'),index=False)
    g=causal_graph(); graph={'nodes':list(g.nodes),'edges':[list(v) for v in g.edges],'adjustment_set':ASSIGN,'is_dag':nx.is_directed_acyclic_graph(g)}; (out/'causal_graph.json').write_text(json.dumps(graph,indent=2),encoding='utf-8')
    manifest={**r['meta'],'frozen_observed_outputs':frozen,'oracle_sha256':sha(root/'data/causal_oracle.csv'),'source_db_sha256':source_hash,'observed_sha256':sha(root/'data/appointments.csv'),'oracle_evaluation_only':True,'notice':NOTICE}
    checks=integrate(root,r,b,manifest); plots(out,r,b)
    summary={'manifest':manifest,'database':checks,'source_unchanged':sha(src)==source_hash,'oracle_stage_preserved_frozen_outputs':all(sha(out/k)==v for k,v in frozen.items()),'dag_acyclic':graph['is_dag'],'ate_dml':b['oracle_ate_comparison'].query("method=='dml_aipw'").to_dict('records'),'max_weighted_abs_smd':float(r['balance'].smd_after.abs().max()),'min_propensity':float(r['overlap'].min_propensity.min())}
    (out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False),encoding='utf-8'); return summary
