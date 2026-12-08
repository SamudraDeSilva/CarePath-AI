import json, tempfile, shutil, sqlite3, unittest
from pathlib import Path
from unittest.mock import patch
import networkx as nx
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from carepath.phase5 import fit_nuisance, ROOT, RUN_ID, ARMS, ACTIVE, ALLOW, OBS, ASSIGN, METHODS, sha, load_observed, causal_graph, scores, cluster_ci, HonestOrthogonalForest, get_counterfactual, benchmark
from carepath.foundation import connect, integrity

class Phase5Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.out=ROOT/'reports/phase5'; cls.db=ROOT/'database/carepath_ai_phase5.db'; cls.src=ROOT/'database/carepath_ai_phase4.db'; cls.s=json.loads((cls.out/'summary.json').read_text()); cls.m=cls.s['manifest']; cls.cf=pd.read_csv(cls.out/'counterfactuals.csv'); cls.ate=pd.read_csv(cls.out/'ate.csv'); cls.b=pd.read_csv(cls.out/'oracle_ate_comparison.csv'); cls.sub=pd.read_csv(cls.out/'oracle_subgroups.csv'); cls.sens=pd.read_csv(cls.out/'sensitivity.csv'); cls.f=load_observed(); cls.target=cls.f.query("split=='test'").reset_index(drop=True)
    def test_dag(self):
        g=causal_graph(); self.assertTrue(nx.is_directed_acyclic_graph(g)); self.assertTrue(g.has_edge('assignment','no_show')); self.assertEqual(set(g.predecessors('assignment')),{'baseline','history','reported_barriers'})
        g.remove_edge('assignment','no_show'); self.assertTrue(nx.is_d_separator(g,{'assignment'},{'no_show'},{'baseline','history','reported_barriers'}))
    def test_allowlist(self): self.assertEqual(set(self.m['feature_allowlist']),set(ALLOW)); self.assertFalse(set(ALLOW)&{'appointment_id','patient_id','no_show','treatment','outcome','split','index_at'}); self.assertFalse(any(x.startswith(('p_','propensity_')) for x in ALLOW)); self.assertTrue(set(ASSIGN)<=set(ALLOW))
    def test_observed_load_does_not_open_oracle(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td); (root/'data').mkdir(); shutil.copyfile(ROOT/'data/appointments.csv',root/'data/appointments.csv'); self.assertEqual(len(load_observed(root)),45676)
    def test_target_labels_and_oracle_columns_cannot_affect_nuisance(self):
        train=self.f[self.f.split!='test'].sample(3500,random_state=42); target=self.target.iloc[:80].copy(); altered=target.copy(); altered['no_show']=1-altered.no_show; altered['treatment']='usual_care'
        for a in ARMS: altered['p_'+a]=.99; altered['propensity_'+a]=.01
        with threadpool_limits(limits=2):
            with patch('pandas.read_csv',side_effect=AssertionError('Unexpected file access')):
                p,m=fit_nuisance(train,target); q,n=fit_nuisance(train,altered)
        np.testing.assert_allclose(p,q,atol=1e-12); np.testing.assert_allclose(m,n,atol=1e-12)
    def test_temporal_coverage(self): self.assertEqual(self.m['development_rows'],38354); self.assertEqual(self.m['target_rows'],7322); self.assertEqual(self.target.appointment_id.tolist(),self.cf.appointment_id.tolist()); self.assertLess(self.f[self.f.split!='test'].index_at.max(),self.target.index_at.min())
    def test_crossfit(self): self.assertTrue(self.m['oof_coverage_exact']); self.assertEqual(len(self.m['folds']),3); self.assertEqual(sum(x['validation_rows'] for x in self.m['folds']),38354); self.assertTrue(all(x['patient_overlap']==0 for x in self.m['folds']))
    def test_propensities(self):
        p=self.cf[['estimated_propensity_'+a for a in ARMS]].to_numpy(); self.assertTrue(((p>0)&(p<1)).all()); np.testing.assert_allclose(p.sum(1),1,atol=1e-12)
    def test_potential_risks(self):
        p=self.cf[['risk_'+a for a in ARMS]].to_numpy(); self.assertTrue(((p>=0)&(p<=1)).all()); self.assertEqual(self.cf.lowest_modelled_risk_arm.tolist(),np.array(ARMS)[p.argmin(1)].tolist()); np.testing.assert_allclose(self.cf.modelled_risk_reduction,p[:,0]-p.min(1),atol=1e-12)
    def test_effect_arithmetic(self):
        for a in ACTIVE: np.testing.assert_allclose(self.cf['gcomp_effect_'+a],self.cf['risk_'+a]-self.cf['risk_usual_care'],atol=1e-12)
    def test_dml_manual(self):
        t=self.cf.observed_arm.map({a:i for i,a in enumerate(ARMS)}).to_numpy(); y=self.cf.observed_no_show.to_numpy(); e=self.cf[['estimated_propensity_'+a for a in ARMS]].to_numpy(); m=self.cf[['risk_'+a for a in ARMS]].to_numpy(); sc=scores(t,y,e,m)
        for j,a in enumerate(ACTIVE,1):
            np.testing.assert_allclose(self.cf['dml_score_'+a],sc[:,j]-sc[:,0],atol=1e-12); v=self.ate.query("arm==@a and method=='dml_aipw'").iloc[0]; np.testing.assert_allclose([v.estimate,v.se,v.ci_low,v.ci_high],cluster_ci(sc[:,j]-sc[:,0],self.cf.patient_id),atol=1e-12)
    def test_ipw_manual(self):
        for a in ACTIVE:
            p=self.cf['estimated_propensity_'+a].clip(lower=.025); p0=self.cf.estimated_propensity_usual_care.clip(lower=.025); w=self.cf.observed_arm.eq(a)/p; w0=self.cf.observed_arm.eq('usual_care')/p0; y=self.cf.observed_no_show
            self.assertAlmostEqual(self.ate.query("arm==@a and method=='ipw'").estimate.iloc[0],float(((w-w0)*y).mean())); self.assertAlmostEqual(self.ate.query("arm==@a and method=='hajek'").estimate.iloc[0],float((w@y)/w.sum()-(w0@y)/w0.sum()))
    def test_estimator_coverage(self): self.assertEqual(len(self.ate),21); self.assertEqual(set(self.ate.method),set(METHODS)); self.assertTrue(np.isfinite(self.ate.estimate).all())
    def test_forest_honesty(self): self.assertTrue(all(x['all_honest'] and x['trees']==80 for x in self.m['forest'].values()))
    def test_forest_known_effect(self):
        rng=np.random.default_rng(123); x=rng.normal(size=(4000,2)); tr=rng.choice([-.5,.5],len(x)); yr=.3*tr; forest=HonestOrthogonalForest(n_trees=5).fit(x,yr,tr,np.arange(len(x))); np.testing.assert_allclose(forest.predict(x[:20]),.3,atol=1e-12); self.assertTrue(all(forest.honesty))
    def test_cate_means(self):
        for a in ACTIVE:
            for method,prefix in [('dr_cate','dr_cate_'),('causal_forest','forest_cate_')]: self.assertAlmostEqual(self.ate.query('arm==@a and method==@method').estimate.iloc[0],self.cf[prefix+a].mean())
    def test_oracle_ate_manual(self):
        o=pd.read_csv(ROOT/'data/causal_oracle.csv').set_index('appointment_id').loc[self.cf.appointment_id]
        for a in ACTIVE: np.testing.assert_allclose(self.b.query('arm==@a').oracle_ate,(o['p_'+a]-o.p_usual_care).mean(),atol=1e-12)
    def test_oracle_bias(self): np.testing.assert_allclose(self.b.bias,self.b.estimate-self.b.oracle_ate,atol=1e-12); np.testing.assert_allclose(self.b.absolute_error,self.b.bias.abs(),atol=1e-12)
    def test_oracle_frozen_outputs(self): self.assertTrue(self.s['oracle_stage_preserved_frozen_outputs']); self.assertTrue(self.m['oracle_evaluation_only']); self.assertFalse(self.m['oracle_used_for_fitting']); self.assertTrue(all(sha(self.out/k)==v for k,v in self.m['frozen_observed_outputs'].items())); self.assertEqual(sha(ROOT/'data/causal_oracle.csv'),self.m['oracle_sha256'])
    def test_oracle_heterogeneity(self):
        h=pd.read_csv(self.out/'oracle_heterogeneity.csv'); self.assertEqual(len(h),9); self.assertTrue(np.isfinite(h.pehe_rmse_vs_latent_oracle).all()); self.assertTrue((h.pehe_rmse_vs_latent_oracle>=h.mae-1e-12).all())
    def test_subgroup_counts(self): self.assertEqual(len(self.sub),24); self.assertTrue((self.sub.n>0).all()); self.assertEqual(set(self.sub.query("subgroup=='all'").n),{7322}); self.assertTrue((self.sub.ci_low<=self.sub.dml_aipw).all()); self.assertTrue((self.sub.dml_aipw<=self.sub.ci_high).all())
    def test_sensitivity_reference(self):
        for a in ACTIVE:
            v=self.ate.query("arm==@a and method=='dml_aipw'").estimate.iloc[0]; self.assertAlmostEqual(v,self.sens.query("arm==@a and test=='propensity_floor' and parameter==0.025").estimate.iloc[0]); self.assertAlmostEqual(v-.05,self.sens.query("arm==@a and test=='additive_confounding_bias' and parameter==0.05").estimate.iloc[0])
    def test_balance_and_overlap(self):
        b=pd.read_csv(self.out/'balance.csv'); o=pd.read_csv(self.out/'overlap.csv'); self.assertEqual(set(o.arm),set(ARMS)); self.assertTrue((o.ess<=o.observed_n+1e-8).all()); self.assertTrue((o.ess>0).all()); self.assertTrue(np.isfinite(b[['smd_before','smd_after']]).all().all())
    def test_db_integrity(self):
        with connect(self.db) as c: i=integrity(c); self.assertEqual(i['integrity_check'],'ok'); self.assertEqual(i['foreign_key_violations'],[]); self.assertEqual(i['table_count'],24)
    def test_db_coverage(self):
        with connect(self.db) as c: self.assertEqual(c.execute('SELECT count(*) FROM causal_counterfactuals').fetchone()[0],29288); self.assertEqual(c.execute('SELECT count(*) FROM causal_effects').fetchone()[0],21); self.assertEqual(c.execute('SELECT count(*) FROM causal_subgroups').fetchone()[0],24); self.assertEqual(c.execute('SELECT count(*) FROM causal_sensitivity').fetchone()[0],len(self.sens)); self.assertEqual(c.execute('SELECT count(*) FROM causal_counterfactuals WHERE is_simulated!=1').fetchone()[0],0)
    def test_db_roundtrip(self):
        with connect(self.db) as c: rows=pd.read_sql_query('SELECT appointment_id,arm,potential_risk,gcomp_effect FROM causal_counterfactuals',c)
        for a in ARMS:
            f=rows[rows.arm.eq(a)].set_index('appointment_id').loc[self.cf.appointment_id]; np.testing.assert_allclose(f.potential_risk,self.cf['risk_'+a],atol=1e-12); np.testing.assert_allclose(f.gcomp_effect,0 if a=='usual_care' else self.cf['gcomp_effect_'+a],atol=1e-12)
    def test_prior_tables_unchanged(self):
        self.assertEqual(sha(self.src),self.m['source_db_sha256']); self.assertTrue(self.s['source_unchanged']); self.assertTrue(self.s['database']['prior_counts_preserved'])
        with connect(self.src) as a,connect(self.db) as b:
            for t in [r[0] for r in a.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' AND name!='audit_events'")]: self.assertEqual(a.execute(f'SELECT * FROM {t} ORDER BY 1').fetchall(),b.execute(f'SELECT * FROM {t} ORDER BY 1').fetchall(),t)
    def test_lookup(self):
        d=get_counterfactual(self.db,self.cf.appointment_id.iloc[0]); self.assertTrue(d['synthetic_only']); self.assertEqual({r['arm'] for r in d['arms']},set(ARMS)); self.assertIn('not clinical',d['notice'])
        with self.assertRaises(KeyError): get_counterfactual(self.db,'unknown')
    def test_db_guard(self):
        with tempfile.TemporaryDirectory() as td:
            db=Path(td)/'guard.db'; shutil.copyfile(self.db,db)
            with self.assertRaises(sqlite3.IntegrityError):
                with connect(db) as c:
                    aid=c.execute("SELECT appointment_id FROM research_appointments WHERE split='train' AND active_at_index=1 LIMIT 1").fetchone()[0]; c.execute('INSERT INTO causal_counterfactuals VALUES(?,?,?,?,?,?,?,?,1)',(RUN_ID,aid,'usual_care',.2,.2,0,None,None))
    def test_plots(self):
        for n in ['causal_dag','ate_comparison','propensity_overlap','covariate_balance_transport','transport_cate']: self.assertGreater((self.out/(n+'.png')).stat().st_size,1000)
