import unittest,json,tempfile
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from carepath.phase3 import ROOT,ALGORITHMS,MODEL_ID,load_splits,temporal_folds,validation_parts,predict,metrics,threshold_for_recall,sha
from carepath.phase2 import BASE,FEATURES
from carepath.foundation import connect,integrity
class Phase3Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.parts=load_splits(); cls.test=cls.parts['test']; cls.bundle=joblib.load(ROOT/'models/phase3/prediction_model.joblib'); cls.out=ROOT/'reports/phase3'; cls.result=json.loads((cls.out/'metrics.json').read_text()); cls.pred=predict(cls.bundle,cls.test); cls.compare=pd.read_csv(cls.out/'model_comparison.csv'); cls.db=ROOT/'database/carepath_ai_phase3.db'
    def test_counts(self): self.assertEqual([len(p) for p in self.parts.values()],[30853,7501,7322])
    def test_feature_allowlist(self): self.assertEqual(self.bundle['features'],FEATURES if self.bundle['mode']=='survey' else BASE)
    def test_no_leakage(self): self.assertFalse(set(self.bundle['features'])&{'patient_id','appointment_id','no_show','treatment','outcome','index_at','p_usual_care'})
    def test_folds(self):
        times=pd.to_datetime(self.parts['train'].index_at,utc=True)
        for a,b in temporal_folds(self.parts['train']): self.assertLess(times.iloc[a].max()+pd.Timedelta(days=2),times.iloc[b].min())
    def test_validation_gap(self):
        a,b=validation_parts(self.parts['validation']); times=pd.to_datetime(self.parts['validation'].index_at,utc=True); self.assertLess(times.iloc[a].max()+pd.Timedelta(days=2),times.iloc[b].min())
    def test_all_experiments(self):
        for mode in ('baseline','survey'):
            for split in ('validation_selection','test'): self.assertEqual(set(self.compare.query('mode==@mode and split==@split').algorithm),set(ALGORITHMS))
    def test_tuning(self): self.assertEqual(len(pd.read_csv(self.out/'temporal_cv.csv')),28)
    def test_selection(self):
        v=self.compare[self.compare.split.eq('validation_selection')].sort_values(['pr_auc','brier'],ascending=[False,True]).iloc[0]; self.assertEqual((v.algorithm,v['mode']),(self.bundle['algorithm'],self.bundle['mode']))
    def test_probabilities(self): self.assertTrue(self.pred.no_show_probability.between(0,1).all())
    def test_target_independence(self):
        x=self.test.iloc[:100].copy(); q=predict(self.bundle,x); x['no_show']=1-x['no_show']; np.testing.assert_allclose(q.no_show_probability,predict(self.bundle,x).no_show_probability)
    def test_missing_feature(self):
        with self.assertRaises(ValueError): predict(self.bundle,self.test.drop(columns=self.bundle['features'][0]))
    def test_missing_survey(self):
        p=self.test[self.test.survey_responded.eq(0)]; self.assertTrue(np.isfinite(predict(self.bundle,p).no_show_probability).all())
    def test_unknown_category(self):
        x=self.test.iloc[:1].copy(); x['department']='unknown department'; self.assertTrue(np.isfinite(predict(self.bundle,x).no_show_probability).all())
    def test_risk_band(self): self.assertTrue((self.pred.support_review_flag==self.pred.risk_band.isin(['high','very_high'])).all())
    def test_metrics_reproduced(self):
        m=metrics(self.test.no_show,self.pred.no_show_probability,self.bundle['threshold']); self.assertAlmostEqual(m['roc_auc'],self.result['test']['roc_auc']); self.assertAlmostEqual(m['pr_auc'],self.result['test']['pr_auc']); self.assertEqual(m['tp']+m['tn']+m['fp']+m['fn'],len(self.test))
    def test_input_fingerprints(self):
        for name,h in self.result['manifest']['split_sha256'].items(): self.assertEqual(h,sha(ROOT/'data/splits'/f'{name}.csv'))
    def test_threshold(self):
        p=np.array([.1,.2,.3,.4,.5]); y=np.array([0,1,0,1,1]); t=threshold_for_recall(y,p); self.assertGreaterEqual(((p>=t)&(y==1)).sum()/y.sum(),.8)
    def test_database_integrity(self):
        with connect(self.db) as c:
            r=integrity(c); self.assertEqual(r['integrity_check'],'ok'); self.assertEqual(r['foreign_key_violations'],[])
    def test_database_prediction_roundtrip(self):
        with connect(self.db) as c:
            p=pd.read_sql_query('SELECT appointment_id,no_show_probability FROM predictions WHERE model_id=?',c,params=(MODEL_ID,)); self.assertEqual(len(p),len(self.test)); self.assertTrue(p.appointment_id.is_unique); q=p.set_index('appointment_id').loc[self.test.appointment_id]; np.testing.assert_allclose(q.no_show_probability,self.pred.no_show_probability)
    def test_no_new_actions(self):
        with connect(self.db) as a,connect(ROOT/'database/carepath_ai_phase2.db') as b:
            for t in ('communications','interventions','transport_referrals','transport_bookings'): self.assertEqual(a.execute(f'SELECT count(*) FROM {t}').fetchone()[0],b.execute(f'SELECT count(*) FROM {t}').fetchone()[0])
    def test_registry(self):
        with connect(self.db) as c: self.assertEqual(c.execute('SELECT validation_status FROM model_registry WHERE model_id=?',(MODEL_ID,)).fetchone()[0],'synthetic_validated')
    def test_unseen_cohort(self):
        s=pd.read_csv(self.out/'subgroup_metrics.csv'); n=(~self.test.patient_id.isin(set(self.parts['train'].patient_id)|set(self.parts['validation'].patient_id))).sum(); self.assertEqual(int(s.query('group=="unseen_patient"').n.iloc[0]),n)
