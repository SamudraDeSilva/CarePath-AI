import unittest,json,sqlite3,tempfile,shutil
from pathlib import Path
import pandas as pd
import numpy as np
from scipy.special import expit
from carepath.phase4 import ROOT, RUN_ID, TOL, load_bundle, explain, individual, get_explanation, importance
from carepath.phase3 import load_splits, predict, sha, MODEL_ID
from carepath.foundation import connect, integrity
class Phase4Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.b=load_bundle(); cls.frame=load_splits()['test']; cls.out=ROOT/'reports/phase4'; cls.db=ROOT/'database/carepath_ai_phase4.db'; cls.source=ROOT/'database/carepath_ai_phase3.db'; cls.s=json.loads((cls.out/'explanation_summary.json').read_text()); cls.r=explain(cls.b,cls.frame.iloc[:100]); cls.g=pd.read_csv(cls.out/'grouped_contributions.csv'); cls.t=pd.read_csv(cls.out/'transformed_contributions.csv'); cls.recon=pd.read_csv(cls.out/'reconstruction.csv'); cls.mapping=pd.read_csv(cls.out/'feature_mapping.csv')
    def test_model_hash(self): self.assertEqual(sha(ROOT/'models/phase3/prediction_model.joblib'),self.s['manifest']['model_sha256'])
    def test_source_hash(self): self.assertEqual(sha(self.source),self.s['manifest']['source_db_sha256'])
    def test_test_hash(self): self.assertEqual(sha(ROOT/'data/splits/test.csv'),self.s['manifest']['test_sha256'])
    def test_all_coverage(self):
        for f in [self.g,self.t,self.recon]: self.assertEqual(f.appointment_id.tolist(),self.frame.appointment_id.tolist())
    def test_feature_mapping(self):
        self.assertEqual(len(self.mapping),50); self.assertEqual(set(self.mapping.original_feature),set(self.b['features'])); self.assertEqual(len(set(self.mapping.transformed_feature)),50)
    def test_grouping(self):
        for f in self.b['features']: np.testing.assert_allclose(self.g[f],self.t[self.mapping.loc[self.mapping.original_feature.eq(f),'transformed_feature']].sum(axis=1),atol=TOL,rtol=0)
    def test_raw_additivity(self): np.testing.assert_allclose(self.r['raw'].sum(1)+self.r['base'],self.r['margin'],atol=TOL,rtol=0)
    def test_native_parity(self): self.assertLess(self.s['errors']['native'],TOL)
    def test_calibrated_all(self):
        p=expit(self.recon.calibrated_base+self.g[self.b['features']].sum(axis=1)); np.testing.assert_allclose(p,predict(self.b,self.frame).no_show_probability,atol=TOL,rtol=0)
    def test_probability_unchanged(self): np.testing.assert_allclose(self.recon.predicted_probability,pd.read_csv(ROOT/'reports/phase3/champion_predictions.csv').no_show_probability,atol=TOL,rtol=0)
    def test_global_importance(self):
        g=pd.read_csv(self.out/'global_grouped.csv').set_index('feature'); np.testing.assert_allclose(g.loc[self.b['features'],'mean_abs_log_odds'],self.g[self.b['features']].abs().mean(),atol=TOL,rtol=0)
    def test_target_independence(self):
        f=self.frame.iloc[:3].copy(); a=explain(self.b,f); f['no_show']=1-f['no_show']; np.testing.assert_allclose(a['grouped'],explain(self.b,f)['grouped'])
    def test_unknown_category(self):
        f=self.frame.iloc[:1].copy(); f['department']='unseen'; self.assertTrue(np.isfinite(explain(self.b,f)['grouped']).all())
    def test_missing_survey(self):
        f=self.frame[self.frame.survey_responded.eq(0)].iloc[:3]; r=explain(self.b,f); p=individual(f,r,0); self.assertIsNone(next(x['value'] for x in p['contributions'] if x['feature']=='transport_difficulty'))
    def test_missing_feature(self):
        with self.assertRaises(ValueError): explain(self.b,self.frame.iloc[:1].drop(columns='age'))
    def test_empty(self):
        with self.assertRaises(ValueError): explain(self.b,self.frame.iloc[:0])
    def test_db_integrity(self):
        with connect(self.db) as c: r=integrity(c); self.assertEqual(r['integrity_check'],'ok'); self.assertEqual(r['foreign_key_violations'],[]); self.assertEqual(r['table_count'],19)
    def test_db_all_roundtrip(self):
        with connect(self.db) as c: rows=c.execute('SELECT p.appointment_id,e.payload_json,p.no_show_probability,e.predicted_probability FROM prediction_explanations e JOIN predictions p USING(prediction_id) WHERE e.run_id=?',(RUN_ID,)).fetchall()
        self.assertEqual(len(rows),len(self.frame)); self.assertEqual({x[0] for x in rows},set(self.frame.appointment_id)); lookup=self.g.set_index('appointment_id')
        for aid,p,original,stored in rows:
            d=json.loads(p); self.assertAlmostEqual(original,stored); self.assertAlmostEqual(float(expit(d['base_log_odds']+sum(x['log_odds'] for x in d['contributions']))),original); np.testing.assert_allclose([x['log_odds'] for x in d['contributions']],lookup.loc[aid,self.b['features']].astype(float),atol=TOL,rtol=0)
    def test_metadata(self):
        with connect(self.db) as c: self.assertEqual(c.execute("SELECT count(*) FROM predictions WHERE model_id=? AND json_extract(explanation_json,'$.explanation_status')='available_phase4'",(MODEL_ID,)).fetchone()[0],7322)
    def test_no_operational_changes(self):
        with connect(self.source) as a,connect(self.db) as b:
            for t in ('communications','interventions','intervention_decisions','transport_referrals','transport_bookings','appointments','patients','surveys','barriers','model_registry'): self.assertEqual(a.execute(f'SELECT * FROM {t} ORDER BY 1').fetchall(),b.execute(f'SELECT * FROM {t} ORDER BY 1').fetchall())
    def test_lookup(self):
        d=get_explanation(self.db,self.frame.iloc[0].appointment_id); self.assertTrue(d['synthetic_only']); self.assertIn('not a causal effect',d['notice']); self.assertEqual(len(d['contributions']),27)
    def test_unknown_lookup(self):
        with self.assertRaises(KeyError): get_explanation(self.db,'unknown')
    def test_db_guard(self):
        with tempfile.TemporaryDirectory() as td:
            db=Path(td)/'guard.db'; shutil.copyfile(self.db,db)
            with self.assertRaises(sqlite3.IntegrityError):
                with connect(db) as c:
                    pid=c.execute('SELECT prediction_id FROM predictions WHERE model_id=? LIMIT 1',(MODEL_ID,)).fetchone()[0]; c.execute('DELETE FROM prediction_explanations WHERE prediction_id=?',(pid,)); c.execute('INSERT INTO prediction_explanations VALUES(?,?,?,?,?,1)',(RUN_ID,pid,0.999,0.999,'{}'))
    def test_plots(self):
        for f in ['global_importance','beeswarm','waterfall_highest_risk','waterfall_lowest_risk','waterfall_missing_survey','dependence_attendance_confidence','dependence_prior_no_show_rate','dependence_distance_km']: self.assertGreater((self.out/(f+'.png')).stat().st_size,1000)
