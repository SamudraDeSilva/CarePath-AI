"""Phase 6: integrated replay, independent arithmetic and adversarial service tests."""
import json, sqlite3, unittest
from contextlib import closing
from pathlib import Path
from datetime import timedelta
from unittest.mock import patch
import pandas as pd
from carepath.phase6 import (ROOT, RUN_ID, MODEL_ID, CAUSAL_ID, COORD, REVIEWER, SQL, sha, load_policy, candidate_reason, provider_result, parse, iso, propose, review, dispatch, reply, withdraw, workflow_graph, report, validate)
from carepath.foundation import connect

class Phase6ReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source=ROOT/'database/carepath_ai_phase5.db'; cls.db=ROOT/'database/carepath_ai_phase6.db'; cls.out=ROOT/'reports/phase6'; cls.p=load_policy(); cls.s=json.loads((cls.out/'summary.json').read_text())
        with connect(cls.db) as c: cls.frames=report(c)
    def test_source_hash(self): self.assertEqual(sha(self.source),self.s['source_sha256'])
    def test_all_prior_tables_identical(self):
        with connect(self.source) as a,connect(self.db) as b:
            for (table,) in a.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"):
                # Compare full rows in storage order, not just counts.
                self.assertEqual(a.execute(f'SELECT * FROM "{table}"').fetchall(),b.execute(f'SELECT * FROM "{table}"').fetchall(),table)
    def test_all_validation(self):
        with connect(self.db) as c: self.assertTrue(all(validate(c,self.frames).values()))
        self.assertTrue(all(self.s['validation'].values()))
    def test_table_count(self): self.assertEqual(self.s['database']['table_count'],32)
    def test_candidate_exact_coverage(self):
        with connect(self.source) as c: rows=[dict(r) for r in c.execute(SQL,(MODEL_ID,CAUSAL_ID))]
        f=self.frames['candidates']; self.assertEqual(len(f),7322); self.assertEqual(f.appointment_id.tolist(),[r['appointment_id'] for r in rows]); self.assertEqual(set(rows[0]),{'appointment_id','patient_id','index_at','scheduled_at','sms_opt_in','contact_ref','is_synthetic','predictive_risk','reminder_cate'})
    def test_policy_arithmetic(self):
        with connect(self.source) as c: rows=[dict(r) for r in c.execute(SQL,(MODEL_ID,CAUSAL_ID))]
        with connect(self.db) as c:
            decisions=self.frames['candidates'].set_index('appointment_id').decision
            for r in rows:
                expected=candidate_reason(r,self.p)
                if expected=='propose' and c.execute('SELECT 1 FROM sms_consent_events WHERE run_id=? AND patient_id=? AND at<=?',(RUN_ID,r['patient_id'],r['index_at'])).fetchone(): expected='no_consent'
                self.assertEqual(decisions[r['appointment_id']],expected)
    def test_no_labels_or_oracle_in_policy(self):
        self.assertNotIn('research_oracle',SQL); self.assertNotRegex(SQL,r'(?<!\w)r\.no_show\b'); self.assertNotIn('a.status',SQL); self.assertNotIn('r.treatment',SQL); self.assertNotIn('oracle_ate',SQL)
    def test_counts_reconcile(self):
        f=self.frames; self.assertEqual(sum(self.s['selection'].values()),len(f['candidates'])); self.assertEqual(sum(self.s['terminal_states'].values()),len(f['jobs'])); self.assertEqual(sum(self.s['attempt_results'].values()),len(f['attempts']))
    def test_review_rejection_has_no_attempt(self): self.assertTrue(set(self.frames['jobs'].query("state=='rejected'").job_id).isdisjoint(self.frames['attempts'].job_id))
    def test_retry_spacing_and_result_reproduction(self):
        for job,f in self.frames['attempts'].groupby('job_id'):
            f=f.sort_values('attempt'); self.assertEqual(f.attempt.tolist(),list(range(1,len(f)+1))); self.assertTrue(f.result.iloc[:-1].eq('transient_failure').all())
            self.assertTrue((pd.to_datetime(f['at']).diff().dropna()>=pd.Timedelta(minutes=self.p['retry_delay_minutes'])).all())
            self.assertEqual(f.result.tolist(),[provider_result(job,n,self.p) for n in f.attempt])
    def test_delivery_and_reply_arithmetic(self):
        f=self.frames; self.assertEqual(f['jobs'].state.eq('delivered').sum(),f['attempts'].result.eq('delivered').sum()); self.assertEqual(f['replies'].job_id.nunique(),len(f['replies'])); self.assertEqual(set(f['replies'].query("disposition=='staff_review'").intent),{'change_request','help_request'})
    def test_optouts_are_patient_level(self):
        with connect(self.db) as c:
            n=c.execute("SELECT count(*) FROM sms_replies r JOIN sms_jobs j USING(job_id) JOIN appointments a USING(appointment_id) JOIN sms_consent_events e ON e.patient_id=a.patient_id AND e.run_id=j.run_id AND e.at=r.at WHERE r.intent='opt_out' AND e.source='reply_opt_out'").fetchone()[0]
        self.assertEqual(n,self.s['replies']['opt_out'])
    def test_report_roundtrip(self):
        for name,frame in self.frames.items():
            actual=pd.read_csv(self.out/(name+'.csv'))
            pd.testing.assert_frame_equal(frame.fillna(''),actual.fillna(''),check_dtype=False,check_exact=False)
    def test_graph_paths(self):
        g=workflow_graph(); self.assertTrue(g.has_edge('Retry','Due-time check')); self.assertTrue(g.has_edge('Consent recheck','Blocked')); self.assertTrue(g.has_edge('Reply','Opt-out'))

class Phase6GuardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c=sqlite3.connect(':memory:'); cls.c.row_factory=sqlite3.Row
        with closing(sqlite3.connect(ROOT/'database/carepath_ai_phase5.db')) as src: src.backup(cls.c)
        cls.c.execute('PRAGMA foreign_keys=ON'); cls.c.executescript((ROOT/'carepath/phase6_schema.sql').read_text()); cls.p=load_policy()
        cls.rows=[dict(r) for r in cls.c.execute(SQL,(MODEL_ID,CAUSAL_ID)) if candidate_reason(r,cls.p)=='propose']
    @classmethod
    def tearDownClass(cls): cls.c.close()
    def setUp(self):
        c=self.c; c.execute('SAVEPOINT fixture'); c.execute('INSERT INTO sms_runs VALUES(?,?,?,1)',(RUN_ID,'0.6.0',json.dumps(self.p)))
        self.r=self.rows[0]; r=self.r; c.execute('INSERT INTO sms_candidates VALUES(?,?,?,?,?,?,?)',(RUN_ID,r['appointment_id'],r['index_at'],r['scheduled_at'],r['predictive_risk'],r['reminder_cate'],'propose')); self.job,self.due=propose(c,r,self.p); self.review_at=iso(parse(r['index_at'])+timedelta(hours=1))
    def tearDown(self): self.c.execute('ROLLBACK TO fixture'); self.c.execute('RELEASE fixture')
    def approve(self): self.assertTrue(review(self.c,self.job,self.review_at,REVIEWER,'approve','fixture'))
    def status(self): return self.c.execute('SELECT state FROM sms_jobs WHERE job_id=?',(self.job,)).fetchone()[0]
    def test_pending_no_dispatch(self): self.assertEqual(dispatch(self.c,self.job,self.due,self.p),('noop',None))
    def test_coordinator_no_approval(self):
        with self.assertRaises(PermissionError): review(self.c,self.job,self.review_at,COORD,'approve','fixture')
    def test_inactive_reviewer(self):
        self.c.execute('UPDATE staff SET active=0 WHERE staff_id=?',(REVIEWER,))
        with self.assertRaises(PermissionError): review(self.c,self.job,self.review_at,REVIEWER,'approve','fixture')
    def test_direct_approval_guard(self):
        with self.assertRaises(sqlite3.IntegrityError): self.c.execute("UPDATE sms_jobs SET state='approved' WHERE job_id=?",(self.job,))
    def test_duplicate_job(self):
        with self.assertRaises(sqlite3.IntegrityError): propose(self.c,self.r,self.p)
    def test_reject_terminal(self):
        self.assertFalse(review(self.c,self.job,self.review_at,REVIEWER,'reject','fixture')); self.assertEqual(self.status(),'rejected'); self.assertEqual(dispatch(self.c,self.job,self.due,self.p),('noop',None))
    def test_early_no_dispatch(self): self.approve(); self.assertEqual(dispatch(self.c,self.job,self.review_at,self.p),('not_due',None))
    def test_expired_no_dispatch(self): self.approve(); self.assertEqual(dispatch(self.c,self.job,self.r['scheduled_at'],self.p),('expired',None)); self.assertEqual(self.status(),'expired')
    def test_consent_withdrawn_before_review(self):
        withdraw(self.c,self.r['patient_id'],self.r['index_at'],'simulated_withdrawal'); self.assertFalse(review(self.c,self.job,self.review_at,REVIEWER,'approve','fixture')); self.assertEqual(self.status(),'blocked_consent')
    def test_consent_withdrawn_after_review(self):
        self.approve(); withdraw(self.c,self.r['patient_id'],self.due,'simulated_withdrawal'); self.assertEqual(dispatch(self.c,self.job,self.due,self.p),('blocked_consent',None))
    def test_delivery_idempotent(self):
        self.approve()
        with patch('carepath.phase6.provider_result',return_value='delivered'): self.assertEqual(dispatch(self.c,self.job,self.due,self.p),('delivered',None)); self.assertEqual(dispatch(self.c,self.job,self.due,self.p),('noop',None))
        self.assertEqual(self.c.execute('SELECT count(*) FROM sms_attempts').fetchone()[0],1)
    def test_retry_limit_and_early_retry(self):
        self.approve()
        with patch('carepath.phase6.provider_result',return_value='transient_failure'):
            s,n=dispatch(self.c,self.job,self.due,self.p); self.assertEqual(s,'retry_wait'); self.assertEqual(dispatch(self.c,self.job,self.due,self.p),('not_due',None)); s,n=dispatch(self.c,self.job,n,self.p); self.assertEqual(s,'retry_wait'); self.assertEqual(dispatch(self.c,self.job,n,self.p),('failed',None))
        self.assertEqual(self.c.execute('SELECT count(*) FROM sms_attempts').fetchone()[0],3)
    def test_permanent_failure_no_retry(self):
        self.approve()
        with patch('carepath.phase6.provider_result',return_value='permanent_failure'): self.assertEqual(dispatch(self.c,self.job,self.due,self.p),('failed',None)); self.assertEqual(dispatch(self.c,self.job,self.due,self.p),('noop',None))
    def test_consent_rechecked_on_retry(self):
        self.approve()
        with patch('carepath.phase6.provider_result',return_value='transient_failure'): _,n=dispatch(self.c,self.job,self.due,self.p)
        withdraw(self.c,self.r['patient_id'],n,'simulated_withdrawal'); self.assertEqual(dispatch(self.c,self.job,n,self.p),('blocked_consent',None))
    def test_reply_requires_delivery(self):
        with self.assertRaises(sqlite3.IntegrityError): reply(self.c,self.job,self.due,'confirm')
    def test_reply_idempotent_and_opt_out(self):
        self.approve()
        with patch('carepath.phase6.provider_result',return_value='delivered'): dispatch(self.c,self.job,self.due,self.p)
        self.assertTrue(reply(self.c,self.job,self.due,'opt_out')); self.assertFalse(reply(self.c,self.job,self.due,'opt_out')); self.assertEqual(self.c.execute('SELECT source FROM sms_consent_events').fetchone()[0],'reply_opt_out')
    def test_direct_attempt_guard(self):
        with self.assertRaises(sqlite3.IntegrityError): self.c.execute('INSERT INTO sms_attempts VALUES(?,?,?,?,?)',(self.job,1,self.due,'delivered','OFFLINE_SIMULATOR'))
    def test_direct_delivery_guard(self):
        self.approve()
        with self.assertRaises(sqlite3.IntegrityError): self.c.execute("UPDATE sms_jobs SET state='delivered' WHERE job_id=?",(self.job,))
    def test_immutable_audit(self):
        with self.assertRaises(sqlite3.IntegrityError): self.c.execute('DELETE FROM sms_events')
    def test_contact_ref_and_real_data_guard(self):
        r=dict(self.r,contact_ref='real-number'); self.assertEqual(candidate_reason(r,self.p),'no_consent')
        with self.assertRaises(ValueError): candidate_reason(dict(self.r,is_synthetic=0),self.p)
    def test_no_outcome_effect(self):
        self.assertEqual(candidate_reason(dict(self.r,no_show=1,outcome='no_show',oracle_ate=1),self.p),candidate_reason(dict(self.r,no_show=0,outcome='attended',oracle_ate=-1),self.p))
    def test_patient_optout_blocks_later_appointment(self):
        # Use two eligible appointments of the same patient, in chronological order.
        by={}
        for r in self.rows: by.setdefault(r['patient_id'],[]).append(r)
        pair=next(v for v in by.values() if len(v)>1 and v[0]['appointment_id']!=self.r['appointment_id'] and v[0]['scheduled_at']<v[1]['index_at'])
        a,b=pair[:2]
        def add(r):
            self.c.execute('INSERT INTO sms_candidates VALUES(?,?,?,?,?,?,?)',(RUN_ID,r['appointment_id'],r['index_at'],r['scheduled_at'],r['predictive_risk'],r['reminder_cate'],'propose'))
            return propose(self.c,r,self.p)
        j,due=add(a); review(self.c,j,iso(parse(a['index_at'])+timedelta(hours=1)),REVIEWER,'approve','fixture')
        with patch('carepath.phase6.provider_result',return_value='delivered'): dispatch(self.c,j,due,self.p)
        reply(self.c,j,due,'opt_out'); j2,_=add(b)
        self.assertFalse(review(self.c,j2,iso(parse(b['index_at'])+timedelta(hours=1)),REVIEWER,'approve','fixture'))
    def test_policy_unsafe_settings_rejected(self):
        with patch('carepath.phase6.json.loads',return_value=dict(self.p,allow_external_calls=True)):
            with self.assertRaises(ValueError): load_policy()
