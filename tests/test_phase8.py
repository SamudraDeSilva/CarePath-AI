"""Phase 8 agent policy, source isolation, review guards and integration tests."""
import unittest, sqlite3, json
from dataclasses import replace
from contextlib import closing
from datetime import timedelta
import pandas as pd
import networkx as nx
from carepath.foundation import connect
from carepath.phase8 import *

class PolicyTests(unittest.TestCase):
    def setUp(self):
        self.p=load_policy(); self.x=Context('A','P','index_shadow','2025-07-05T08:00:00Z','2025-07-07T08:00:00Z',.5,(('lead_days',.2),), (('reminder_offer',-.04,.3),('transport_offer',-.12,.2),('scheduling_offer',-.07,.2)),True,None)
    def action(self,**kw): return orchestrate(replace(self.x,**kw),self.p)[0].action
    def follow(self,**kw):
        return self.action(**{'stage':'chat_followup','session_id':'C','chat_state':'staff_review',**kw})
    def test_reminder(self): self.assertEqual(self.action(),'sms_reminder_review')
    def test_low_risk(self): self.assertEqual(self.action(risk=.1),'no_action')
    def test_transport(self): self.assertEqual(self.action(support_consent=True,survey_transport=True),'transport_review')
    def test_scheduling(self): self.assertEqual(self.action(support_consent=True,survey_timing=True),'schedule_review')
    def test_support_consent_required(self): self.assertEqual(self.action(survey_transport=True),'sms_reminder_review')
    def test_no_optin(self): self.assertEqual(self.action(opt_in=False),'suppressed')
    def test_past_withdrawal(self): self.assertEqual(self.action(withdrawal_at='2025-07-04T08:00:00Z'),'suppressed')
    def test_future_withdrawal(self): self.assertEqual(self.action(withdrawal_at='2025-07-06T08:00:00Z'),'sms_reminder_review')
    def test_equal_time_withdrawal(self): self.assertEqual(self.action(withdrawal_at=self.x.at),'suppressed')
    def test_low_effect(self): self.assertEqual(self.action(effects=tuple((a,-.001,.2) for a in ARMS)),'no_action')
    def test_low_propensity(self): self.assertEqual(self.action(effects=tuple((a,-.2,.001) for a in ARMS)),'no_action')
    def test_harmful_effect(self): self.assertEqual(self.action(effects=tuple((a,.1,.2) for a in ARMS)),'no_action')
    def test_xai_not_barrier(self): self.assertEqual(self.action(xai=(('transport_difficulty',5.),)),'sms_reminder_review')
    def test_confirmed(self): self.assertEqual(self.follow(chat_state='confirmed'),'no_action')
    def test_chat_optout(self): self.assertEqual(self.follow(chat_opt_out=True),'suppressed')
    def test_chat_opted_state(self): self.assertEqual(self.follow(chat_state='opted_out'),'suppressed')
    def test_urgent_priority(self): self.assertEqual(self.follow(chat_state='emergency_guidance',opt_in=False,chat_opt_out=True),'urgent_review')
    def test_clinical_priority(self): self.assertEqual(self.follow(chat_state='clinical_review',opt_in=False),'clinical_review')
    def test_transport_request(self): self.assertEqual(self.follow(chat_barriers=('transport',),risk=.01),'transport_review')
    def test_accessibility_request(self): self.assertEqual(self.follow(chat_barriers=('accessibility',)),'transport_review')
    def test_schedule_request(self): self.assertEqual(self.follow(first_intent='change_request'),'schedule_review')
    def test_work_request(self): self.assertEqual(self.follow(chat_barriers=('work',)),'schedule_review')
    def test_multi_support(self): self.assertEqual(self.follow(chat_barriers=('transport','work')),'multi_support_review')
    def test_other_support(self): self.assertEqual(self.follow(chat_barriers=('language',)),'staff_review')
    def test_unknown_followup(self): self.assertEqual(self.follow(chat_state='unknown'),'staff_review')
    def test_explicit_request_overrides_model(self): self.assertEqual(self.follow(chat_barriers=('transport',),effects=tuple((a,.1,.001) for a in ARMS)),'transport_review')
    def test_trace_sequence(self):
        plan,traces=orchestrate(self.x,self.p); self.assertEqual([a for a,_ in traces],['risk','explanation','causal','context_consent','planner']); self.assertIs(traces[-1][1]['execution'],False)
    def test_graph(self):
        g=workflow_graph(); self.assertTrue(nx.is_directed_acyclic_graph(g)); self.assertTrue(nx.has_path(g,'Phase 7 dialogue','Review ledger only'))

class IntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.src=ROOT/'database/carepath_ai_phase7.db'; cls.db=ROOT/'database/carepath_ai_phase8.db'; cls.out=ROOT/'reports/phase8'; cls.p=load_policy(); cls.summary=json.loads((cls.out/'summary.json').read_text())
        with connect(cls.src) as c:
            c.set_authorizer(source_authorizer); cls.contexts=source_contexts(c)
        with connect(cls.db) as c: cls.f=report(c)
    def test_source_unchanged(self): self.assertEqual(sha(self.src),self.summary['source_sha256'])
    def test_previous_tables_identical(self):
        with connect(self.src) as a, connect(self.db) as b:
            for (t,) in a.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"):
                self.assertEqual(a.execute(f'SELECT * FROM "{t}"').fetchall(),b.execute(f'SELECT * FROM "{t}"').fetchall(),t)
    def test_oracle_access_denied(self):
        with connect(self.src) as c:
            c.set_authorizer(source_authorizer)
            for q in ['SELECT * FROM research_oracle','SELECT no_show FROM research_appointments','SELECT status FROM appointments','SELECT oracle_ate FROM causal_effects']:
                with self.assertRaises(sqlite3.DatabaseError): c.execute(q).fetchone()
    def test_coverage(self): self.assertEqual(len(self.contexts),7737); self.assertEqual(self.summary['stages'],{'index_shadow':7322,'chat_followup':415})
    def test_index_has_no_future_chat(self): self.assertTrue(all(x.session_id is None and x.chat_state is None and not x.chat_barriers for x in self.contexts if x.stage=='index_shadow'))
    def test_validation(self):
        with connect(self.db) as c: self.assertTrue(all(validate(c,self.f,self.contexts,self.p).values()))
        self.assertTrue(all(self.summary['validation'].values()))
    def test_table_count(self): self.assertEqual(self.summary['database']['table_count'],44)
    def test_csv_consistency(self):
        for n,f in self.f.items(): pd.testing.assert_frame_equal(f.fillna(''),pd.read_csv(self.out/(n+'.csv')).fillna(''),check_dtype=False,check_exact=False)
    def test_approvals_not_execution(self): self.assertEqual(self.summary['executed_actions'],0); self.assertTrue(all(json.loads(v)['execution_allowed'] is False for v in self.f['plans'].evidence_json))
    def test_no_repeat_sms(self): self.assertFalse(self.f['plans'].loc[self.f['plans'].stage.eq('chat_followup'),'action'].eq('sms_reminder_review').any())
    def test_review_counts(self): self.assertEqual(len(self.f['reviews'])+self.summary['ordinary_pending'],self.summary['ordinary_reviewable'])
    def test_opt_out_followups(self):
        x={plan_id(x):x for x in self.contexts if x.chat_opt_out}; self.assertEqual(len(x),16); self.assertTrue(all(self.f['plans'].set_index('plan_id').loc[k,'action']=='suppressed' for k in x))
    def test_reviewer_independent(self): self.assertTrue(self.f['reviews'].reviewer_id.eq('S-REVIEW').all())
    def test_immutable_plans(self):
        with connect(self.db) as c:
            with self.assertRaises(sqlite3.IntegrityError): c.execute('UPDATE agent_plans SET reason=reason')
    def test_immutable_trace(self):
        with connect(self.db) as c:
            with self.assertRaises(sqlite3.IntegrityError): c.execute('DELETE FROM agent_traces')
    def test_immutable_events(self):
        with connect(self.db) as c:
            with self.assertRaises(sqlite3.IntegrityError): c.execute('DELETE FROM agent_events')
    def test_unauthorized_review(self):
        with connect(self.db) as c:
            with self.assertRaises(PermissionError): record_review(c,self.contexts[0],self.contexts[0].at,'approved_simulated','bad role',reviewer='S-COORD')
    def test_database_rejects_nonreviewable(self):
        with connect(self.db) as c:
            pid,at=c.execute("SELECT plan_id,at FROM agent_plans WHERE action='no_action' LIMIT 1").fetchone()
            with self.assertRaises(sqlite3.IntegrityError): c.execute('INSERT INTO agent_reviews VALUES(?,?,?,?,?)',(pid,'S-REVIEW',at,'approved_simulated','invalid'))
    def test_database_rejects_expired_review(self):
        with connect(self.db) as c:
            pid,at=c.execute("SELECT plan_id,expires_at FROM agent_plans WHERE action IN ('transport_review','sms_reminder_review') AND plan_id NOT IN (SELECT plan_id FROM agent_reviews) LIMIT 1").fetchone()
            with self.assertRaises(sqlite3.IntegrityError): c.execute('INSERT INTO agent_reviews VALUES(?,?,?,?,?)',(pid,'S-REVIEW',at,'approved_simulated','invalid'))
    def test_duplicate_plan_guard(self):
        with connect(self.db) as c:
            with self.assertRaises(sqlite3.IntegrityError): c.execute('INSERT INTO agent_plans SELECT * FROM agent_plans LIMIT 1')
    def test_review_withdrawal_blocks(self):
        xmap={plan_id(x):x for x in self.contexts}
        with connect(self.db) as c:
            pid=c.execute("SELECT plan_id FROM agent_plans WHERE action='sms_reminder_review' AND plan_id NOT IN (SELECT plan_id FROM agent_reviews) LIMIT 1").fetchone()[0]
            x=xmap[pid]; when=iso(parse(x.at)+timedelta(minutes=15)); fixture=replace(x,withdrawal_at=when)
            c.execute('SAVEPOINT test_review')
            try: self.assertEqual(record_review(c,fixture,when,'approved_simulated','synthetic test'),'blocked')
            finally: c.execute('ROLLBACK TO test_review'); c.execute('RELEASE test_review')
    def test_review_expiry_blocks(self):
        xmap={plan_id(x):x for x in self.contexts}
        with connect(self.db) as c:
            pid=c.execute("SELECT plan_id FROM agent_plans WHERE action='sms_reminder_review' AND plan_id NOT IN (SELECT plan_id FROM agent_reviews) LIMIT 1").fetchone()[0]; x=xmap[pid]
            c.execute('SAVEPOINT test_review')
            try: self.assertEqual(record_review(c,x,x.expires_at,'approved_simulated','synthetic test'),'blocked')
            finally: c.execute('ROLLBACK TO test_review'); c.execute('RELEASE test_review')
    def test_review_requires_independent_role(self):
        with connect(self.db) as c:
            pid,at=c.execute("SELECT plan_id,at FROM agent_plans WHERE action='sms_reminder_review' AND plan_id NOT IN (SELECT plan_id FROM agent_reviews) LIMIT 1").fetchone()
            with self.assertRaises(sqlite3.IntegrityError): c.execute('INSERT INTO agent_reviews VALUES(?,?,?,?,?)',(pid,'S-COORD',at,'approved_simulated','invalid'))
