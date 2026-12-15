"""Deterministic multi-agent shadow replay. No execution or live clinical decisions."""
from pathlib import Path
from dataclasses import dataclass, replace
from datetime import timedelta
from collections import defaultdict
import json, math, os, shutil, sqlite3, heapq
from contextlib import closing
import pandas as pd
import networkx as nx
from .foundation import connect, integrity, authorize
from .phase6 import sha, parse, iso, uniform
ROOT=Path(__file__).resolve().parents[1]
VERSION='0.8.0'; RUN_ID='AGENT-080'; REVIEWER='S-REVIEW'; PROPOSER='S-COORD'
NOTICE='Offline synthetic shadow planning only. No messages, bookings, appointment changes or live referrals.'
ARMS=('reminder_offer','transport_offer','scheduling_offer')
REVIEWABLE={'sms_reminder_review','transport_review','schedule_review','multi_support_review','staff_review'}
ACTIONS={'no_action','suppressed','urgent_review','clinical_review'}|REVIEWABLE
INDEX_SQL='''SELECT s.appointment_id,a.patient_id,s.index_at,a.scheduled_at,p.sms_opt_in,p.is_synthetic,p.contact_ref,
 pr.no_show_probability risk,pr.predicted_at,x.payload_json,x.predicted_probability explained_risk,x.is_simulated xai_synthetic,
 v.support_consent,v.transport_difficulty,v.accessibility_need,v.timing_conflict,v.recorded_at survey_at
 FROM sms_candidates s JOIN appointments a USING(appointment_id) JOIN patients p USING(patient_id)
 JOIN predictions pr ON pr.appointment_id=s.appointment_id AND pr.model_id='M-PRED-030' AND pr.is_simulated=1
 JOIN prediction_explanations x ON x.prediction_id=pr.prediction_id AND x.run_id='XAI-040'
 LEFT JOIN surveys v ON v.appointment_id=s.appointment_id AND v.recorded_at<=s.index_at
 WHERE s.run_id='SMS-060' ORDER BY s.index_at,s.appointment_id'''
EFFECT_SQL="SELECT appointment_id,arm,forest_cate,estimated_propensity FROM causal_counterfactuals WHERE run_id='CAUSAL-050' AND is_simulated=1 AND arm!='usual_care'"
CHAT_SQL='''SELECT s.session_id,j.appointment_id,t.at,t.next_state,t.intent,t.opt_out,
 (SELECT intent FROM chat_turns WHERE session_id=s.session_id AND turn_no=1) first_intent
 FROM chat_sessions s JOIN sms_jobs j USING(job_id) JOIN chat_turns t USING(session_id)
 WHERE s.run_id='CHAT-070' AND t.turn_no=(SELECT max(turn_no) FROM chat_turns WHERE session_id=s.session_id)
 ORDER BY t.at,s.session_id'''
WITHDRAW_SQL="SELECT patient_id,at FROM sms_consent_events WHERE run_id='SMS-060' UNION ALL SELECT o.patient_id,o.at FROM chat_opt_outs o JOIN chat_sessions s USING(session_id) WHERE s.run_id='CHAT-070'"
@dataclass(frozen=True)
class Context:
    appointment_id: str; patient_id: str; stage: str; at: str; expires_at: str
    risk: float; xai: tuple; effects: tuple; opt_in: bool; withdrawal_at: str|None
    support_consent: bool=False; survey_transport: bool=False; survey_timing: bool=False
    session_id: str|None=None; chat_state: str|None=None; chat_intent: str|None=None
    first_intent: str|None=None; chat_barriers: tuple=(); chat_opt_out: bool=False
@dataclass(frozen=True)
class Plan:
    action: str; reason: str; effect: float|None=None

def load_policy(root=ROOT):
    p=json.loads((Path(root)/'config/phase8_policy.json').read_text())
    if p.get('mode')!='offline_shadow_replay' or any(p.get(k) is not False for k in ('allow_external_calls','allow_real_patient_data','allow_execution')): raise ValueError('Synthetic shadow mode only')
    for k in ('risk_threshold','minimum_effect_reduction','minimum_propensity','simulated_approval_probability','simulated_rejection_probability'):
        if type(p.get(k)) not in (int,float) or not math.isfinite(p[k]) or not 0<=p[k]<=1: raise ValueError(k)
    if p['minimum_propensity']<=0 or p['simulated_approval_probability']+p['simulated_rejection_probability']>1 or type(p.get('review_delay_minutes')) is not int or not 0<p['review_delay_minutes']<=60 or type(p.get('seed')) is not int: raise ValueError('Invalid policy')
    return p

def source_authorizer(action,arg1,arg2,db,trigger):
    if action==sqlite3.SQLITE_READ and (arg1=='research_oracle' or (arg1=='research_appointments' and arg2 in {'no_show','treatment'}) or (arg1=='appointments' and arg2=='status') or (arg1=='causal_effects' and arg2=='oracle_ate') or arg1=='causal_subgroups'): return sqlite3.SQLITE_DENY
    return sqlite3.SQLITE_OK

def source_contexts(c):
    withdrawals={}
    for pid,at in c.execute(WITHDRAW_SQL): withdrawals[pid]=min(withdrawals.get(pid,at),at)
    effects=defaultdict(dict)
    for aid,arm,e,prop in c.execute(EFFECT_SQL):
        if arm not in ARMS or arm in effects[aid] or e is None or not math.isfinite(e) or not -1<=e<=1 or prop is None or not 0<=prop<=1: raise ValueError('Invalid frozen causal input')
        effects[aid][arm]=(float(e),float(prop))
    base={}
    for row in c.execute(INDEX_SQL):
        r=dict(row); aid=r['appointment_id']; at=r['index_at']; end=r['scheduled_at']; parse(at); parse(end)
        if aid in base or r['is_synthetic']!=1 or (r['contact_ref'] is not None and not r['contact_ref'].startswith('SYNTH-')) or (r['sms_opt_in'] and not r['contact_ref']) or r['xai_synthetic']!=1 or r['predicted_at']>at or at>=end or set(effects[aid])!=set(ARMS) or not 0<=r['risk']<=1 or abs(r['risk']-r['explained_risk'])>1e-9: raise ValueError('Invalid pre-index source')
        payload=json.loads(r['payload_json'])
        if payload.get('synthetic_only') is not True: raise ValueError('Synthetic XAI only')
        factors=tuple((v['feature'],float(v['log_odds'])) for v in payload['top_increasing'][:3])
        base[aid]=Context(aid,r['patient_id'],'index_shadow',at,end,float(r['risk']),factors,tuple((arm,*effects[aid][arm]) for arm in ARMS),bool(r['sms_opt_in']),withdrawals.get(r['patient_id']),bool(r['support_consent']),bool(r['transport_difficulty'] or r['accessibility_need']),bool(r['timing_conflict']))
    if len(base)!=c.execute("SELECT count(*) FROM sms_candidates WHERE run_id='SMS-060'").fetchone()[0]: raise ValueError('Incomplete index coverage')
    barriers=defaultdict(list)
    for sid,b in c.execute("SELECT b.session_id,b.barrier FROM chat_barriers b JOIN chat_sessions s USING(session_id) WHERE s.run_id='CHAT-070' ORDER BY b.session_id,b.barrier"): barriers[sid].append(b)
    follow=[]
    for r in c.execute(CHAT_SQL):
        x=base[r['appointment_id']]
        if not x.at<=r['at']<x.expires_at or r['next_state']=='awaiting_detail': raise ValueError('Invalid terminal chat time')
        follow.append(replace(x,stage='chat_followup',at=r['at'],session_id=r['session_id'],chat_state=r['next_state'],chat_intent=r['intent'],first_intent=r['first_intent'],chat_barriers=tuple(sorted(set(barriers[r['session_id']]))),chat_opt_out=bool(r['opt_out'])))
    if len(follow)!=c.execute("SELECT count(*) FROM chat_sessions WHERE run_id='CHAT-070'").fetchone()[0]: raise ValueError('Incomplete chat coverage')
    return sorted([*base.values(),*follow],key=lambda x:(x.at,x.stage,x.appointment_id))

def consent_at(x,at): return x.opt_in and not (x.withdrawal_at is not None and x.withdrawal_at<=at)
def risk_agent(x,p): return {'risk':x.risk,'above_threshold':x.risk>=p['risk_threshold']}
def explanation_agent(x): return {'top_increasing_associations':[{'feature':f,'log_odds':v} for f,v in x.xai],'notice':'Model associations, not causes or confirmed needs'}
def causal_agent(x,p): return {a:{'forest_cate':e,'propensity':pr,'eligible_effect':bool(e<=-p['minimum_effect_reduction'] and pr>=p['minimum_propensity'])} for a,e,pr in x.effects}
def context_agent(x): return {'contact_consent':consent_at(x,x.at),'survey_support_consent':x.support_consent,'survey_transport_or_accessibility':x.survey_transport,'survey_timing':x.survey_timing,'chat_state':x.chat_state,'chat_intent':x.chat_intent,'first_intent':x.first_intent,'chat_barriers':list(x.chat_barriers),'chat_opt_out':x.chat_opt_out}
def planner(x,p,risk,causal,context):
    if x.chat_state=='emergency_guidance': return Plan('urgent_review','Existing chatbot urgent flag; no automated medical assessment')
    if x.chat_state=='clinical_review': return Plan('clinical_review','Existing chatbot clinical-language flag')
    if not context['contact_consent'] or x.chat_opt_out or x.chat_state in {'opted_out','suppressed'}: return Plan('suppressed','Conservative communication consent gate')
    if x.stage=='chat_followup':
        if x.chat_state=='confirmed': return Plan('no_action','Confirmation already recorded; no duplicate reminder')
        if x.chat_state!='staff_review': return Plan('staff_review','Unresolved chat state; manual review only')
        b=set(x.chat_barriers); transport=bool(b&{'transport','accessibility'}); scheduling=bool(b&{'work','caring'}) or 'change_request' in (x.chat_intent,x.first_intent)
        if transport and (scheduling or b-{'transport','accessibility'}): return Plan('multi_support_review','Multiple explicit needs; staff coordination required')
        if transport: return Plan('transport_review','Patient-reported transport or accessibility need',causal['transport_offer']['forest_cate'])
        if scheduling and not b-{'work','caring'}: return Plan('schedule_review','Patient-reported timing or change request',causal['scheduling_offer']['forest_cate'])
        return Plan('staff_review','Other or ambiguous request; staff review required')
    if not risk['above_threshold']: return Plan('no_action','Below experimental predictive threshold')
    eligible=[]; mapping={'reminder_offer':'sms_reminder_review','transport_offer':'transport_review','scheduling_offer':'schedule_review'}
    for a,d in causal.items():
        supported=a=='reminder_offer' or (x.support_consent and ((a=='transport_offer' and x.survey_transport) or (a=='scheduling_offer' and x.survey_timing)))
        if supported and d['eligible_effect']: eligible.append((d['forest_cate'],a))
    if not eligible: return Plan('no_action','No supported intervention above experimental benefit and overlap gates')
    e,a=min(eligible); return Plan(mapping[a],'Shadow recommendation based on estimated benefit and observed eligibility',e)
def orchestrate(x,p):
    r=risk_agent(x,p); ex=explanation_agent(x); ce=causal_agent(x,p); co=context_agent(x); plan=planner(x,p,r,ce,co)
    return plan,[('risk',r),('explanation',ex),('causal',ce),('context_consent',co),('planner',{'action':plan.action,'reason':plan.reason,'effect':plan.effect,'execution':False})]
def plan_id(x): return 'AG-'+('I-' if x.stage=='index_shadow' else 'C-')+x.appointment_id
def record_plan(c,x,p):
    plan,traces=orchestrate(x,p); pid=plan_id(x)
    evidence={'source_model':'M-PRED-030','source_explanation':'XAI-040','source_causal':'CAUSAL-050','source_chat':x.session_id,'synthetic_only':True,'execution_allowed':False}
    c.execute('INSERT INTO agent_plans VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)',(pid,RUN_ID,x.appointment_id,x.stage,x.session_id,x.at,x.expires_at,plan.action,plan.reason,x.risk,plan.effect,json.dumps(evidence),PROPOSER))
    for i,(name,data) in enumerate(traces,1): c.execute('INSERT INTO agent_traces VALUES(?,?,?,?)',(pid,i,name,json.dumps(data,sort_keys=True)))
    c.execute('INSERT INTO agent_events(plan_id,at,actor,event,detail) VALUES(?,?,?,?,?)',(pid,x.at,PROPOSER,'plan_recorded',plan.action)); return plan
def record_review(c,x,at,decision,reason,reviewer=REVIEWER):
    authorize(c,reviewer,{'admin','reviewer'}); parse(at)
    if reviewer==PROPOSER or at<x.at: raise ValueError('Independent chronological review required')
    if at>=x.expires_at or not consent_at(x,at): decision='blocked'; reason='Expiry or consent recheck blocked simulated review'
    c.execute('INSERT INTO agent_reviews VALUES(?,?,?,?,?)',(plan_id(x),reviewer,at,decision,reason))
    c.execute('INSERT INTO agent_events(plan_id,at,actor,event,detail) VALUES(?,?,?,?,?)',(plan_id(x),at,reviewer,'review_recorded',decision)); return decision
def replay(c,contexts,p):
    c.execute('INSERT INTO agent_runs VALUES(?,?,?,?,1)',(RUN_ID,VERSION,'CHAT-070',json.dumps(p,sort_keys=True)))
    queue=[]
    for x in contexts: heapq.heappush(queue,(x.at,0,plan_id(x),x))
    while queue:
        at,step,pid,x=heapq.heappop(queue)
        if step==0:
            plan=record_plan(c,x,p)
            if plan.action in REVIEWABLE and uniform(p['seed'],pid,'review')<p['simulated_approval_probability']+p['simulated_rejection_probability']:
                when=iso(parse(at)+timedelta(minutes=p['review_delay_minutes'])); heapq.heappush(queue,(when,1,pid,x))
        else:
            u=uniform(p['seed'],pid,'review'); decision='approved_simulated' if u<p['simulated_approval_probability'] else 'rejected_simulated'
            record_review(c,x,at,decision,'Deterministic synthetic reviewer fixture; no actual staff approval')
def workflow_graph():
    g=nx.DiGraph(); g.add_edges_from([('Phase 3 risk','Planner'),('Phase 4 explanation','Planner'),('Phase 5 effects','Planner'),('Phase 6 consent','Context gate'),('Phase 7 dialogue','Context gate'),('Context gate','Planner'),('Planner','No action / suppressed'),('Planner','Safety flag / pending'),('Planner','Review queue'),('Review queue','Independent simulated review'),('Independent simulated review','Consent / expiry recheck'),('Consent / expiry recheck','Review ledger only'),('No action / suppressed','Review ledger only'),('Safety flag / pending','Review ledger only')]); return g
def report(c): return {n:pd.read_sql_query(f'SELECT * FROM agent_{n} ORDER BY '+order,c) for n,order in [('plans','at,stage,appointment_id'),('traces','plan_id,step'),('reviews','at,plan_id'),('events','event_id')]}
def validate(c,f,contexts,p):
    plans=f['plans']; traces=f['traces']; reviews=f['reviews']; events=f['events']; info=integrity(c); expected={plan_id(x):x for x in contexts}; actual=plans.set_index('plan_id'); counts=traces.groupby('plan_id').step.agg(list)
    coverage=set(actual.index)==set(expected) and actual.index.is_unique
    match=coverage and all(actual.loc[pid,'action']==orchestrate(x,p)[0].action for pid,x in expected.items()); approved=reviews.loc[reviews.decision.eq('approved_simulated')]
    return {'db_integrity':info['integrity_check']=='ok','foreign_keys':not info['foreign_key_violations'],'coverage':bool(coverage),'unique_stage':not plans.duplicated(['appointment_id','stage']).any(),'deterministic_policy':bool(match),'five_agent_steps':len(counts)==len(plans) and all(v==[1,2,3,4,5] for v in counts),'known_actions':set(plans.action)<=ACTIONS,'no_repeat_reminder':not ((plans.stage=='chat_followup')&(plans.action=='sms_reminder_review')).any(),'reviewable_only':set(reviews.plan_id)<=set(plans.loc[plans.action.isin(REVIEWABLE),'plan_id']),'independent_review':bool(reviews.reviewer_id.ne(PROPOSER).all()),'approved_consent_and_time':all(consent_at(expected[r.plan_id],r.at) and expected[r.plan_id].at<=r.at<expected[r.plan_id].expires_at for r in approved.itertuples()),'safety_pending':not set(plans.loc[plans.action.isin({'urgent_review','clinical_review'}),'plan_id'])&set(reviews.plan_id),'no_execution':all(json.loads(v)['execution_allowed'] is False for v in plans.evidence_json),'event_count':len(events)==len(plans)+len(reviews),'event_chronology':bool(events['at'].is_monotonic_increasing),'source_attribution':all(json.loads(v)['source_model']=='M-PRED-030' for v in plans.evidence_json)}
def run(root=ROOT):
    root=Path(root); p=load_policy(root); src=root/'database/carepath_ai_phase7.db'; dest=root/'database/carepath_ai_phase8.db'; tmp=dest.with_suffix('.tmp'); out=root/'reports/phase8'; out.mkdir(parents=True,exist_ok=True); fingerprint=sha(src)
    with closing(sqlite3.connect(src.resolve().as_uri()+'?mode=ro',uri=True)) as c:
        c.row_factory=sqlite3.Row; c.set_authorizer(source_authorizer); contexts=source_contexts(c)
    try:
        if tmp.exists(): tmp.unlink()
        shutil.copyfile(src,tmp)
        with connect(tmp) as c:
            c.executescript((root/'carepath/phase8_schema.sql').read_text()); c.execute('BEGIN IMMEDIATE'); replay(c,contexts,p); f=report(c); checks=validate(c,f,contexts,p); db_info=integrity(c)
        checks['phase7_unchanged']=sha(src)==fingerprint
        if not all(checks.values()): raise ValueError(checks)
        os.replace(tmp,dest)
    finally:
        if tmp.exists(): tmp.unlink()
    for name,frame in f.items(): frame.to_csv(out/(name+'.csv'),index=False)
    plans=f['plans']; reviews=f['reviews']; ordinary=plans.action.isin(REVIEWABLE)
    summary={'version':VERSION,'notice':NOTICE,'policy':p,'source_sha256':fingerprint,'database':db_info,'plans':len(plans),'stages':plans.stage.value_counts().to_dict(),'actions':plans.groupby('stage').action.value_counts().unstack(fill_value=0).to_dict(orient='index'),'ordinary_reviewable':int(ordinary.sum()),'reviews':reviews.decision.value_counts().to_dict(),'ordinary_pending':int(ordinary.sum()-len(reviews)),'traces':len(f['traces']),'events':len(f['events']),'executed_actions':0,'validation':{k:bool(v) for k,v in checks.items()}}
    (out/'summary.json').write_text(json.dumps(summary,indent=2)); (out/'validation.json').write_text(json.dumps(summary['validation'],indent=2)); return summary
