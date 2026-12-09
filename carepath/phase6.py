"""Offline historical SMS replay. No external gateway, real numbers or clinical actions.
Policy thresholds and simulated responses are experimental assumptions, not learned rules.
"""
from pathlib import Path
from datetime import datetime, timedelta, timezone
import hashlib, heapq, json, os, shutil
import pandas as pd
import networkx as nx
from .foundation import connect, authorize, integrity

ROOT=Path(__file__).resolve().parents[1]
VERSION='0.6.0'; RUN_ID='SMS-060'; MODEL_ID='M-PRED-030'; CAUSAL_ID='CAUSAL-050'
COORD='S-COORD'; REVIEWER='S-REVIEW'
NOTICE='Synthetic offline replay only; no messages sent or appointments modified.'
SQL='''SELECT r.appointment_id,a.patient_id,r.index_at,a.scheduled_at,p.sms_opt_in,p.contact_ref,p.is_synthetic,
 pr.no_show_probability AS predictive_risk,cf.forest_cate AS reminder_cate
 FROM research_appointments r JOIN appointments a USING(appointment_id) JOIN patients p USING(patient_id)
 JOIN predictions pr ON pr.appointment_id=r.appointment_id AND pr.model_id=?
 JOIN causal_counterfactuals cf ON cf.appointment_id=r.appointment_id AND cf.run_id=? AND cf.arm='reminder_offer'
 WHERE r.split='test' AND r.active_at_index=1 ORDER BY r.index_at,r.appointment_id'''

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(1048576),b''): h.update(block)
    return h.hexdigest()

def load_policy(root=ROOT):
    p=json.loads((Path(root)/'config/phase6_policy.json').read_text())
    if p['mode']!='offline_simulation' or p['allow_external_calls'] is not False or p['allow_real_patient_data'] is not False: raise ValueError('Offline synthetic mode required')
    if p['max_attempts']!=3 or not 0<p['risk_threshold']<=1 or not 0<=p['minimum_reminder_benefit']<=1 or not 0<p['reminder_hours_before']<48 or not 0<p['review_delay_minutes']<(48-p['reminder_hours_before'])*60 or p['retry_delay_minutes']<=0: raise ValueError('Invalid policy')
    if any(not 0<=v<=1 for k,v in p.items() if k.endswith('_probability')) or p['simulated_permanent_failure_probability']+p['simulated_transient_failure_probability']>1: raise ValueError('Invalid simulation probabilities')
    return p

def parse(s):
    d=datetime.fromisoformat(s.replace('Z','+00:00'))
    if d.utcoffset()!=timedelta(0): raise ValueError('UTC required')
    return d

def iso(d): return d.astimezone(timezone.utc).isoformat(timespec='seconds').replace('+00:00','Z')

def uniform(seed,*parts):
    return int.from_bytes(hashlib.sha256('|'.join(map(str,(seed,*parts))).encode()).digest()[:8],'big')/2**64

def candidate_reason(row,p):
    if row['is_synthetic']!=1: raise ValueError('Real patient data prohibited')
    if not row['sms_opt_in'] or not (row['contact_ref'] or '').startswith('SYNTH-'): return 'no_consent'
    if row['predictive_risk']<p['risk_threshold']: return 'below_risk'
    if row['reminder_cate']> -p['minimum_reminder_benefit']: return 'below_benefit'
    return 'propose'

def consent(c,job,at):
    return bool(c.execute('''SELECT 1 FROM sms_jobs j JOIN appointments a USING(appointment_id) JOIN patients p USING(patient_id)
     WHERE j.job_id=? AND p.sms_opt_in=1 AND p.is_synthetic=1 AND p.contact_ref LIKE 'SYNTH-%'
     AND NOT EXISTS(SELECT 1 FROM sms_consent_events e WHERE e.run_id=j.run_id AND e.patient_id=p.patient_id AND e.at<=?)''',(job,at)).fetchone())

def event(c,job,at,actor,kind,detail=''):
    c.execute('INSERT INTO sms_events(run_id,job_id,at,actor,event,detail) VALUES(?,?,?,?,?,?)',(RUN_ID,job,at,actor,kind,detail))

def transition(c,job,at,state,actor,detail=''):
    c.execute('UPDATE sms_jobs SET state=? WHERE job_id=?',(state,job)); event(c,job,at,actor,state,detail)

def propose(c,row,p):
    authorize(c,COORD,{'admin','reviewer','coordinator'})
    if candidate_reason(row,p)!='propose': raise ValueError('Ineligible proposal')
    job='SMS-'+row['appointment_id']; due=iso(parse(row['scheduled_at'])-timedelta(hours=p['reminder_hours_before']))
    # Generic text: no diagnosis, risk score, barriers, name, links or real contact details.
    body='SIMULATION: Appointment reminder for '+parse(row['scheduled_at']).strftime('%d %b %Y %H:%M UTC')+'. Reply CONFIRM, CHANGE, HELP or STOP.'
    c.execute('INSERT INTO sms_jobs VALUES(?,?,?,?,?,?,?,?,?)',(job,RUN_ID,row['appointment_id'],COORD,row['index_at'],due,row['scheduled_at'],body,'pending'))
    event(c,job,row['index_at'],COORD,'proposed','Synthetic reminder for review'); return job,due

def review(c,job,at,actor,decision,reason):
    authorize(c,actor,{'admin','reviewer'})
    row=c.execute('SELECT * FROM sms_jobs WHERE job_id=?',(job,)).fetchone()
    if not row or row['state']!='pending' or actor==row['proposed_by']: raise ValueError('Independent pending review required')
    if not row['proposed_at']<=at<row['expires_at']: raise ValueError('Review outside replay window')
    if decision not in ('approve','reject') or not reason.strip(): raise ValueError('Invalid review')
    if not consent(c,job,at): transition(c,job,at,'blocked_consent',actor,'Consent absent at review'); return False
    c.execute('INSERT INTO sms_decisions VALUES(?,?,?,?,?)',(job,actor,decision,at,reason))
    transition(c,job,at,'approved' if decision=='approve' else 'rejected',actor,reason)
    return decision=='approve'

def provider_result(job,n,p):
    u=uniform(p['seed'],job,'attempt',n)
    if u<p['simulated_permanent_failure_probability']: return 'permanent_failure'
    if u<p['simulated_permanent_failure_probability']+p['simulated_transient_failure_probability']: return 'transient_failure'
    return 'delivered'

def dispatch(c,job,at,p):
    """One atomic attempt within caller transaction; repeat terminal invocations are no-ops."""
    row=c.execute('SELECT * FROM sms_jobs WHERE job_id=?',(job,)).fetchone()
    if not row or row['state'] not in ('approved','retry_wait'): return 'noop',None
    if at<row['due_at']: return 'not_due',None
    if at>=row['expires_at']: transition(c,job,at,'expired','scheduler'); return 'expired',None
    prev=c.execute('SELECT attempt,at FROM sms_attempts WHERE job_id=? ORDER BY attempt DESC LIMIT 1',(job,)).fetchone()
    if prev and parse(at)<parse(prev['at'])+timedelta(minutes=p['retry_delay_minutes']): return 'not_due',None
    if not consent(c,job,at): transition(c,job,at,'blocked_consent','scheduler'); return 'blocked_consent',None
    n=prev['attempt']+1 if prev else 1; result=provider_result(job,n,p)
    c.execute('INSERT INTO sms_attempts VALUES(?,?,?,?,?)',(job,n,at,result,'OFFLINE_SIMULATOR'))
    event(c,job,at,'OFFLINE_SIMULATOR','attempt',f'{n}:{result}')
    if result=='delivered': transition(c,job,at,'delivered','scheduler'); return 'delivered',None
    if result=='permanent_failure' or n>=p['max_attempts']: transition(c,job,at,'failed','scheduler',result); return 'failed',None
    next_at=iso(parse(at)+timedelta(minutes=p['retry_delay_minutes']))
    transition(c,job,at,'retry_wait','scheduler'); return 'retry_wait',next_at

def withdraw(c,patient,at,source,job=None):
    c.execute('INSERT OR IGNORE INTO sms_consent_events(run_id,patient_id,at,source) VALUES(?,?,?,?)',(RUN_ID,patient,at,source))
    event(c,job,at,'synthetic_patient','consent_withdrawn',source)

def reply(c,job,at,intent):
    if intent not in ('confirm','change_request','help_request','opt_out'): raise ValueError('Unsupported reply')
    row=c.execute('SELECT a.patient_id,j.expires_at FROM sms_jobs j JOIN appointments a USING(appointment_id) WHERE job_id=?',(job,)).fetchone()
    if not row or at>=row['expires_at']: raise ValueError('Reply outside replay window')
    if c.execute('SELECT 1 FROM sms_replies WHERE job_id=?',(job,)).fetchone(): return False
    disposition={'confirm':'record_only','change_request':'staff_review','help_request':'staff_review','opt_out':'consent_withdrawn'}[intent]
    c.execute('INSERT INTO sms_replies VALUES(?,?,?,?)',(job,at,intent,disposition)); event(c,job,at,'synthetic_patient','reply',intent)
    if intent=='opt_out': withdraw(c,row['patient_id'],at,'reply_opt_out',job)
    return True

def workflow_graph():
    g=nx.DiGraph(); g.add_edges_from([('Risk and effect','Consent and eligibility'),('Consent and eligibility','Excluded'),('Consent and eligibility','Pending review'),('Pending review','Rejected'),('Pending review','Blocked'),('Pending review','Approved'),('Approved','Due-time check'),('Due-time check','Expired'),('Due-time check','Consent recheck'),('Consent recheck','Blocked'),('Consent recheck','Offline attempt'),('Offline attempt','Retry'),('Retry','Due-time check'),('Offline attempt','Failed'),('Offline attempt','Delivered'),('Delivered','Reply'),('Reply','Staff review'),('Reply','Opt-out'),('Reply','Record confirmation')]); return g

def simulate(c,p):
    rows=[dict(r) for r in c.execute(SQL,(MODEL_ID,CAUSAL_ID))]
    expected=c.execute("SELECT count(*) FROM research_appointments WHERE split='test' AND active_at_index=1").fetchone()[0]
    if len(rows)!=expected or len({r['appointment_id'] for r in rows})!=expected: raise ValueError('Incomplete or duplicate model coverage')
    c.execute('INSERT INTO sms_runs VALUES(?,?,?,1)',(RUN_ID,VERSION,json.dumps(p,sort_keys=True)))
    queue=[]; seq=0
    def enqueue(at,priority,kind,payload):
        nonlocal seq
        seq+=1; heapq.heappush(queue,(at,priority,seq,kind,payload))
    for row in rows: enqueue(row['index_at'],3,'candidate',row)
    while queue:
        at,_,__,kind,payload=heapq.heappop(queue)
        if kind=='candidate':
            r=payload; reason=candidate_reason(r,p)
            if reason=='propose' and c.execute('SELECT 1 FROM sms_consent_events WHERE run_id=? AND patient_id=? AND at<=?',(RUN_ID,r['patient_id'],at)).fetchone(): reason='no_consent'
            c.execute('INSERT INTO sms_candidates VALUES(?,?,?,?,?,?,?)',(RUN_ID,r['appointment_id'],at,r['scheduled_at'],r['predictive_risk'],r['reminder_cate'],reason))
            if reason!='propose': continue
            job,due=propose(c,r,p)
            enqueue(iso(parse(at)+timedelta(minutes=p['review_delay_minutes'])),2,'review',(job,due))
            if uniform(p['seed'],job,'withdraw')<p['simulated_withdrawal_probability']:
                # Withdrawal after proposal, before due time (midpoint).
                enqueue(iso(parse(at)+(parse(due)-parse(at))/2),0,'withdraw',(r['patient_id'],job))
        elif kind=='withdraw': withdraw(c,payload[0],at,'simulated_withdrawal',payload[1])
        elif kind=='review':
            job,due=payload; decision='reject' if uniform(p['seed'],job,'review')<p['simulated_review_rejection_probability'] else 'approve'
            if review(c,job,at,REVIEWER,decision,'Simulated independent reviewer decision'): enqueue(max(at,due),4,'dispatch',job)
        elif kind=='dispatch':
            job=payload; state,nxt=dispatch(c,job,at,p)
            if state=='retry_wait': enqueue(nxt,4,'dispatch',job)
            elif state=='delivered' and uniform(p['seed'],job,'reply')<p['simulated_reply_probability']:
                u=uniform(p['seed'],job,'intent'); intent='confirm' if u<.64 else 'change_request' if u<.82 else 'help_request' if u<.94 else 'opt_out'
                reply_at=iso(parse(at)+timedelta(minutes=30)); expires=c.execute('SELECT expires_at FROM sms_jobs WHERE job_id=?',(job,)).fetchone()[0]
                if reply_at<expires: enqueue(reply_at,1,'reply',(job,intent))
        elif kind=='reply': reply(c,payload[0],at,payload[1])
    return len(rows)

def report(c):
    q=lambda sql: pd.read_sql_query(sql,c)
    candidates=q('SELECT * FROM sms_candidates ORDER BY index_at,appointment_id')
    jobs=q('SELECT * FROM sms_jobs ORDER BY proposed_at,job_id')
    decisions=q('SELECT * FROM sms_decisions ORDER BY at,job_id')
    attempts=q('SELECT * FROM sms_attempts ORDER BY at,job_id,attempt')
    replies=q('SELECT * FROM sms_replies ORDER BY at,job_id')
    events=q('SELECT * FROM sms_events ORDER BY event_id')
    withdrawals=q('SELECT * FROM sms_consent_events ORDER BY at,event_id')
    return dict(candidates=candidates,jobs=jobs,decisions=decisions,attempts=attempts,replies=replies,events=events,withdrawals=withdrawals)

def validate(c,frames):
    f=frames; j=f['jobs']; a=f['attempts']; d=f['decisions']; r=f['replies']
    bad=c.execute('''SELECT count(*) FROM sms_attempts t JOIN sms_jobs j USING(job_id) JOIN sms_decisions d USING(job_id) JOIN appointments ap USING(appointment_id) JOIN patients p USING(patient_id) WHERE d.decision!='approve' OR d.at>t.at OR t.at<j.due_at OR t.at>=j.expires_at OR p.sms_opt_in!=1 OR EXISTS(SELECT 1 FROM sms_consent_events e WHERE e.run_id=j.run_id AND e.patient_id=p.patient_id AND e.at<=t.at)''').fetchone()[0]
    return {'db_integrity':integrity(c)['integrity_check']=='ok','foreign_keys':not integrity(c)['foreign_key_violations'],'candidate_coverage':len(f['candidates'])==c.execute("SELECT count(*) FROM research_appointments WHERE split='test' AND active_at_index=1").fetchone()[0], 'proposal_coverage':len(j)==int(f['candidates'].decision.eq('propose').sum()),'unique_jobs':j.appointment_id.is_unique,'independent_reviews':bool(d.merge(j[['job_id','proposed_by']],on='job_id').eval('reviewer_id != proposed_by').all()),'no_unauthorised_attempts':bad==0,'terminal_states':not j.state.isin(['pending','approved','retry_wait']).any(),'delivery_unique':not a[a.result.eq('delivered')].job_id.duplicated().any(),'delivery_consistency':set(j.loc[j.state.eq('delivered'),'job_id'])==set(a.loc[a.result.eq('delivered'),'job_id']),'attempt_cap':bool(a.attempt.le(3).all()),'replies_delivered':set(r.job_id)<=set(j.loc[j.state.eq('delivered'),'job_id']),'event_chronology':bool(f['events']['at'].is_monotonic_increasing),'no_live_provider':bool(a.provider.eq('OFFLINE_SIMULATOR').all()),'generic_messages':bool(j.body.str.startswith('SIMULATION:').all() and j.body.str.len().le(160).all())}

def run(root=ROOT):
    root=Path(root); p=load_policy(root); src=root/'database/carepath_ai_phase5.db'; dest=root/'database/carepath_ai_phase6.db'; tmp=dest.with_suffix('.tmp'); out=root/'reports/phase6'; out.mkdir(parents=True,exist_ok=True)
    fingerprint=sha(src)
    try:
        if tmp.exists(): tmp.unlink()
        shutil.copyfile(src,tmp)
        with connect(tmp) as c:
            c.executescript((root/'carepath/phase6_schema.sql').read_text()); c.execute('BEGIN IMMEDIATE'); simulate(c,p)
            f=report(c); checks=validate(c,f); db_info=integrity(c)
        checks['phase5_unchanged']=sha(src)==fingerprint
        if not all(checks.values()): raise ValueError(checks)
        os.replace(tmp,dest)
    finally:
        if tmp.exists(): tmp.unlink()
    for name,frame in f.items(): frame.to_csv(out/(name+'.csv'),index=False)
    summary={'version':VERSION,'notice':NOTICE,'policy':p,'source_sha256':fingerprint,'database':db_info,'candidates':len(f['candidates']),'selection':f['candidates'].decision.value_counts().to_dict(),'jobs':len(f['jobs']),'terminal_states':f['jobs'].state.value_counts().to_dict(),'reviews':f['decisions'].decision.value_counts().to_dict(),'attempts':len(f['attempts']),'attempt_results':f['attempts'].result.value_counts().to_dict(),'replies':f['replies'].intent.value_counts().to_dict(),'consent_events':len(f['withdrawals']),'validation':{k:bool(v) for k,v in checks.items()}}
    (out/'summary.json').write_text(json.dumps(summary,indent=2)); (out/'validation.json').write_text(json.dumps(summary['validation'],indent=2)); return summary
