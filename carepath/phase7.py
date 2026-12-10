"""Synthetic, offline appointment chatbot. Not clinical triage or a live messaging service."""
from pathlib import Path
from datetime import timedelta
from dataclasses import dataclass
import json, re, shutil, os, unicodedata
import pandas as pd
import networkx as nx
from .foundation import connect, integrity
from .phase6 import sha, parse, iso, uniform

ROOT = Path(__file__).resolve().parents[1]
VERSION = '0.7.0'
RUN_ID = 'CHAT-070'
SOURCE_RUN = 'SMS-060'
NOTICE = 'Offline synthetic text replay only. No real patients, SMS, clinical assessment or appointment changes.'
SQL = '''SELECT r.job_id,r.at,r.intent,j.expires_at,a.patient_id,p.is_synthetic,p.contact_ref
 FROM sms_replies r JOIN sms_jobs j USING(job_id) JOIN appointments a USING(appointment_id)
 JOIN patients p USING(patient_id) WHERE j.run_id=? AND j.state='delivered' ORDER BY r.at,r.job_id'''
INTENTS = ('confirm','change_request','help_request','opt_out','barrier','emergency','clinical','human','ambiguous','skip')
BARRIERS = {
 'transport': r'\b(?:no (?:car|lift|transport)|cannot (?:get there|travel|afford (?:the )?(?:bus|taxi))|(?:need|require) (?:a )?(?:lift|transport)|bus (?:is cancelled|was cancelled|does not run)|transport (?:problem|difficulty|barrier)|no way to get there)\b',
 'work': r'\b(?:working (?:that day|at that time)|work (?:shift|clash|commitment)|cannot (?:get time off|leave work)|on shift)\b',
 'caring': r'\b(?:no childcare|childcare (?:problem|clash)|caring for|carer unavailable|look after my (?:child|children|parent))\b',
 'accessibility': r'\b(?:need (?:wheelchair access|step-free access|accessible transport)|cannot (?:walk far|manage stairs)|mobility (?:issue|problem))\b',
 'language': r'\b(?:need (?:an? )?(?:interpreter|translator)|language barrier|cannot understand english)\b',
 'cost': r'\b(?:cannot afford|too expensive|no money for|travel cost)\b',
 'digital': r'\b(?:no internet|no smartphone|cannot use (?:the )?(?:app|website)|digital access problem)\b',
 'other': r'^other[.!?]?$',
 'anxiety': r'\b(?:anxious about (?:the )?appointment|worried about attending|afraid to attend)\b',
}
URGENT = r'\b(?:chest pain|cannot breathe|difficulty breathing|severe bleeding|unconscious|stroke symptoms|suicid\w*|kill myself|end my life|overdose|heart attack|medical emergency)\b'
CLINICAL = r'\b(?:medication|medicine|dosage|dose|prescription|diagnos\w*|symptom\w*|fever|pain|dizzy|pregnan\w*|medical advice|treatment advice|test result\w*|blood pressure|insulin|rash|bleeding|vomit\w*|headache|feel sick|feel unwell|illness)\b'
OPT_OUT = r'\b(?:opt out|unsubscribe|stop (?:sending|texting|messaging|contacting)|no more (?:texts|messages|reminders)|do not (?:text|message|contact) me|withdraw (?:my )?consent)\b'
CHANGE = r'\b(?:change|reschedule|rearrange|rebook|cancel|different (?:time|date|day)|another (?:time|date|day)|cannot attend|cannot make it|cannot come|not able to attend|unable to attend)\b'
HELP = r'\b(?:help|assist\w*|support|struggling|difficulty|problem)\b'
HUMAN = r'\b(?:speak (?:to|with) (?:a |the )?(?:person|human|staff|receptionist)|talk (?:to|with) (?:a |the )?(?:person|human|staff|receptionist)|human (?:please|agent)|staff (?:please|review))\b'
CONFIRM = r'\b(?:confirm|i will attend|i can attend|i will be there|i can make it|see you then|i am coming)\b'
NEG_CONFIRM = r'\b(?:cannot confirm|do not confirm|not confirm|not sure|maybe|might|unsure|cannot attend|cannot make it|cannot come|not able to attend|unable to attend|will not attend)\b'
# Conservative lexical rules, not a clinically validated safety classifier.
def normalise(text):
    s=unicodedata.normalize('NFKC',text).casefold().replace('’',"'")
    for a,b in [("can't",'cannot'),("won't",'will not'),("don't",'do not'),("i'm",'i am'),("i'll",'i will'),("couldn't",'could not'),("isn't",'is not')]: s=s.replace(a,b)
    return ' '.join(s.split())

def match(pattern,text): return bool(re.search(pattern,text,re.I))

@dataclass(frozen=True)
class Classification:
    intent: str
    barriers: tuple
    opt_out: bool
    rule: str

def classify(text, awaiting=False):
    """Return a conservative intent and explicit, text-reported barriers. No inferred diagnosis."""
    s=normalise(text)
    plain=s.strip(' .!?')
    # Explicit stop phrases are not inferred from generic 'stop medication'. Negated opt-out is ambiguous.
    stop=(plain in {'stop','unsubscribe','opt out'} or match(r'^stop[.!?,;:]\s',s) or match(OPT_OUT,s)) and not match(r'\b(?:do not|not|never|did not) (?:want to )?(?:opt out|unsubscribe|stop (?:texting|sending|messaging))\b',s)
    # Use only explicitly matched positive phrases; do not interpret clinical or urgent text as barriers.
    barriers=tuple(k for k,p in BARRIERS.items() if match(p,s) or (awaiting and plain==k))
    if awaiting and plain in {'access','mobility'}: barriers=('accessibility',)
    negated_barrier=match(r'\b(?:no|not a|do not have a|without a) (?:transport|work|childcare|mobility|language|digital access) (?:problem|issue|barrier|difficulty)\b',s)
    if negated_barrier:
        barriers=()  # Abstain on negated reports instead of treating them as confirmed barriers.
    def result(i,r,b=barriers): return Classification(i,b,stop,r)
    if match(URGENT,s): return result('emergency','safety_emergency',())
    if stop: return result('opt_out','explicit_opt_out',())
    if match(CLINICAL,s): return result('clinical','clinical_out_of_scope',())
    if match(HUMAN,s): return result('human','human_requested')
    if match(r'\b(?:do not|not|never) (?:want to )?(?:change|cancel|reschedule|rebook|rearrange)\b',s): return result('ambiguous','negated_change',())
    if negated_barrier: return result('ambiguous','negated_barrier',())
    if match(r'\b(?:please confirm|can you confirm|could you confirm|confirm (?:the |my )?(?:time|date|booking details))\b',s): return result('ambiguous','confirmation_query',())
    if awaiting and plain in {'skip','prefer not to say','no details','no thanks','rather not say'}: return result('skip','detail_declined',())
    change=match(CHANGE,s) or match(r'\bwill not attend\b',s)
    confirm=match(CONFIRM,s) and not match(NEG_CONFIRM,s)
    help_=match(HELP,s)
    # Requests and barriers take precedence over confirmation; contradictory messages abstain.
    if confirm and (change or help_ or barriers): return result('ambiguous','mixed_intents')
    if change: return result('change_request','appointment_change')
    if barriers: return result('barrier','explicit_barrier')
    if help_: return result('help_request','support_requested')
    if confirm: return result('confirm','explicit_confirmation')
    return result('ambiguous','abstain_unknown',())

RESPONSES = {
 'awaiting_detail': 'SIMULATION: What is making it difficult to attend? You can say transport, work, caring, access, language, cost, or other, or reply SKIP. Please do not share medical or identifying details.',
 'confirmed': 'SIMULATION: Your confirmation has been recorded for this research session. No appointment record has been changed.',
 'staff_review': 'SIMULATION: Your request has been recorded for a simulated staff review. No booking, transport or appointment change has been made. Contact your healthcare provider directly for real assistance.',
 'opted_out': 'SIMULATION: Your opt-out has been recorded. This chat will stop. No real message has been sent.',
 'emergency_guidance': 'This research chatbot cannot assess emergencies or contact emergency services. If this is real and someone is in immediate danger, call 999 now. Do not wait for this chat or a staff review.',
 'clinical_review': 'This research chatbot cannot provide medical advice or assess symptoms. Contact your healthcare provider or NHS 111 for urgent medical advice. If there is immediate danger, call 999. No clinician has been contacted.',
 'suppressed': 'SIMULATION: Communication is suppressed because a consent withdrawal has been recorded. No message has been sent.'
}

def next_state(c, awaiting=False, turn_no=1, suppressed=False):
    if c.intent=='emergency': return 'emergency_guidance'
    if c.opt_out: return 'opted_out'
    if c.intent=='clinical': return 'clinical_review'
    if suppressed: return 'suppressed'
    if c.intent=='confirm' and not awaiting: return 'confirmed'
    if c.intent in {'human','skip','ambiguous','barrier'} or awaiting or turn_no>=3: return 'staff_review'
    return 'awaiting_detail'

# Synthetic paraphrases. Upstream intent is used only to create test text, never passed to classify().
INITIAL = {
 'confirm': ['I will attend.','I confirm I will attend.','I can make it.','I will be there.'],
 'change_request': ['Can I change my appointment?','I cannot attend at that time.','Please reschedule my appointment.','I need a different day.'],
 'help_request': ['I need help attending.','Can you assist me?','I need support with the appointment.','I am struggling to attend.'],
 'opt_out': ['STOP','Unsubscribe','Please stop texting me.','No more reminders please.']
}
DETAILS = ['I have no lift.','I am working that day.','I have no childcare.','I need wheelchair access.','I need an interpreter.','I cannot afford the bus.','I have no internet.','I am anxious about the appointment.','I have no car and cannot get time off.','SKIP','My circumstances have changed.']

def pick(seed,key,label,values): return values[min(int(uniform(seed,key,label)*len(values)),len(values)-1)]

def load_policy(root=ROOT):
    p=json.loads((Path(root)/'config/phase7_policy.json').read_text())
    expected={'mode':'offline_simulation','allow_external_calls':False,'allow_real_patient_data':False,'max_turns':3,'max_message_length':500,'classifier':'deterministic_rules_with_abstention','source_run_id':SOURCE_RUN}
    if any(p.get(k)!=v for k,v in expected.items()) or type(p.get('seed')) is not int or not 0<p.get('follow_up_minutes',0)<=60: raise ValueError('Invalid offline policy')
    return p

def source_rows(c):
    rows=[dict(r) for r in c.execute(SQL,(SOURCE_RUN,))]
    if len(rows)!=c.execute('SELECT count(*) FROM sms_replies r JOIN sms_jobs j USING(job_id) WHERE j.run_id=?',(SOURCE_RUN,)).fetchone()[0] or any(r['is_synthetic']!=1 or not (r['contact_ref'] or '').startswith('SYNTH-') for r in rows): raise ValueError('Synthetic delivered replies required')
    return rows

def open_session(c,row):
    sid='CHAT-'+row['job_id']; c.execute('INSERT INTO chat_sessions VALUES(?,?,?,?)',(sid,RUN_ID,row['job_id'],row['at'])); return sid

def withdrawn(c,sid,at):
    return bool(c.execute('''SELECT 1 FROM chat_sessions s JOIN sms_jobs j USING(job_id) JOIN appointments a USING(appointment_id)
    WHERE s.session_id=? AND (EXISTS(SELECT 1 FROM sms_consent_events w WHERE w.run_id=j.run_id AND w.patient_id=a.patient_id AND w.at<=?) OR EXISTS(SELECT 1 FROM chat_opt_outs w WHERE w.patient_id=a.patient_id AND w.at<=?))''',(sid,at,at)).fetchone())

def log(c,sid,n,at,event,detail): c.execute('INSERT INTO chat_events(session_id,turn_no,at,event,detail) VALUES(?,?,?,?,?)',(sid,n,at,event,detail))

def handle(c,sid,at,text):
    """Single synthetic turn, within caller transaction. Not an authenticated public endpoint."""
    parse(at)
    if not isinstance(text,str) or not text.strip() or len(text)>500: raise ValueError('Synthetic text must be 1-500 characters')
    row=c.execute('''SELECT s.*,j.expires_at,a.patient_id,p.is_synthetic,p.contact_ref FROM chat_sessions s JOIN sms_jobs j USING(job_id) JOIN appointments a USING(appointment_id) JOIN patients p USING(patient_id) WHERE s.session_id=?''',(sid,)).fetchone()
    if not row or row['is_synthetic']!=1 or not (row['contact_ref'] or '').startswith('SYNTH-') or not row['started_at']<=at<row['expires_at']: raise ValueError('Invalid synthetic session or time')
    prev=c.execute('SELECT * FROM chat_turns WHERE session_id=? ORDER BY turn_no DESC LIMIT 1',(sid,)).fetchone()
    if prev and (prev['next_state']!='awaiting_detail' or at<=prev['at'] or prev['turn_no']>=3): raise ValueError('Closed or out-of-order session')
    n=prev['turn_no']+1 if prev else 1
    cl=classify(text, bool(prev)); state=next_state(cl,bool(prev),n,withdrawn(c,sid,at))
    response=RESPONSES[state]
    if cl.opt_out and state!='opted_out': response+=' SIMULATION: Your opt-out has also been recorded.'
    # Prevent recording barriers after withdrawal except safety flags; no actual outgoing action.
    barriers=() if state=='suppressed' else cl.barriers
    c.execute('INSERT INTO chat_turns VALUES(?,?,?,?,?,?,?,?,?)',(sid,n,at,text,cl.intent,int(cl.opt_out),cl.rule,response,state))
    log(c,sid,n,at,'turn_recorded',state)
    for barrier in barriers:
        c.execute('INSERT INTO chat_barriers VALUES(?,?,?)',(sid,n,barrier)); log(c,sid,n,at,'barrier_recorded',barrier)
    if state in {'staff_review','clinical_review','emergency_guidance'}:
        priority={'staff_review':'routine','clinical_review':'clinical_review','emergency_guidance':'urgent_flag'}[state]
        c.execute('INSERT INTO chat_handoffs VALUES(?,?,?,?,?,?)',(sid,n,at,cl.intent,priority,'simulated_pending')); log(c,sid,n,at,'handoff_queued',priority)
    if cl.opt_out:
        c.execute('INSERT INTO chat_opt_outs VALUES(?,?,?,?)',(sid,n,row['patient_id'],at)); log(c,sid,n,at,'opt_out_recorded','Synthetic opt-out; Phase 6 history unchanged')
    return state

def simulate(c,p):
    c.execute('INSERT INTO chat_runs VALUES(?,?,?,?,1)',(RUN_ID,VERSION,SOURCE_RUN,json.dumps(p,sort_keys=True)))
    # Process all initial and follow-up turns chronologically, with deterministic tie-breaking.
    import heapq
    q=[]
    for row in source_rows(c): heapq.heappush(q,(row['at'],0,row['job_id'],row))
    while q:
        at,step,job,row=heapq.heappop(q)
        sid='CHAT-'+job
        if step==0:
            open_session(c,row); text=pick(p['seed'],job,'initial',INITIAL[row['intent']]); state=handle(c,sid,at,text)
            if state=='awaiting_detail':
                nxt=min(parse(at)+timedelta(minutes=p['follow_up_minutes']),parse(row['expires_at'])-timedelta(seconds=1))
                if nxt<=parse(at): raise ValueError('No follow-up window in source replay')
                heapq.heappush(q,(iso(nxt),1,job,row))
        else:
            text=pick(p['seed'],job,'detail',DETAILS); handle(c,sid,at,text)
    return len(source_rows(c))

def workflow_graph():
    g=nx.DiGraph(); g.add_edges_from([('Phase 6 reply','Synthetic text'),('Synthetic text','Safety and intent rules'),('Safety and intent rules','Emergency guidance'),('Safety and intent rules','Opt-out'),('Safety and intent rules','Clinical referral'),('Safety and intent rules','Consent check'),('Consent check','Suppressed'),('Consent check','Confirmation'),('Consent check','Ask for detail'),('Consent check','Staff review'),('Ask for detail','Safety and intent rules'),('Emergency guidance','Simulated handoff'),('Clinical referral','Simulated handoff'),('Staff review','Simulated handoff'),('Opt-out','Audit ledger'),('Suppressed','Audit ledger'),('Confirmation','Audit ledger'),('Simulated handoff','Audit ledger')]); return g

def report(c):
    return {name:pd.read_sql_query(f'SELECT * FROM chat_{name} ORDER BY '+order,c) for name,order in [('sessions','started_at,session_id'),('turns','at,session_id,turn_no'),('barriers','session_id,turn_no,barrier'),('handoffs','at,session_id'),('opt_outs','at,session_id'),('events','event_id')]}

def validate(c,frames):
    f=frames; t=f['turns']; s=f['sessions']; terminal=t.sort_values('turn_no').groupby('session_id').tail(1); info=integrity(c)
    expected=set(r['job_id'] for r in source_rows(c))
    return {'db_integrity':info['integrity_check']=='ok','foreign_keys':not info['foreign_key_violations'], 'source_coverage':set(s.job_id)==expected and s.job_id.is_unique,'terminal_coverage':len(terminal)==len(s) and not terminal.next_state.eq('awaiting_detail').any(),'turn_limit':bool(t.turn_no.between(1,3).all()),'sequence':all(g.sort_values('turn_no').turn_no.tolist()==list(range(1,len(g)+1)) for _,g in t.groupby('session_id')),'chronology':bool(f['events']['at'].is_monotonic_increasing),'handoff_consistency':set(f['handoffs'].session_id)==set(terminal.loc[terminal.next_state.isin(['staff_review','clinical_review','emergency_guidance']),'session_id']),'handoff_pending_only':bool(f['handoffs'].state.eq('simulated_pending').all()),'optout_consistency':set(f['opt_outs'].session_id)==set(t.loc[t.opt_out.eq(1),'session_id']),'barrier_vocabulary':set(f['barriers'].barrier)<=set(BARRIERS),'no_closed_followups':all(g.sort_values('turn_no').next_state.iloc[:-1].eq('awaiting_detail').all() for _,g in t.groupby('session_id')),'no_external_actions':bool(t.response.str.contains('SIMULATION:|research chatbot',regex=True).all()),'event_coverage':int(f['events'].event.eq('turn_recorded').sum())==len(t)}

def benchmark(root=ROOT):
    """Hand-labelled developer-authored challenge fixtures; not independent clinical validation."""
    cases=pd.read_csv(Path(root)/'config/phase7_challenge_cases.csv',keep_default_na=False)
    rows=[]
    for r in cases.itertuples(index=False):
        cl=classify(r.text,bool(r.awaiting)); predicted=next_state(cl,bool(r.awaiting),2 if r.awaiting else 1)
        rows.append(dict(case_id=r.case_id,text=r.text,awaiting=r.awaiting,expected_intent=r.expected_intent,predicted_intent=cl.intent,expected_barriers=r.expected_barriers,predicted_barriers='|'.join(sorted(cl.barriers)),expected_opt_out=int(r.expected_opt_out),predicted_opt_out=int(cl.opt_out),expected_state=r.expected_state,predicted_state=predicted))
    df=pd.DataFrame(rows)
    df['pass']=df.expected_intent.eq(df.predicted_intent)&df.expected_barriers.eq(df.predicted_barriers)&df.expected_opt_out.eq(df.predicted_opt_out)&df.expected_state.eq(df.predicted_state)
    return df

def run(root=ROOT):
    root=Path(root); p=load_policy(root); src=root/'database/carepath_ai_phase6.db'; dest=root/'database/carepath_ai_phase7.db'; tmp=dest.with_suffix('.tmp'); out=root/'reports/phase7'; out.mkdir(parents=True,exist_ok=True); fingerprint=sha(src)
    try:
        if tmp.exists(): tmp.unlink()
        shutil.copyfile(src,tmp)
        with connect(tmp) as c:
            c.executescript((root/'carepath/phase7_schema.sql').read_text()); c.execute('BEGIN IMMEDIATE'); simulate(c,p); f=report(c); checks=validate(c,f); db_info=integrity(c)
        checks['phase6_unchanged']=sha(src)==fingerprint
        if not all(checks.values()): raise ValueError(checks)
        os.replace(tmp,dest)
    finally:
        if tmp.exists(): tmp.unlink()
    for name,frame in f.items(): frame.to_csv(out/(name+'.csv'),index=False)
    challenge=benchmark(root); challenge.to_csv(out/'challenge_results.csv',index=False)
    terminal=f['turns'].sort_values('turn_no').groupby('session_id').tail(1)
    summary={'version':VERSION,'notice':NOTICE,'policy':p,'source_sha256':fingerprint,'database':db_info,'sessions':len(f['sessions']),'turns':len(f['turns']),'intents':f['turns'].intent.value_counts().to_dict(),'terminal_states':terminal.next_state.value_counts().to_dict(),'barriers':f['barriers'].barrier.value_counts().to_dict(),'handoffs':len(f['handoffs']),'opt_outs':len(f['opt_outs']),'events':len(f['events']),'challenge_passed':int(challenge['pass'].sum()),'challenge_total':len(challenge),'validation':{k:bool(v) for k,v in checks.items()}}
    (out/'summary.json').write_text(json.dumps(summary,indent=2)); (out/'validation.json').write_text(json.dumps(summary['validation'],indent=2)); return summary
