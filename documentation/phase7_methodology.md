# Phase 7 - Intelligent Patient Chatbot
Version 0.7.0 | Synthetic offline research prototype

## Objective
Extend the Phase 6 simulated communication engine with an offline appointment-support chatbot. The prototype recognises attendance-related intent, extracts explicit self-reported barriers, asks a bounded follow-up question and records simulated staff handoffs. It is deliberately not an LLM, a clinical triage classifier or a live patient-facing system. No external services or real messages are used. It does not book, cancel, change or confirm a real appointment, arrange transport or contact staff or emergency services.

## Data and integration
The source is the approved Phase 6 SQLite snapshot, selected through a narrow query over delivered SMS jobs, their structured replies and synthetic identifiers. The upstream structured intent generates fictional paraphrases with a deterministic seeded selector. The classifier receives the generated text and whether it is a follow-up, not the upstream label, predictions, oracle, final attendance or treatment assignment. This replay is not an independent language model evaluation: the inputs were generated from simulated reply labels, and the selection rules are developer-authored. Follow-up barriers are fictional scenarios, not inferred from surveys or model attributions and not actual patient reports. No outcome-based evaluation is claimed.

The default policy (`config/phase7_policy.json`) fixes offline mode, a 500-character text limit, a maximum of three turns and a five-minute simulated follow-up. Actual replay sessions have at most two turns. Initial reply timestamps and a deterministic queue preserve historical order; follow-ups are before appointment expiry. The earlier database is copied and the new snapshot replaced only after checks succeed. Phase 6 rows and source hash are preserved. Rerunning rebuilds generated data; back up local work first.

## Intent and dialogue rules
Deterministic English-language rules normalise text and match explicit patterns. Emergency keywords receive immediate generic guidance (call 999 in a real emergency) rather than clinical assessment. Explicit opt-outs end ordinary conversation; urgent phrases co-occurring with opt-out record both generic guidance and opt-out. Medical-language requests are outside scope and directed to appropriate human care. Human requests, ambiguous or contradictory messages, or unrecognised text are queued for simulated staff review. Explicit confirmations are recorded without changing appointment status. Change/help requests may prompt one optional barrier detail; refusal still routes to staff review. Reported barriers are stored as multi-label evidence tied to the originating turn. Categories are transport, work, caring, accessibility, language, cost, digital access, anxiety and other. Lexical rules can miss negation, spelling variants, languages and symptoms. No diagnosis, treatment or safety assurance is provided.

The engine checks Phase 6 patient-level withdrawal and Phase 7 opt-outs before ordinary subsequent replies. New opt-outs remain in the Phase 7 ledger; Phase 6 is immutable. Phase 8 must unify communication policy across future dispatch and chatbot modules. The current chatbot is reactive and sends no proactive messages. `handle()` is an internal single-writer synthetic service, not an authenticated endpoint. No actual staff receive handoffs. The replay always supplies a scripted follow-up; production timeouts, authentication, conversation recovery, multilingual NLP and operational escalation are deferred. A real deployment must not rely on keyword safety flags for triage. Do not enter real patient data; local SQLite and reports are unencrypted.

## Relational data dictionary
Seven append-only tables extend the 32-table Phase 6 snapshot to 39 tables. Foreign keys, uniqueness, timestamp and sequence guards, state constraints, append-only triggers and service-level checks preserve the simulation. They are not a production security boundary.

| Table | Key fields and purpose |
| --- | --- |
| chat_runs | run_id, version, source_run_id, policy_json, synthetic_only |
| chat_sessions | session_id, run_id, job_id, started_at; one per source reply |
| chat_turns | session_id, turn_no, at, synthetic_text, intent, opt_out, rule_id, response, next_state |
| chat_barriers | session_id, turn_no, barrier; multiple categories possible per turn |
| chat_handoffs | session_id, turn_no, at, reason, priority, state; simulated_pending only |
| chat_opt_outs | session_id, turn_no, patient_id, at; patient-level suppression evidence |
| chat_events | event_id, session_id, turn_no, at, event, detail; chronological append-only audit |

## Validation and reproducibility
`notebooks/Phase_07_Intelligent_Chatbot.ipynb` runs against the Phase 6 snapshot, creates the Phase 7 SQLite snapshot, exports conversation, barrier, handoff, opt-out and event tables, and generates all visualisations in Python with NetworkX and Matplotlib. A separate fixed developer-authored challenge set (`config/phase7_challenge_cases.csv`) includes 58 synthetic cases covering explicit intent, ambiguity, negation, multi-label extraction, medical-language safeguards and opt-out. It is a functional specification suite, not a blinded test set, measured clinical safety rate or evidence of generalisation; rules were adjusted during development. Regression tests additionally cover source data integrity, event chronology, replay reproducibility, schema guards, immutability and response safety boundaries. `reports/phase7/` contains output CSVs, summary, validation, regression log and challenge results.

Observed replay: 415 conversations, 527 turns, 287 recorded confirmations, 112 simulated pending handoffs and 16 opt-outs. These counts do not measure real patient engagement or clinical benefit. No emergency or medical-language requests naturally occur in the Phase 6 reply generator; those pathways are evaluated separately in synthetic fixtures. Earlier model performance and causal estimates remain unchanged. Production requires independent clinical safety testing, governance, accessibility review, privacy controls, consent integration, real staff workflow and authorised providers.
