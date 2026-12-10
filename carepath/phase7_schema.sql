CREATE TABLE chat_runs(run_id TEXT PRIMARY KEY, version TEXT NOT NULL, source_run_id TEXT NOT NULL REFERENCES sms_runs(run_id), policy_json TEXT NOT NULL CHECK(json_valid(policy_json)), synthetic_only INTEGER NOT NULL CHECK(synthetic_only=1));
CREATE TABLE chat_sessions(session_id TEXT PRIMARY KEY, run_id TEXT NOT NULL REFERENCES chat_runs(run_id), job_id TEXT NOT NULL REFERENCES sms_replies(job_id), started_at TEXT NOT NULL, UNIQUE(run_id,job_id));
CREATE TABLE chat_turns(session_id TEXT NOT NULL REFERENCES chat_sessions(session_id), turn_no INTEGER NOT NULL CHECK(turn_no BETWEEN 1 AND 3), at TEXT NOT NULL, synthetic_text TEXT NOT NULL CHECK(length(synthetic_text) BETWEEN 1 AND 500), intent TEXT NOT NULL CHECK(intent IN ('confirm','change_request','help_request','opt_out','barrier','emergency','clinical','human','ambiguous','skip')), opt_out INTEGER NOT NULL CHECK(opt_out IN (0,1)), rule_id TEXT NOT NULL, response TEXT NOT NULL, next_state TEXT NOT NULL CHECK(next_state IN ('awaiting_detail','confirmed','staff_review','opted_out','emergency_guidance','clinical_review','suppressed')), PRIMARY KEY(session_id,turn_no));
CREATE TABLE chat_barriers(session_id TEXT NOT NULL, turn_no INTEGER NOT NULL, barrier TEXT NOT NULL CHECK(barrier IN ('transport','work','caring','accessibility','language','cost','digital','anxiety','other')), PRIMARY KEY(session_id,turn_no,barrier), FOREIGN KEY(session_id,turn_no) REFERENCES chat_turns(session_id,turn_no));
CREATE TABLE chat_handoffs(session_id TEXT PRIMARY KEY REFERENCES chat_sessions(session_id), turn_no INTEGER NOT NULL, at TEXT NOT NULL, reason TEXT NOT NULL, priority TEXT NOT NULL CHECK(priority IN ('routine','clinical_review','urgent_flag')), state TEXT NOT NULL CHECK(state='simulated_pending'), FOREIGN KEY(session_id,turn_no) REFERENCES chat_turns(session_id,turn_no));
CREATE TABLE chat_opt_outs(session_id TEXT PRIMARY KEY REFERENCES chat_sessions(session_id), turn_no INTEGER NOT NULL, patient_id TEXT NOT NULL REFERENCES patients(patient_id), at TEXT NOT NULL, FOREIGN KEY(session_id,turn_no) REFERENCES chat_turns(session_id,turn_no));
CREATE INDEX chat_opt_out_patient ON chat_opt_outs(patient_id,at);
CREATE TABLE chat_events(event_id INTEGER PRIMARY KEY, session_id TEXT NOT NULL REFERENCES chat_sessions(session_id), turn_no INTEGER NOT NULL, at TEXT NOT NULL, event TEXT NOT NULL CHECK(event IN ('turn_recorded','handoff_queued','opt_out_recorded','barrier_recorded')), detail TEXT NOT NULL, FOREIGN KEY(session_id,turn_no) REFERENCES chat_turns(session_id,turn_no));
CREATE TRIGGER chat_session_guard BEFORE INSERT ON chat_sessions BEGIN
 SELECT CASE WHEN NOT EXISTS(SELECT 1 FROM sms_replies r JOIN sms_jobs j USING(job_id) JOIN appointments a USING(appointment_id) JOIN patients p USING(patient_id) JOIN chat_runs cr ON cr.run_id=NEW.run_id WHERE r.job_id=NEW.job_id AND j.run_id=cr.source_run_id AND j.state='delivered' AND p.is_synthetic=1 AND p.contact_ref LIKE 'SYNTH-%' AND NEW.started_at=r.at AND r.at<j.expires_at) THEN RAISE(ABORT,'Invalid synthetic session') END;
END;
CREATE TRIGGER chat_turn_guard BEFORE INSERT ON chat_turns BEGIN
 SELECT CASE WHEN NEW.turn_no!=(SELECT count(*)+1 FROM chat_turns WHERE session_id=NEW.session_id) OR NOT EXISTS(SELECT 1 FROM chat_sessions s JOIN sms_jobs j USING(job_id) WHERE s.session_id=NEW.session_id AND NEW.at>=s.started_at AND NEW.at<j.expires_at) THEN RAISE(ABORT,'Invalid turn sequence or time') END;
 SELECT CASE WHEN NEW.turn_no>1 AND NOT EXISTS(SELECT 1 FROM chat_turns WHERE session_id=NEW.session_id AND turn_no=NEW.turn_no-1 AND next_state='awaiting_detail' AND at<NEW.at) THEN RAISE(ABORT,'Session not open') END;
 SELECT CASE WHEN NEW.turn_no=3 AND NEW.next_state='awaiting_detail' THEN RAISE(ABORT,'Turn cap') END;
END;
CREATE TRIGGER chat_handoff_guard BEFORE INSERT ON chat_handoffs BEGIN
 SELECT CASE WHEN NOT EXISTS(SELECT 1 FROM chat_turns t WHERE t.session_id=NEW.session_id AND t.turn_no=NEW.turn_no AND t.at=NEW.at AND ((t.next_state='staff_review' AND NEW.priority='routine') OR (t.next_state='clinical_review' AND NEW.priority='clinical_review') OR (t.next_state='emergency_guidance' AND NEW.priority='urgent_flag'))) THEN RAISE(ABORT,'Handoff not authorised by turn') END;
END;
CREATE TRIGGER chat_optout_guard BEFORE INSERT ON chat_opt_outs BEGIN
 SELECT CASE WHEN NOT EXISTS(SELECT 1 FROM chat_turns t JOIN chat_sessions s USING(session_id) JOIN sms_jobs j USING(job_id) JOIN appointments a USING(appointment_id) WHERE t.session_id=NEW.session_id AND t.turn_no=NEW.turn_no AND t.opt_out=1 AND t.at=NEW.at AND a.patient_id=NEW.patient_id) THEN RAISE(ABORT,'Opt-out evidence required') END;
END;
CREATE TRIGGER chat_runs_no_update BEFORE UPDATE ON chat_runs BEGIN SELECT RAISE(ABORT,'Immutable synthetic chat record'); END;
CREATE TRIGGER chat_runs_no_delete BEFORE DELETE ON chat_runs BEGIN SELECT RAISE(ABORT,'Immutable synthetic chat record'); END;
CREATE TRIGGER chat_sessions_no_update BEFORE UPDATE ON chat_sessions BEGIN SELECT RAISE(ABORT,'Immutable synthetic chat record'); END;
CREATE TRIGGER chat_sessions_no_delete BEFORE DELETE ON chat_sessions BEGIN SELECT RAISE(ABORT,'Immutable synthetic chat record'); END;
CREATE TRIGGER chat_turns_no_update BEFORE UPDATE ON chat_turns BEGIN SELECT RAISE(ABORT,'Immutable synthetic chat record'); END;
CREATE TRIGGER chat_turns_no_delete BEFORE DELETE ON chat_turns BEGIN SELECT RAISE(ABORT,'Immutable synthetic chat record'); END;
CREATE TRIGGER chat_barriers_no_update BEFORE UPDATE ON chat_barriers BEGIN SELECT RAISE(ABORT,'Immutable synthetic chat record'); END;
CREATE TRIGGER chat_barriers_no_delete BEFORE DELETE ON chat_barriers BEGIN SELECT RAISE(ABORT,'Immutable synthetic chat record'); END;
CREATE TRIGGER chat_handoffs_no_update BEFORE UPDATE ON chat_handoffs BEGIN SELECT RAISE(ABORT,'Immutable synthetic chat record'); END;
CREATE TRIGGER chat_handoffs_no_delete BEFORE DELETE ON chat_handoffs BEGIN SELECT RAISE(ABORT,'Immutable synthetic chat record'); END;
CREATE TRIGGER chat_opt_outs_no_update BEFORE UPDATE ON chat_opt_outs BEGIN SELECT RAISE(ABORT,'Immutable synthetic chat record'); END;
CREATE TRIGGER chat_opt_outs_no_delete BEFORE DELETE ON chat_opt_outs BEGIN SELECT RAISE(ABORT,'Immutable synthetic chat record'); END;
CREATE TRIGGER chat_events_no_update BEFORE UPDATE ON chat_events BEGIN SELECT RAISE(ABORT,'Immutable synthetic chat record'); END;
CREATE TRIGGER chat_events_no_delete BEFORE DELETE ON chat_events BEGIN SELECT RAISE(ABORT,'Immutable synthetic chat record'); END;
