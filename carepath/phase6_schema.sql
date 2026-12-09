CREATE TABLE sms_runs(run_id TEXT PRIMARY KEY, version TEXT NOT NULL, policy_json TEXT NOT NULL CHECK(json_valid(policy_json)), synthetic_only INTEGER NOT NULL CHECK(synthetic_only=1));
CREATE TABLE sms_candidates(run_id TEXT NOT NULL REFERENCES sms_runs(run_id), appointment_id TEXT NOT NULL REFERENCES research_appointments(appointment_id), index_at TEXT NOT NULL, scheduled_at TEXT NOT NULL, predictive_risk REAL NOT NULL CHECK(predictive_risk BETWEEN 0 AND 1), reminder_cate REAL NOT NULL, decision TEXT NOT NULL CHECK(decision IN ('propose','no_consent','below_risk','below_benefit')), PRIMARY KEY(run_id,appointment_id));
CREATE TABLE sms_jobs(job_id TEXT PRIMARY KEY, run_id TEXT NOT NULL, appointment_id TEXT NOT NULL, proposed_by TEXT NOT NULL REFERENCES staff(staff_id), proposed_at TEXT NOT NULL, due_at TEXT NOT NULL, expires_at TEXT NOT NULL, body TEXT NOT NULL CHECK(length(body)<=160), state TEXT NOT NULL CHECK(state IN ('pending','approved','rejected','retry_wait','delivered','failed','blocked_consent','expired')), UNIQUE(run_id,appointment_id), FOREIGN KEY(run_id,appointment_id) REFERENCES sms_candidates(run_id,appointment_id), CHECK(proposed_at<due_at AND due_at<expires_at));
CREATE TABLE sms_decisions(job_id TEXT PRIMARY KEY REFERENCES sms_jobs(job_id), reviewer_id TEXT NOT NULL REFERENCES staff(staff_id), decision TEXT NOT NULL CHECK(decision IN ('approve','reject')), at TEXT NOT NULL, reason TEXT NOT NULL CHECK(length(reason)>0));
CREATE TABLE sms_attempts(job_id TEXT NOT NULL REFERENCES sms_jobs(job_id), attempt INTEGER NOT NULL CHECK(attempt BETWEEN 1 AND 3), at TEXT NOT NULL, result TEXT NOT NULL CHECK(result IN ('delivered','transient_failure','permanent_failure')), provider TEXT NOT NULL CHECK(provider='OFFLINE_SIMULATOR'), PRIMARY KEY(job_id,attempt));
CREATE TABLE sms_replies(job_id TEXT PRIMARY KEY REFERENCES sms_jobs(job_id), at TEXT NOT NULL, intent TEXT NOT NULL CHECK(intent IN ('confirm','change_request','help_request','opt_out')), disposition TEXT NOT NULL CHECK(disposition IN ('record_only','staff_review','consent_withdrawn')));
CREATE TABLE sms_consent_events(event_id INTEGER PRIMARY KEY, run_id TEXT NOT NULL REFERENCES sms_runs(run_id), patient_id TEXT NOT NULL REFERENCES patients(patient_id), at TEXT NOT NULL, source TEXT NOT NULL CHECK(source IN ('simulated_withdrawal','reply_opt_out')), UNIQUE(run_id,patient_id,at,source));
CREATE INDEX sms_consent_lookup ON sms_consent_events(run_id,patient_id,at);
CREATE TABLE sms_events(event_id INTEGER PRIMARY KEY, run_id TEXT NOT NULL REFERENCES sms_runs(run_id), job_id TEXT REFERENCES sms_jobs(job_id), at TEXT NOT NULL, actor TEXT NOT NULL, event TEXT NOT NULL, detail TEXT NOT NULL);
CREATE TRIGGER sms_decision_guard BEFORE INSERT ON sms_decisions BEGIN
 SELECT CASE WHEN NOT EXISTS(SELECT 1 FROM sms_jobs j JOIN staff s ON s.staff_id=NEW.reviewer_id WHERE j.job_id=NEW.job_id AND j.state='pending' AND j.proposed_by!=NEW.reviewer_id AND s.active=1 AND s.role IN ('admin','reviewer') AND NEW.at>=j.proposed_at AND NEW.at<j.expires_at) THEN RAISE(ABORT,'Invalid independent approval') END;
END;
CREATE TRIGGER sms_job_transition BEFORE UPDATE OF state ON sms_jobs BEGIN
 SELECT CASE WHEN NOT ((OLD.state='pending' AND NEW.state IN ('approved','rejected','blocked_consent','expired')) OR (OLD.state IN ('approved','retry_wait') AND NEW.state IN ('retry_wait','delivered','failed','blocked_consent','expired'))) THEN RAISE(ABORT,'Invalid SMS transition') END;
 SELECT CASE WHEN NEW.state='approved' AND NOT EXISTS(SELECT 1 FROM sms_decisions WHERE job_id=OLD.job_id AND decision='approve') THEN RAISE(ABORT,'Approval required') END;
 SELECT CASE WHEN NEW.state='rejected' AND NOT EXISTS(SELECT 1 FROM sms_decisions WHERE job_id=OLD.job_id AND decision='reject') THEN RAISE(ABORT,'Rejection required') END;
END;
CREATE TRIGGER sms_attempt_guard BEFORE INSERT ON sms_attempts BEGIN
 SELECT CASE WHEN NOT EXISTS(SELECT 1 FROM sms_jobs j JOIN sms_decisions d USING(job_id) JOIN appointments a USING(appointment_id) JOIN patients p USING(patient_id) WHERE j.job_id=NEW.job_id AND j.state IN ('approved','retry_wait') AND d.decision='approve' AND d.at<=NEW.at AND NEW.at>=j.due_at AND NEW.at<j.expires_at AND p.sms_opt_in=1 AND p.is_synthetic=1 AND p.contact_ref LIKE 'SYNTH-%' AND NOT EXISTS(SELECT 1 FROM sms_consent_events e WHERE e.run_id=j.run_id AND e.patient_id=p.patient_id AND e.at<=NEW.at)) THEN RAISE(ABORT,'Dispatch guard failed') END;
 SELECT CASE WHEN NEW.attempt!=(SELECT count(*)+1 FROM sms_attempts WHERE job_id=NEW.job_id) OR (NEW.attempt>1 AND NOT EXISTS(SELECT 1 FROM sms_attempts WHERE job_id=NEW.job_id AND attempt=NEW.attempt-1 AND result='transient_failure' AND at<NEW.at)) THEN RAISE(ABORT,'Invalid attempt sequence') END;
END;
CREATE TRIGGER sms_reply_guard BEFORE INSERT ON sms_replies BEGIN
 SELECT CASE WHEN NOT EXISTS(SELECT 1 FROM sms_attempts WHERE job_id=NEW.job_id AND result='delivered' AND at<=NEW.at) THEN RAISE(ABORT,'Reply requires delivery') END;
END;
CREATE TRIGGER sms_runs_no_update BEFORE UPDATE ON sms_runs BEGIN SELECT RAISE(ABORT,'Immutable simulation record'); END;
CREATE TRIGGER sms_runs_no_delete BEFORE DELETE ON sms_runs BEGIN SELECT RAISE(ABORT,'Immutable simulation record'); END;
CREATE TRIGGER sms_candidates_no_update BEFORE UPDATE ON sms_candidates BEGIN SELECT RAISE(ABORT,'Immutable simulation record'); END;
CREATE TRIGGER sms_candidates_no_delete BEFORE DELETE ON sms_candidates BEGIN SELECT RAISE(ABORT,'Immutable simulation record'); END;
CREATE TRIGGER sms_decisions_no_update BEFORE UPDATE ON sms_decisions BEGIN SELECT RAISE(ABORT,'Immutable simulation record'); END;
CREATE TRIGGER sms_decisions_no_delete BEFORE DELETE ON sms_decisions BEGIN SELECT RAISE(ABORT,'Immutable simulation record'); END;
CREATE TRIGGER sms_attempts_no_update BEFORE UPDATE ON sms_attempts BEGIN SELECT RAISE(ABORT,'Immutable simulation record'); END;
CREATE TRIGGER sms_attempts_no_delete BEFORE DELETE ON sms_attempts BEGIN SELECT RAISE(ABORT,'Immutable simulation record'); END;
CREATE TRIGGER sms_replies_no_update BEFORE UPDATE ON sms_replies BEGIN SELECT RAISE(ABORT,'Immutable simulation record'); END;
CREATE TRIGGER sms_replies_no_delete BEFORE DELETE ON sms_replies BEGIN SELECT RAISE(ABORT,'Immutable simulation record'); END;
CREATE TRIGGER sms_consent_events_no_update BEFORE UPDATE ON sms_consent_events BEGIN SELECT RAISE(ABORT,'Immutable simulation record'); END;
CREATE TRIGGER sms_consent_events_no_delete BEFORE DELETE ON sms_consent_events BEGIN SELECT RAISE(ABORT,'Immutable simulation record'); END;
CREATE TRIGGER sms_events_no_update BEFORE UPDATE ON sms_events BEGIN SELECT RAISE(ABORT,'Immutable simulation record'); END;
CREATE TRIGGER sms_events_no_delete BEFORE DELETE ON sms_events BEGIN SELECT RAISE(ABORT,'Immutable simulation record'); END;
CREATE TRIGGER sms_job_insert_guard BEFORE INSERT ON sms_jobs BEGIN
 SELECT CASE WHEN NEW.state!='pending' OR NOT EXISTS(SELECT 1 FROM sms_candidates c JOIN staff s ON s.staff_id=NEW.proposed_by WHERE c.run_id=NEW.run_id AND c.appointment_id=NEW.appointment_id AND c.decision='propose' AND s.active=1 AND s.role IN ('admin','reviewer','coordinator') AND c.index_at=NEW.proposed_at AND c.scheduled_at=NEW.expires_at) THEN RAISE(ABORT,'Invalid proposal') END;
END;
CREATE TRIGGER sms_job_fields_immutable BEFORE UPDATE OF job_id,run_id,appointment_id,proposed_by,proposed_at,due_at,expires_at,body ON sms_jobs BEGIN SELECT RAISE(ABORT,'Immutable proposal'); END;
CREATE TRIGGER sms_job_no_delete BEFORE DELETE ON sms_jobs BEGIN SELECT RAISE(ABORT,'Immutable proposal'); END;
CREATE TRIGGER sms_terminal_guard BEFORE UPDATE OF state ON sms_jobs WHEN NEW.state IN ('delivered','failed','retry_wait') BEGIN
 SELECT CASE WHEN NOT EXISTS(SELECT 1 FROM sms_attempts a WHERE a.job_id=OLD.job_id AND a.attempt=(SELECT max(attempt) FROM sms_attempts WHERE job_id=OLD.job_id) AND ((NEW.state='delivered' AND a.result='delivered') OR (NEW.state='failed' AND (a.result='permanent_failure' OR (a.attempt=3 AND a.result='transient_failure'))) OR (NEW.state='retry_wait' AND a.result='transient_failure' AND a.attempt<3))) THEN RAISE(ABORT,'Attempt outcome required') END;
END;
CREATE TRIGGER sms_reply_disposition_guard BEFORE INSERT ON sms_replies BEGIN
 SELECT CASE WHEN NOT EXISTS(SELECT 1 FROM sms_jobs WHERE job_id=NEW.job_id AND state='delivered' AND NEW.at<expires_at) OR NOT ((NEW.intent='confirm' AND NEW.disposition='record_only') OR (NEW.intent IN ('change_request','help_request') AND NEW.disposition='staff_review') OR (NEW.intent='opt_out' AND NEW.disposition='consent_withdrawn')) THEN RAISE(ABORT,'Invalid reply disposition') END;
END;
