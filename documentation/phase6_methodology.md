# Phase 6 - Automated SMS Communication
Version 0.6.0 | Synthetic offline research prototype

## Objective and boundaries
Replay the 7,322 active held-out appointment records from Phase 5 at their original pre-appointment index times. Demonstrate a consent-aware SMS queue, independent review, scheduled delivery attempts, retry behaviour, structured responses and auditability. No external network or SMS provider is used, no real phone numbers are stored, and no clinical decisions or real bookings are made. All reviewer choices, withdrawal events, delivery outcomes and replies are simulated, not empirical healthcare outcomes.

## Inputs and policy
`carepath/phase6.py` selects explicit columns from the frozen Phase 5 database: appointment and patient identifiers, historical index and scheduled time, synthetic flag, baseline SMS consent and synthetic contact reference, Phase 3 calibrated prediction (`M-PRED-030`) and Phase 5 custom honest causal forest reminder CATE (`CAUSAL-050`). No observed treatment, final attendance status, no-show label or oracle values are selected. The historical active-at-index indicator defines eligibility. The CATE is an estimated conditional mean effect, not an individual outcome; the average reminder effect was statistically uncertain in Phase 5. The rule is an illustrative engineering policy, not a validated intervention rule.

Default policy (`config/phase6_policy.json`):
- SMS opt-in and synthetic contact reference required. A patient-level withdrawal suppresses later eligible jobs and dispatches.
- Predicted no-show risk >= 0.30 and reminder CATE <= -0.02 (estimated benefit >= 2 percentage points).
- Simulated review 60 minutes after proposal by an active reviewer distinct from the coordinator. Default 8% rejection probability.
- Due 24 hours before the appointment, expiry at appointment time. Default 4% independent withdrawal probability per proposal, placed halfway between index and due time.
- Offline provider: 4% permanent failure, 18% transient failure and 78% simulated delivery per attempt; retry after 15 minutes, maximum three attempts. These probabilities are chosen scenario inputs.
- Simulated response probability 55% per delivered reminder. Conditional response probabilities: 64% confirmation, 18% change request, 12% help request and 6% opt-out. Replies occur 30 minutes after simulated delivery if before expiry. These are assumptions, not measured response rates.

The deterministic SHA-256-based pseudo-random draws are keyed by seed, job and event type. A single event queue processes timestamps in increasing order, with withdrawals and replies before candidate/dispatch events at equal timestamps. No real-time clock or external integration is used. The policy does not impose a cross-appointment contact-frequency cap beyond one job per appointment; quiet hours, timezone localisation, future cancellations, manual override workflows, re-consent, multi-response conversations and real authentication are deferred. Historical data contain final statuses but are intentionally not used as future information during the replay. There is no live cancellation feed.

## Database and service
The Phase 5 source is copied into a new snapshot using a temporary file and replaced only after validation. Back up local Phase 6 changes before rerunning; it reconstructs the simulation. Eight new tables:

| Table | Purpose |
| --- | --- |
| sms_runs | Frozen experimental policy and version |
| sms_candidates | All screened held-out appointments, risk, CATE and decision |
| sms_jobs | One proposal per appointment, schedule, generic message and current state |
| sms_decisions | One independent reviewer decision per proposal |
| sms_attempts | Ordered offline attempts, outcomes and provider identifier |
| sms_replies | One structured simulated response and disposition per job |
| sms_consent_events | Patient-level consent withdrawals within this replay |
| sms_events | Append-only workflow audit ledger |

Service role checks, SQL foreign keys, unique keys, transition and attempt guards, immutable proposal fields and append-only records support integrity. Demo staff identifiers are not authentication; SQLite file access is not a security boundary. Services operate within caller transactions; the replay uses a single writer. This is not a concurrent production scheduler or an exactly-once guarantee across a real external provider. The legacy Phase 1 demonstration ledger remains separate and unchanged.

The generic template contains appointment date/time in UTC, no patient name, risk score, clinical information or actual phone number. Confirmations are recorded only; change/help requests carry a staff-review disposition, and STOP creates patient-level withdrawal. There is no automated rescheduling, transport booking or chatbot.

## Reproducibility and evaluation
Execute `notebooks/Phase_06_Automated_SMS.ipynb` after the Phase 5 snapshot exists. The notebook creates the workflow diagram and all figures directly using Python, NetworkX, Matplotlib and generated numerical tables, without loading PNG/JPG images. The output includes CSV ledgers, summary.json, validation.json, regression_validation.json and test_results.txt under reports/phase6. Previous phase notebooks, artefacts and data are retained. This simulation does not refit the models or estimate changes in actual attendance. Validation covers policy arithmetic, source preservation, chronological replay, independent approval, opt-out, idempotence, retry exhaustion, foreign keys and report/database agreement. Production use would require external validation, clinical safety review, governance, authenticated staff, robust event handling and an authorised provider.
