# Changelog

Development milestones (not historical public release dates).

## [0.8.0]

- Added five deterministic agents for risk, explanation, causal evidence, context/consent and intervention planning, with a separate role-checked review service.
- Added 7,322 index-time shadow decisions and 415 terminal chatbot follow-up plans, with chronological consent checks, safety routing, and no duplicate follow-up reminders.
- Added 1,015 reviewable recommendations, 789 simulated approvals, 146 simulated rejections and 80 pending ordinary reviews. No interventions executed.
- Added five SQLite tables, immutable plan/trace/review/event records, source isolation, and reproducible notebook visualisations.
- Added 51 new tests; all 265 cumulative tests and 17 replay checks passed. The five notebook code cells executed in one fresh kernel, generating six figures.
- Added methodology, release notes and regression coverage while preserving the previous seven phases.

## [0.7.0]

- Added deterministic offline conversational intent classification, contextual follow-up, multi-label attendance barrier capture, conservative medical-language guidance and simulated staff handoffs.
- Added seven SQLite tables, patient-level chatbot opt-out records, sequence and append-only guards. The Phase 6 snapshot remains unchanged.
- Replayed 415 synthetic SMS replies into 527 turns, with 112 simulated handoffs and 16 recorded opt-outs.
- Added 58 developer-authored functional challenge cases and 55 new automated regression tests, executable notebook plots, methodology and release notes.
- No external LLM, live messaging, actual booking, transport or medical assessment.

## [0.6.0]

- Added a configurable consent-aware historical SMS screening policy using frozen Phase 3 prediction and Phase 5 reminder CATE.
- Added independent simulated approval, due-time and expiry controls, offline delivery, retry limits, deduplication and structured reply handling.
- Added patient-level opt-out suppression, eight SQLite tables and a separate append-only audit ledger; original Phase 5 database retained unchanged.
- Replayed 7,322 appointments, producing 902 proposed reminders and 758 simulated deliveries. All counts are synthetic.
- Added 37 regression tests (159/159 cumulative tests passed), an executed notebook with code-generated diagrams and figures, methodology, validation and release notes.
- No live provider, real patient data, appointment changes, chatbot or clinical validation.

## [0.5.0]

- Added explicit causal DAG, observed-only multi-arm propensity scores and overlap/balance diagnostics.
- Added IPW, Hajek, g-computation, orthogonal AIPW/DML, DR-learner and custom honest orthogonal causal forest.
- Added held-out conditional effects, counterfactual risk analysis, sensitivity checks and separate oracle benchmarking.
- Added five research tables and a simulated audit event; previous database snapshots preserved.
- Added Phase 5 methodology, executed notebook, 29 new regression tests (122 total passed) and research reports.
- All effects synthetic; no clinical validation or operational action.

## [0.4.0]

- Added TreeSHAP explanations for 7,322 held-out predictions from the frozen Phase 3 model.
- Added calibrated log-odds contributions, grouped features, global and local visualisations and two SQLite explanation tables.
- Added 24 regression tests (93 total in original development run).
- Scoped Phase 4 notebook regression discovery to Phases 1-4.
- Updated SHAP dependency, documentation and citation metadata.
- Original notebook completed in two stages; uninterrupted execution was not verified. Predictive performance is unchanged.

## [0.3.0]

- Added seven predictive algorithms across two feature sets, temporal tuning, calibration and validation-based model selection.
- Added held-out and subgroup evaluation, uncertainty estimates, reusable prediction engine and historical SQLite replay.
- Added 22 regression tests (69 total in original development run).
- Scoped the Phase 2 and Phase 3 notebook test runners to their own milestones for cumulative repository use.
- Updated dependencies, documentation and citation metadata.
- Research limitation: held-out ROC-AUC 0.6857 (target 0.85 not met), recall 82.99%, precision 24.38%.

## [0.2.0]
### Publication preparation
- Retained Apache-2.0 licensing and revised notebook conclusion wording; original numerical results and validation logic preserved.

### Added
- Longitudinal synthetic dataset, survey and barrier capture.
- Chronological splits, training-only preprocessing and separate feature configurations.
- Simulated intervention assignments, causal oracle, research schema extension, EDA and 19 new tests.

## [0.1.1]
### Publication preparation
- Adopted Apache License 2.0, attribution, citation metadata and healthcare research disclaimer.
- Revised foundation notebook presentation and scoped its test discovery to the foundation suite.

### Fixed
- Explicit SQLite connection cleanup for Windows compatibility, UTF-8 handling and Part 6 test diagnostics.
- Retained original schema, fixtures and 28 tests.

## [0.1.0]
### Added
- Initial database foundation, service layer, demo workflows, architecture, requirements, ERD and notebook.
