# Phase 8 - Agentic AI orchestration

## Scope and design

Version 0.8.0 adds an offline deterministic multi-agent orchestration layer over the approved Phase 7 snapshot. Five bounded software agents handle predictive risk, explanation, causal effect evidence, patient context and communication consent, and planning. A separate role-checked review service records simulated review outcomes. These are explicit Python functions sharing a typed context, not autonomous language-model agents, a learned policy, or a production workflow engine. No external tools or live services are connected. Phase 9 may consume reviewed requests after further eligibility checks; Phase 10 will expose the interfaces. This release makes no changes to appointments, communications, transport bookings or the earlier snapshots.

## Historical stages and data isolation

- Index shadow stage: exactly one decision per eligible Phase 6 candidate, using the Phase 3 frozen probability, Phase 4 frozen explanation, Phase 5 forest CATE estimates, arm-specific propensity estimates, baseline synthetic consent, pre-index survey and consent withdrawals known by that timestamp. The 7,322 index decisions are retrospective counterfactual planning records, not a recreation of Phase 6 dispatch. They must not be added to actual communication counts or treated as queued outgoing messages.
- Chat follow-up stage: exactly one decision per terminal Phase 7 session (415). It uses observed session-level intent and barriers at the terminal timestamp. It does not send another reminder, and it never feeds these later signals into the initial plan. The two stages are distinct review records, not two real interventions.
- An explicit SQL projection and a read-only SQLite connection with authorizer deny access to the synthetic oracle, realised treatment/outcome, appointment status, oracle ATE and causal subgroup payloads during extraction. The original oracle remains in the integrated database only for earlier research reproducibility. The final models are frozen and not refitted here. A future withdrawal is not applied before its recorded time. A withdrawal at the same timestamp is conservatively applied first. Missing contact references for non-consenting synthetic patients are valid inputs but suppressed from ordinary outreach.

## Policy

The policy in `config/phase8_policy.json` is developer-selected, not learned or clinically validated. Initial review eligibility requires baseline SMS consent without a recorded withdrawal at the decision time, predictive risk >= 0.30, estimated forest risk-difference <= -0.02, and estimated arm propensity >= 0.025. Transport and scheduling candidates additionally require an appropriate pre-index survey barrier and survey support consent. Among eligible arms the planner selects the most negative forest effect, with deterministic tie breaking. It does not add model associations or causal effects to predictive risk or interpret SHAP factors as causal needs. The propensity floor is an arm-level heuristic, not a formal pairwise overlap certificate; no uncertainty bound is available for individual forest estimates. The policy does not estimate the benefit of its own recommendations or optimise resource allocation.

At follow-up, explicit patient requests and safety flags take priority over model scores. Transport/accessibility needs, scheduling conflicts, multiple needs and ambiguous requests route to internal review. Confirmation requires no action; opt-outs suppress ordinary recommendations. Urgent or clinical flags already produced by Phase 7 route to pending safety review even after opt-out. The phase does not classify medical language anew. A request does not establish consent to book transport or change an appointment. The conservative SMS-consent gate for all ordinary reviews is a research simplification, not a legal or clinical rule; in a deployed system administrative support and marketing/contact preferences need distinct treatment.

## Simulated human oversight

Only role-authorised reviewers distinct from the proposer may record a simulated decision for reviewable actions. The replay generates deterministic fixture decisions using seed 808, with 75% approval, 15% rejection and 10% pending probabilities, and 15-minute review delay. These are assumptions, not measurements of staff behaviour. Consent and appointment expiry are checked again at review time. Safety flags never receive simulated approval. No approval authorises actual execution. The review service and database guards enforce key conditions; demo role IDs are not real authentication. There is no execution API. Duplicate stage records and mutation of the new ledger are blocked by SQLite constraints and triggers. Earlier Phase 6/7 communications and opt-outs remain immutable. A later production integration must enforce consent at dispatch, cancellation and frequency limits, authenticated staff roles, and appropriate care escalation.

## Database additions

| Table | Purpose |
| --- | --- |
| agent_runs | Run identifier, source run and policy |
| agent_plans | One stage-specific shadow plan per appointment, timestamps, action, rationale, frozen risk/effect and source evidence |
| agent_traces | Five ordered structured agent outputs per plan |
| agent_reviews | At most one role-checked simulated review per eligible plan |
| agent_events | Append-only chronological plan and review ledger |

Run `notebooks/Phase_08_Agentic_AI.ipynb` from the project root or notebooks directory. The notebook recreates Phase 8 from the Phase 7 database, generates all diagrams and plots directly from code, and runs cumulative tests. Reports include `plans.csv`, `traces.csv`, `reviews.csv`, `events.csv`, `summary.json`, `validation.json` and test logs. Rebuilding replaces the Phase 8 generated snapshot; back up local changes. The Phase 7 source hash is checked and all earlier tables compared in regression tests. The delivered notebook executed five code cells in one fresh kernel and generated six figures. All 51 Phase 8 tests, 265 cumulative tests and 17 replay validation checks passed in the verification environment.

## Limitations and research interpretation

All data, effects, requests and reviewer decisions are synthetic. Planning counts demonstrate functionality, not clinical effectiveness, fairness, intervention uptake or actual improvement in attendance. No independent NLP or clinical validation is established. The frozen predictive model remains below its original ROC-AUC target and causal estimates remain imperfect. No clinical care is withheld on the basis of risk. The workflow is a deterministic modular agent system with traceable conditional planning, not an LLM-based autonomous multi-agent implementation. No transport provider, live SMS, clinical system, frontend or real staff authentication is included. No real patient data is permitted. This is a local research prototype, not a healthcare deployment.
