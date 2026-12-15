# CarePath-AI

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

**A Human-Centred Causal and Agentic AI Framework for Healthcare Appointment Attendance**

`Python` · `Jupyter Notebook` · `SQLite` · `Research prototype`  
**v0.8.0 - Phase 8 of 12 - Synthetic data only**

## Overview
CarePath-AI investigates synthetic healthcare appointment attendance, with synthetic causal intervention analysis and coordination under simulated human supervision. Phases 1 and 2 establish the relational foundation, longitudinal synthetic data, survey and leakage-aware preprocessing.

Seven predictive algorithms compared across baseline and survey-enhanced features, temporal tuning, calibration, validation-based selection, held-out evaluation, reusable prediction engine and historical SQLite replay.

TreeSHAP explanations of the frozen Phase 3 model, calibrated log-odds contributions, grouped feature attribution, global and individual plots, provenance and SQLite explanation retrieval.

Phase 5 introduces observed-only multi-arm propensity estimation, orthogonal AIPW/DML, conditional effects, a custom honest causal forest, counterfactual comparisons, sensitivity analysis and a separate oracle benchmark.

Phase 6 connects the frozen predictive and causal outputs to an offline historical SMS simulation with consent-aware screening, independent simulated review, scheduling, retries, structured responses and a separate audit ledger. No live messages or appointment changes are made.

Phase 7 extends the simulated communication workflow with a deterministic English-language patient chatbot, explicit barrier extraction, contextual follow-up, opt-out handling and simulated staff handoffs. The rules abstain on ambiguous text and provide conservative medical-language safety guidance. No external LLM or live clinical assessment is used.

Phase 8 introduces deterministic multi-agent shadow planning using frozen risk, explanation and causal outputs, time-aware consent and chatbot context. Separate simulated reviewer records support oversight without executing interventions.

## Release at a glance

| Metric | Result |
| --- | ---: |
| Synthetic appointments | 50,000 |
| Fictional patients | 12,500 |
| Explained predictions | 7,322 |
| Transformed / grouped features | 50 / 27 |
| Database tables | 44 |
| Causal target appointments | 7,322 |
| Counterfactual arm rows | 29,288 |
| Average-effect comparisons | 21 |
| Foreign key violations | 0 |
| Max probability reconstruction error | 6.66e-16 |
| Predictive ROC-AUC | 0.6857 (unchanged) |
| Regression tests | 265/265 |
| SMS candidates screened | 7,322 |
| Reminder proposals | 902 |
| Simulated deliveries | 758 |
| Consent-blocked jobs | 32 |
| Synthetic chatbot sessions | 415 |
| Conversation turns | 527 |
| Simulated staff handoffs | 112 |
| Developer-authored challenge cases | 58/58 |
| Agent plans (index / follow-up) | 7,322 / 415 |
| Reviewable recommendations | 1,015 |
| Simulated approvals / rejections | 789 / 146 |
| Pending ordinary reviews | 80 |
| Executed actions in Phase 8 | 0 |
| Phase 8 replay validation | 17/17 |

Results are from original synthetic experiments, not real-world healthcare performance.

## System architecture
![CarePath-AI foundation architecture](documentation/architecture.png)

## Quick start
Clone the repository or download the source snapshot to recreate generated artefacts. Open a terminal in the extracted `CarePath-AI` directory. Python 3.11-3.13 is recommended.

```sh
python -m venv .venv
```

Activate with `.venv\Scripts\Activate.ps1` on Windows PowerShell or `source .venv/bin/activate` on macOS/Linux. If activation is restricted, invoke the environment's Python directly.

```sh
python -m pip install -r requirements.txt
python -m notebook
```

Run the notebooks in order using **Restart Kernel and Run All Cells**:

1. `notebooks/Phase_02_Data_Engineering.ipynb` - generate synthetic data, splits and the integrated database.
2. `notebooks/Phase_03_Predictive_AI.ipynb` - train and evaluate predictive models (`RETRAIN=True`) and generate the Phase 3 database.
3. `notebooks/Phase_04_Explainable_AI.ipynb` - explain the generated Phase 3 model and create the Phase 4 database without retraining.

4. `notebooks/Phase_05_Causal_AI.ipynb` - estimate synthetic causal effects, benchmark against the frozen oracle, extend the database and run regression tests.

5. `notebooks/Phase_06_Automated_SMS.ipynb` - replay the held-out appointments, generate figures from code, extend the database and execute regression tests.
6. `notebooks/Phase_07_Intelligent_Chatbot.ipynb` - replay synthetic replies, extract barriers, create handoffs, generate figures and execute regression tests.

7. `notebooks/Phase_08_Agentic_AI.ipynb` - replay shadow decisions, trace agent outputs, apply simulated review controls, generate figures and run regression tests.

Phase 1 can run separately. Each notebook runs tests for its own milestone. Generated datasets, databases and model binaries are excluded from Git. Only set `RETRAIN=False` if compatible trusted models and reports already exist locally. Back up local database changes before rerunning. Original reports are retained; regeneration may update them and their hashes. Once all required artefacts exist, run the full suite from the repository root:

```sh
python -m unittest discover -s tests -v
```

Never load untrusted joblib files. Keep the directory structure intact.

## Documentation and reproducibility
* [Foundation notebook](notebooks/Phase_01_Foundation.ipynb)
* [Requirements](documentation/requirements.md) · [Data dictionary](documentation/data_dictionary.md) · [ERD](documentation/erd.svg)
* [Foundation tests](reports/test_results.txt) · [Validation](reports/validation_report.json)
* [Phase 2 notebook](notebooks/Phase_02_Data_Engineering.ipynb)
* [Research methodology](documentation/phase2_methodology.md) · [Data dictionary](documentation/phase2_data_dictionary.md)
* [Phase 2 tests](reports/phase2/test_results.txt) · [Validation](reports/phase2/validation.json) · [Split summary](reports/phase2/split_summary.csv)

* [Phase 3 notebook](notebooks/Phase_03_Predictive_AI.ipynb) · [Methodology](documentation/phase3_methodology.md) · [Metrics](reports/phase3/metrics.json) · [Tests](reports/phase3/test_results.txt)
* [Phase 4 notebook](notebooks/Phase_04_Explainable_AI.ipynb) · [Methodology](documentation/phase4_methodology.md) · [Explanation summary](reports/phase4/explanation_summary.json) · [Tests](reports/phase4/test_results.txt)
* [Phase 5 notebook](notebooks/Phase_05_Causal_AI.ipynb) · [Methodology](documentation/phase5_methodology.md) · [Summary](reports/phase5/summary.json) · [Validation](reports/phase5/validation.json) · [Tests](reports/phase5/test_results.txt)
* [Phase 6 notebook](notebooks/Phase_06_Automated_SMS.ipynb) · [Methodology and data dictionary](documentation/phase6_methodology.md) · [Summary](reports/phase6/summary.json) · [Validation](reports/phase6/regression_validation.json) · [Tests](reports/phase6/test_results.txt)
* [Phase 7 notebook](notebooks/Phase_07_Intelligent_Chatbot.ipynb) · [Methodology and data dictionary](documentation/phase7_methodology.md) · [Summary](reports/phase7/summary.json) · [Validation](reports/phase7/regression_validation.json) · [Tests](reports/phase7/test_results.txt)
* [Phase 8 notebook](notebooks/Phase_08_Agentic_AI.ipynb) · [Methodology](documentation/phase8_methodology.md) · [Summary](reports/phase8/summary.json) · [Validation](reports/phase8/regression_validation.json) · [Tests](reports/phase8/test_results.txt)
* [Release notes](release_notes/v0.8.0.md)

See the [changelog](CHANGELOG.md) for release history. The numerical results and test reports document the original development experiments. The automated tests and notebooks support reproducibility.

## Development roadmap
| Phase | Scope | Snapshot status |
| --- | --- | --- |
| 1 | System architecture & foundations | Implemented |
| 2 | Data engineering & patient survey | Implemented |
| 3 | Predictive ML | Implemented |
| 4 | Explainable AI | Implemented |
| 5 | Causal AI | Implemented |
| 6 | Automated communication | Implemented |
| 7 | Patient chatbot | Implemented |
| 8 | Agentic AI | Implemented |
| 9 | Transport coordination | Not included |
| 10 | Staff dashboard | Not included |
| 11 | Integration & validation | Not included |
| 12 | Final research package | Not included |

## Responsible use and limitations
All records and intervention effects are synthetic. The 0.85 ROC-AUC target was not met. The 0.80 recall target was met on synthetic data, with low precision and substantial review workload. Subgroup comparisons do not establish fairness. Risk scores are not causal effects. The original Phase 4 notebook completed in two stages; its uninterrupted execution was not verified. The original standalone regression suite passed. Attributions describe model associations, not causal effects or confirmed barriers. The original predictive limitations remain. Never use scores to deny, cancel or deprioritise care. Causal estimates concern only the synthetic offer process, with imperfect recovery and approximate intervals. The causal forest is a custom honest residualised implementation, not EconML. No live messaging, booking or NHS integration. Local SQLite is unencrypted; demo actor IDs are not authentication. Windows/macOS were not tested. Never use oracle values as predictors. Phase 7 uses developer-authored English lexical rules, not a trained language model or validated clinical triage. The 58-case challenge suite is not independent clinical evidence. No real staff receive handoffs; new chatbot opt-outs are recorded separately and not propagated back into the immutable Phase 6 replay. Phase 8 uses deterministic agents and a synthetic reviewer fixture, not an autonomous LLM or real staff approval. Index-time plans are shadow alternatives to the historical replay, not additional SMS jobs. The combined consent gate applies time-aware SMS and chatbot opt-outs without changing prior history. No intervention is executed; no performance uplift is established. Do not enter real patient data.

## Citation and contribution transparency
Please use [CITATION.cff](CITATION.cff) when citing this release. AI assistance was used in software development and documentation. The project remains a research prototype; independent adoption and research novelty have not been established.

## Research and healthcare disclaimer
CarePath-AI is an experimental research and software engineering prototype using synthetic healthcare data. It has not been clinically validated and is not intended for clinical diagnosis, medical advice, autonomous healthcare decisions or actual patient management. It is not affiliated with or endorsed by the NHS. Real-world deployment requires appropriate regulatory, ethical, clinical, privacy and security assessment and authorisation. This statement is separate from the Apache License 2.0 warranty and liability provisions.

## Licence and attribution
Copyright 2026 Samudra De Silva, to the extent copyright is held by the project author. Materials owned by the project author are licensed under the [Apache License 2.0](LICENSE). See [NOTICE](NOTICE) for attribution and third party licensing information. Third party dependencies retain their own licences.
