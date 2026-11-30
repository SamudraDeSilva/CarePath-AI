# Changelog

Development milestones (not historical public release dates).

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
