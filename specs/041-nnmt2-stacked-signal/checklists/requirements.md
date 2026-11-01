# Specification Quality Checklist: NNMT2 — Binary Move Heads and a Stacked Signal Head

**Purpose**: Validate specification completeness and quality before proceeding to planning
**Created**: 2026-11-01
**Feature**: [spec.md](../spec.md)

## Content Quality

- [x] No implementation details (languages, frameworks, APIs)
- [x] Focused on user value and business needs
- [x] Written for non-technical stakeholders
- [x] All mandatory sections completed

## Requirement Completeness

- [x] No [NEEDS CLARIFICATION] markers remain
- [x] Requirements are testable and unambiguous
- [x] Success criteria are measurable
- [x] Success criteria are technology-agnostic (no implementation details)
- [x] All acceptance scenarios are defined
- [x] Edge cases are identified
- [x] Scope is clearly bounded
- [x] Dependencies and assumptions identified

## Feature Readiness

- [x] All functional requirements have clear acceptance criteria
- [x] User scenarios cover primary flows
- [x] Feature meets measurable outcomes defined in Success Criteria
- [x] No implementation details leak into specification

## Notes

- **The architecture is the subject of the study, not an implementation leak.** The user decided
  (2026-11-01) on a separate LSTM per head, stop-gradient into the binary heads, and the vx ladder.
  Those are the requirements under test, so FR-003 to FR-006 state them.
- **MLX in FR-010 comes from the constitution.** Its "MLX classifier extension" constraint requires
  the classifier to follow the existing factory pattern. The spec names the pattern, not code
  structure.
- **Research vocabulary.** Strategy, arm and file names (`cs_aro`, `w_aro`, `NNMT_LR_RI`,
  `config_wf`, `research/head_sizer`) are the research vocabulary the user works in. Specs 023–040
  follow the same convention.
- **No [NEEDS CLARIFICATION] markers.** The four open design choices were answered before writing.
  Defaults the user may change in `/speckit-clarify`:
  - task weights trading 1.0 / signal 1.0 / binary heads 0.25 each (FR-007; little effect expected
    under separate encoders, see Assumptions);
  - early stopping and checkpointing on the signal head's validation metric (FR-008);
  - every vx head kept even if vx stage 2 finds that none ranks trades (Edge Cases);
  - the ablation and seed-2 runs gated on the main sizer arm not failing (User Story 4).
- **Constitution check.** The checks below map each principle to the part of the spec that
  satisfies it:
  - **II (distant era):** not met by this harness (one era), so results are labelled PROVISIONAL
    and nothing is adopted (FR-014).
  - **III (fit metrics):** used for checkpointing only (FR-008); never used for acceptance.
  - **IV (liveness):** the gradient test, label audit and score-equality checks (User Story 1,
    SC-001, SC-002).
  - **VII (cheap gate):** satisfied by the earlier stack screen, the not-neutral screen and vx
    stage 0. The vx stage-2 result will be cited.
  - **XI (leakage):** labels never read past the loaded training window; artefacts are fitted per
    fold (FR-009, Edge Cases).
