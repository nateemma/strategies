# Quickstart: Post-Model Rules Sandbox

Run from `user_data/strategies`. Prefix each `research.rules_sandbox.*` command below with `PYTHONPATH=.:evaluation ../../.venv/bin/python -m`.

## Prerequisites

- Check that no trainer or inference job is running (`ps aux | grep -E 'mlx|run_folds'`). Pids 2661 and 41849 are live bots: leave them alone.
- Signal tables exist under `research/nnnc_framework/signals` and `research/bear2022/tables`.

## 1. Clean-checkout tests

```bash
PYTHONPATH=.:evaluation ../../.venv/bin/python -m pytest research/rules_sandbox/tests -q
```

Expected: pass with no tables or weights present; table-dependent tests skip with a stated reason (SC-009).

## 2. Manifest

```bash
research.rules_sandbox.manifest check
```

Expected: exit 0. Altering a table in a scratch copy produces a refusal that names it (SC-008).

## 3. Verification

```bash
research.rules_sandbox.verify
```

Expected: `verification.md` with a VERIFIED or UNVERIFIED rating per class, and a named cause for each divergence (SC-004, SC-005).

## 4. Screen

```bash
time research.rules_sandbox.screen --book mt2b --rule rate_cap --seeds 1,2,3
```

Expected: under 10 minutes (SC-003), a `SCREEN` label, and one new line in `screening_log.jsonl`. Its gains should be close to the recorded rate cap's (mean early and late gains in `research/bear2022`).

```bash
research.rules_sandbox.screen --book cs_aro --rule null --seeds 1,2
```

Expected: trades byte-identical to control, and flagged INERT (SC-006).

## 5. Hook regression

Re-run cs_aro and mt2b for 15 folds (`research/rules_sandbox/PROMOTION.md` gives the commands), and compare `trades_hash` with the records. Expected: 15 of 15 (SC-002).

## 6. Promotion walk

Follow `PROMOTION.md` on paper with the rate cap on mt2b. Expected: every required artefact and check already exists; nothing is promoted.
