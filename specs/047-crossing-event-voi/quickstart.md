# Quickstart / validation: 047

Run from `user_data/strategies`, after 046's arms and verdict are finished (no freqtrade backtest running).

```bash
P="PYTHONPATH=.:evaluation ../../.venv/bin/python"

# 0. unit tests (synthetic): crossing detection, ZLEMA causality, stratified null, break-even
$P -m pytest -q research/crossing_voi/tests

# 1. events + eligibility (no P&L)
$P -m research.crossing_voi.events          # expect 328 event rows + 4 random-control rows, eligibility reasons, aliases listed

# 2. commit research/crossing_voi/preregistration.json (with the 045 table hash) BEFORE stage 1

# 3. instrument (a) native agreement >= 99.9%, (b) ZLEMA truncation exact, (e) 045 table hash
$P -m research.crossing_voi.instrument      # exit 0

# 4. stage 1 with controls (c) ctl_bbmid up passes at h=16 and 48, (d) random fails everywhere
$P -m research.crossing_voi.stage1

# 5. stage 0 (all eligible events) and stage 2 (survivors)
$P -m research.crossing_voi.stage0
$P -m research.crossing_voi.stage2

# 6. verdict + report
$P -m research.crossing_voi.verdict && $P -m research.crossing_voi.report
```

**Expected outcomes**:
- instrument.json has `ok: true`;
- stage1.json lists every row as scored or excluded with a reason (SC-001);
- verdict ∈ {INSTRUMENT_FAILED, NO_CANDIDATE, CANDIDATES};
- report.md's first section answers SC-006's four questions;
- re-running steps 1 and 3–6 gives byte-identical results (SC-004).

Run time under 4 h in total (SC-005).
