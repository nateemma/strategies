# Quickstart — 045

```bash
cd user_data/strategies
PY="env PYTHONPATH=.:evaluation ../../.venv/bin/python"
$PY -m pytest research/indicator_voi/tests -q        # synthetic tests
git add research/indicator_voi/preregistration.json && git commit   # BEFORE stage1
$PY -m research.indicator_voi.extract
$PY -m research.indicator_voi.instrument             # expect (a) ≥ 0.99, (b) within tolerance
$PY -m research.indicator_voi.stage1                 # expect ctl:fwd_ret PASS, ctl:placebo FAIL
$PY -m research.indicator_voi.stage2                 # persistence (all) + challengers (selected)
$PY -m research.indicator_voi.stage3
$PY -m research.indicator_voi.verdict
$PY -m research.indicator_voi.report
```

Expected outcomes: instrument.json `ok: true`; stage1.json lists every eligible column; verdict.json one of
INSTRUMENT_FAILED / NO_CANDIDATE / CANDIDATES; re-running all steps reproduces identical results.
