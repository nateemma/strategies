# Quickstart: 048

```bash
cd user_data/strategies; P="PYTHONPATH=.:evaluation ../../.venv/bin/python"
$P -m pytest -q research/burst_forward/tests        # incl. dymi formula vs the 037 cache (≥ 99.9%)
$P -m research.burst_forward.build                  # 4 plans, keys == f14's, weights present
# commit research/burst_forward/preregistration.json + code
zsh -ic 'cd …/user_data/strategies && PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.burst_forward.run'
$P -m research.burst_forward.instrument && $P -m research.burst_forward.analyze && $P -m research.burst_forward.report
```

**Expected:**
- instrument ok;
- reading ∈ {CONSISTENT, INCONSISTENT, INCONCLUSIVE};
- report.md opens with the power caveat;
- total time under 30 min.
