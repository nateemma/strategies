# Quickstart / validation: 059 forward-label discovery

All from `user_data/strategies`, prefix `PYTHONPATH=.:evaluation ../../.venv/bin/python -m`.

1. Tests: `pytest -q research/fld/tests` → all pass (leak checks catch a planted past-reading statistic and a
   planted non-causal input; CCA recovers a planted relation; oracle score AUC within ±0.005 of target; Holm and
   verdict rule on hand cases).
2. Pre-registration committed (`git log -- research/fld/preregistration.json` shows a commit before any results/).
3. `research.fld build --sets aro24` → every future statistic `pass` in results/checks.json; aro24 causal.
4. `research.fld controls` → positive control recovered (CI above chance both eras), null at chance, oracle
   calibration within tolerance. Stop here if any fails.
5. `research.fld propose --set aro24` (SC-001, ≤ 2 h) → results/propose/aro24.json answers "beyond volatility?".
6. `research.fld build --sets all && research.fld propose --set all` → coverage per set; excluded sets with reasons.
7. `research.fld skill --era early && research.fld oracle && research.fld verdict --era early` → commit
   results/verdict_early.json.
8. `research.fld skill --era late && research.fld verdict --era late && research.fld report` → results/summary.md:
   every cell has a status (SC-005), ≥ 10 sets screened (SC-004), next lever named (SC-008).
9. While a GPU job runs, `status` shows progress and the GPU job's per-epoch time moves < 10% (SC-006).
