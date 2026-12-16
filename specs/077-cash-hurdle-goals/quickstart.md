# Quickstart / validation: Cash-Hurdle Return Goals

From `user_data/strategies`, with `P="PYTHONPATH=.:evaluation ../../.venv/bin/python"`:

1. **Rates are traceable** — `$P -m research.cash_hurdle.cash manifest`; `dtb3.json` names FRED DTB3, the fetch date
   2026-12-16, coverage 2021-01-04 .. 2026-12-14 and the file's sha256.
2. **Half cash is hand-checkable** — `$P -m research.cash_hurdle.cash halves` prints early ≈ 5.0-5.1 %, late ≈ 4.0 %,
   f15 ≈ 3.9 %; a spreadsheet mean of the same daily rows (weekends carried forward) agrees within 0.01 (SC-003).
3. **Unit tests** — `$P -m pytest research/cash_hurdle/tests -q`: all pass (floor arithmetic, refusal beyond coverage,
   holiday carry-forward, zero-trade half = NOT MET).
4. **Restatement** — `$P -m research.cash_hurdle.cash restate` writes `out/restatement.json`: 5 candidates, both seeds
   (w_free one run), seed means, every row with its source (SC-002).
5. **Verdict hook** — re-run `$P -m research.kraken_maker.m1 verdict`: `verdict_m1.json` gains `cash_floor` for g03
   and E2 per seed and seed mean; nothing else in the file changes.
6. **Documents** — the four goals read the same in `docs/RESEARCH_LOG.md` (reading guide), `docs/plan-page.html` /
   `docs/PLAN.md` and the working notes; `grep -n "10 %/yr" docs/PLAN.md` shows it only as the AIM (SC-004).

## Validation 2026-12-16

1. `manifest`: FRED DTB3, fetched 2026-12-16, 2021-01-04..2026-12-14, 1,551 rows (64 holiday blanks), sha256 57c3cc7e…
2. `halves`: early 5.03, late 3.90, f15 4.06 %/yr (in the expected ranges; the one-week hand mean is a unit test).
3. Unit tests: 7 passed.
4. `restate`: g03, E2 (Kraken, 1m, both seeds + means), all3k, cs_aro (both seeds + means), w_free; f15 rows as
   information. Cross-checks: cs_aro seed 1 early 20.65 x 1.971 + late 11.16 x 1.725 = 59.95 pp (recorded 59.95); all3k
   seed 1 = 114.2 pp (recorded 114.17), seed 2 = 113.8 pp (recorded 113.83). Found and fixed: seed-2 binance.us plans
   reuse seed 1's arm tags (records carry `_s2`), so the first restatement repeated seed 1 for seed 2.
5. `m1 verdict` re-run: only `cash_floor` added, every other key identical. `mk verdict` run on a scratch copy of its
   output folder (the committed verdict_part2.json is not rewritten, FR-010): `cash_floor` for every arm, seed and mean.
6. The four goals read the same in docs/RESEARCH_LOG.md, docs/plan-page.html / docs/PLAN.md (AIM is the only 10 %/yr
   line) and the working notes; the record-result skill reports the floor for every verdict.
