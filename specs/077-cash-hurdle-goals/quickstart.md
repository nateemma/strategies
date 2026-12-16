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
