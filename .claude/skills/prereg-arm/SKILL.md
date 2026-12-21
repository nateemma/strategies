---
name: prereg-arm
description: Pre-register and run a backtest arm (veto, sizer, filter, stack) against comparators and random placebos in the walk-forward harness, with an instrument check before any P&L is read and a tiered verdict. Use whenever the user says "pre-register and run", asks for a new arm/placebo/twin/stack, or a follow-up amendment to an existing pre-registration.
argument-hint: "What the arm changes, its comparator(s), and the study folder (e.g. research/calib_sizer)"
user-invocable: true
---

# Pre-registered arm

Worked examples to copy from (read the closest one first):
- `user_data/strategies/research/calib_sizer/preregistration_stack.json` + `stack.py` + `run_stack.sh` (tiered verdict, two comparators, 10 placebos)
- `research/calib_sizer/preregistration_veto_arm.json` (amendments 1–2) + `veto_arm.py` (`--runs`, `--runarm`)
- strategy side: `NNNC/NNNC_CS_VETO_KRK.py` (arm + placebo branches in one class, keyed by class attributes)

Work from `user_data/strategies` (this repo). Python: the freqtrade venv, `../../.venv/bin/python`, with `PYTHONPATH=.:evaluation:NNNC`.

## 1. Pre-register — BEFORE any arm result exists
Write `<study>/preregistration_<name>.json` with: title, date, `user` (the user's words, quoted, dated), label (PROVISIONAL, seed), question, arm (tag, class, plan_from), placebos, comparators, metric, instrument, rule/tiers, reported, `seen_before` (every number already seen that bears on the result — be honest), errata.
- Follow-ups go in as `amendment_N` in the same file, written before the run, with why (e.g. the instrument failed).
- Rewording after writing but before running → `errata` entry, meaning unchanged.
- Commit the pre-registration on its own before launching the run.

Defaults unless the user says otherwise:
- Metric: `research.venue_kraken.tiers.read_book` taker net %/yr (Kraken) or the study's established metric; early = f00–f07, late = f08–f14; report both halves, never only the total.
- Normalisation when stake rules differ: each book to its OWN peak deployed capital / 0.99 (`veto_arm._peak`, exits before entries); also report at the fixed-wallet basis.
- Tiers, not pass/fail (a return bar such as 10 %/yr is a goal, not a filter: a consistent smaller improvement is kept as a candidate, and kept candidates are confirmed together on fresh data):
  - KEPT: beats every comparator in BOTH halves AND beats ≥ 6/10 placebos in at least one half
  - KEPT_STRONG: KEPT and beats all 10 placebos in both halves
  - DROPPED: otherwise
  - "worthwhile (> 10 %/yr both halves)" is reported, not a filter.

## 2. Placebos — same unit of removal as the arm
- 10 seeds, deterministic: `sha256("<unit>|seed|pair|ISO date")` as a uniform vs the arm's per-fold share `q_k`.
- Remove at the SAME level as the arm. A per-bar placebo against a per-run arm re-enters on the next bar and is not share-matched (lesson from 060 and the veto arm). If the arm acts on a signal run, the placebo vetoes whole runs.
- Share match (instrument): placebo mean net removed-trade share within 0.5–1.5 × the arm's, per half.

## 3. Strategy classes and plans
- Subclass the comparator's strategy, add the switch as class attributes, list them in `MODEL_KEY_IGNORED` so the model key is unchanged.
- Arm + placebos as tiny subclasses (`VETO_SEED = k`); verify the MRO when combining mixins (print the stake/scale attribute).
- Plans: copy the comparator's plan (`evaluation/folds/plan_<comparator>.json`), set run_id/base_strategy/derived_from, per-fold strategy_class/arm_tag, status planned; run `NNNCAdapter().ensure_fold_classes`, then REFUSE unless `model_key` equals the comparator's on every fold. (`stack.plans()` is the template.)
- No pair-specific code. Never write under Framework/ anything strategy-specific.

## 4. Runner
`<study>/run_<name>.sh` modelled on `run_stack.sh`:
- `set -a; . $HOME/.freqtrade_env; set +a`; `FT_MLX_DEVICE=cpu` if it runs beside the GPU queue (backtests with existing models only; never train on CPU beside a GPU trainer).
- loop `evaluation/run_folds.py --plan ...` per tag, grep DONE/failed/zero_trade
- `check || { echo "*** instrument failed -- no P&L read"; exit 1; }` then `verdict`
- commit path-limited: `git add <outputs>; git commit -q -m "..." -- <outputs>`. If the output list uses glob patterns, put `setopt nullglob` first: in zsh one unmatched pattern is a fatal error and the runner dies before its commit (090 arm) ending with the attribution line your session requires
- launch: `nohup zsh <runner> >> <runner>.log 2>&1 &` (run_in_background); never edit a running chain script in place.
- If it must wait for the GPU queue, use the `after-queue` skill.

## 5. Instrument check (`check`) — no P&L read here
Per book: datadir verified for every fold (`venue_kraken.books._datadir_ok` or equivalent), no zero-trade fold, f00/untouched folds equal the comparator's trade set, the arm actually did what it claims (e.g. no vetoed entry traded), share match. Write `<name>_instrument.json`; any fail → INCONCLUSIVE, verdict refuses to read P&L. Diagnose a failure from trade keys only, then amend (step 1).

## 6. Verdict and report
`verdict` writes `<name>_verdict.json` (tier, per-half figures, gains vs each comparator, placebo ranks and sorted placebo gains, trades, peak). Report to the user in %/yr with both halves, both bases, placebo rank, and the tier; say plainly if it was DROPPED and what stays the candidate. Then run `record-result`.

## Standing constraints
Never stop, restart or reconfigure running freqtrade trade/dry-run bots or data recorders (check `ps`; honour any protected pids listed in project memory). One heavy GPU job / one trainer at a time. Stage files explicitly, never `git add -A`; leave others' modified files alone. Commit only in `user_data/strategies` (the outer freqtrade repo is upstream). Public data downloads are a standing OK (since 2026-12-21); paid, private or account-bound data needs the user's permission.
