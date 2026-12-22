# Backlog

The work queue for this repo. Claude works through it on its own, following `.claude/skills/backlog/SKILL.md`:
finish or record whatever just completed, re-check blockers, take the highest-priority `ready` item that fits the
free resources, and when an item is blocked or needs a decision, park it and take another. Verdicts still go to
`docs/RESEARCH_LOG.md`; this file only tracks what is next.

**States:** `ready` · `running` (a job is going; `claimed` says which session) · `blocked` (`blocked_by` names a
date, job, gate or item) · `needs-you` (one question for the owner, with a recommended default) · `proposed` (a
new idea; waits for the owner's accept) · `done`.
**Priority:** 1 (first) … 4. **Resources:** CPU (safe beside other jobs) · GPU (one trainer at a time) · DATA
(public download; standing OK since 2026-12-21).
**Limits:** at most 3 new runs started per day. Shorts and hedges only on Binance global (no US exchange allows them).

**Studies judged on f00–f14 since this backlog started (multiple-testing count): 5** (090 arm, 3 arms; 092 on-chain screen, 5 features; 093 hedge, 2 arms; 094 anomaly scores, 5; 095 anomaly stake-up, 5). A KEPT stays provisional until
a blind fold (f16 from 2027-02-15) confirms it.

## Questions for the owner

- **Q5 (B11):** Kraken pair universe: which engine for stage 2 (pick 10 pairs by trailing single-pair net; selected vs current vs 10 random universes, both halves)? (a) freqtrade backtests with the fold models; (b) extend the rules sandbox to this book first; (c) the sandbox on plain g03. *Default, updated 2026-12-22: (a) in two steps.* Step 1: test-window backtests only, all 20 eligible pairs plus the current 10, 15 folds, 15-minute detail. Do the 11–14 new pairs per fold earn anything on this book, in both halves? If not, no selection rule can help: stop. Step 2, only if they do: the trailing-year selection and the 10 random universes. Reasons: 070's trailing selection failed the late half on binance.us, and the new pairs have 15-minute Kraken candles but no 1-minute ones, which the maker exits need, so step 1 also avoids a large download until it is justified.

## Digest

- **2026-12-22 09:20** B21 done — 095: no anomaly score passes as a stake-up; plain volatility does as well or better. New proposed item B22 (volatility stake-up) waits for your accept. Q5's default is now a two-step version of (a).
- **2026-12-22 09:20** Q4 answered (yes): B21 accepted and pre-registered as study 095 (run 3 of 3 today). Bots and recorders were restarted this morning after an overnight power cut.
- **2026-12-22 05:20** B16 blocked on its own rule (port only MLX GAN changes that improved backtests; none qualifies). Nothing is ready now: B11 waits on Q5, B21 on Q4; the rest are dated or gated. Holding.
- **2026-12-22 04:55** B11 parked as Q5: 070's sandbox cannot replay HE2+S25+MX on Kraken costs; default is single-pair freqtrade backtests (~10–20 CPU h). Taking B16 next.
- **2026-12-22 04:30** B04 done: run 4 with the safe ELU skipped 0 batches and repeats run 3 exactly; backtest +9.06 % (820 trades), within noise of runs 2–3. The earlier "over-fitting" was a reporting artefact (skipped batches counted in the average). B06 stays blocked (094 found no value as a veto). Next ready: B11, B16.
- **2026-12-22 02:20** B04 run 3: log-softmax cut skipped batches 3,138 → 860 (backtest +8.92 %, 821 trades). Remaining cause: the ELU gradient is NaN for large inputs (checked). Safe ELU committed; run 4 started (run 2 of 3 today).
- **2026-12-22 00:05** B04 run 3 started (log-softmax loss; run 1 of 3 today). Run 2's model archived so run 3 retrains.

- **2026-12-21** Backlog started. 090 arm runner (3 arms + 20 placebos) on placebo 7/20. Started B03 (look-back audit for HE2+S25+MX) and B07 (literature review), both read/write only. B07 done: build only after B05 shows information; B05 now includes a volatility-alone control. B03 done: HE2/S25/MX are backtest-only and read stale files (also a risk for the f16 run → note on B12); new item B18; question Q1. B18 spec 091 written. Status page published (private); refreshed on every backlog update. 091 plan written: live inputs stored on each trade (restart-safe); maker exit as a plain limit one tick above (post-only would also block the fallback).
- **2026-12-21 13:10** B18: live crash flag = research rule on all 10,700 recorded /USD bars; BTC/USD bear days = research regime on 439/439 days. The live BTC file shows 38 bear days after the research file ends (2026-09-30): anything reading the old file runs full stake on them.
- **2026-12-21 14:45** B01 done — 090 arm: TPD KEPT (+1.55 / +1.30 pts/yr vs MX, placebos 10/10 and 8/10, f15 better than MX), TMD KEPT (+0.23 / +1.80, f15 worse), TTD DROPPED. B02 (f16 amendment) now ready.
- **2026-12-21 20:45** B05 done — 094: no anomaly score works as a veto; the book's entries are anomalous by nature and the more anomalous ones did better. New proposed item B21 (anomaly as a stake-up signal) waits for your accept.
- **2026-12-21 20:15** B05 pre-registered as study 094: training-free anomaly scores first (cheap, CPU); a per-fold GANomaly score is trained only if one of them shows information beyond volatility.
- **2026-12-21 20:00** B04 run 2: deterministic repeat; with the guard the classifier finishes, but 3,138 batches had non-finite gradients — the head over-fits until its softmax saturates. Fix for run 3: log-softmax loss. B05 (value screen) is unblocked: the GAN phase is sound.
- **2026-12-21 18:05** B04 run 1: the GAN trains cleanly; the failure is the classifier head (NaN at epoch 47 — one bad gradient poisons all weights through the clipping step). Guard added; run 2 started (3rd run today, the daily cap).
- **2026-12-21 17:40** B08 done — 093 BTC-perp hedge on Binance global: 2022 −7.2 % → −1.7 %, drawdown 10 → 5 %, but late −1.1 points/yr: not kept by its rule (insurance the goals don't require).
- **2026-12-21 17:10** Owner said yes to Q1–Q3. Started: dry-run bot #2 for HE2+S25+MX beside g03 (port 8083); a third depth recorder for the book's 10 pairs; cron jobs for the daily BTC file and on-chain snapshots (now including exchange flows). New items B19 (bot #2 vs backtest, weekly) and B20 (flows, after 90 days of snapshots).
- **2026-12-21 16:50** B09 done — 092 on-chain screen: no feature passes (ETH activity closest: late +3 points over S25 but 2022 −16.9 %). HE2+S25 stays the candidate.
- **2026-12-21 16:30** B09: on-chain sources checked; stablecoin supply and activity data downloaded; exchange flows set aside (history restated). Q3 added (daily snapshot job).
- **2026-12-21 16:25** B15 refreshed (3 exits scored, PASS; weekly). B09 started: on-chain source inventory. GANomaly at epoch 20/100, no non-finite values so far.
- **2026-12-21 15:50** B04 started: GANomaly GAN phase now logs losses and gradient norms and stops on a non-finite value; first measured training run launched (GPU).
- **2026-12-21 15:45** B18 done: backtests unchanged by the live code (1,214 / 1,214 trades identical). Q1 is ready to answer: the runbook has the commands, including the daily BTC cron line.
- **2026-12-21 15:20** B18: live branches written and tested (decisions stored on the trade; stale inputs → not held / quarter stake). Identity re-run started to prove backtests are unchanged.
- **2026-12-21 15:00** B02 done: f16 amendment 11 (TPD, TMD secondary books; models frozen on all decisions known before f16, hashes recorded). Live-path note written.
- **2026-12-21 13:45** B10 inventory: Kraken depth covers 2/10 traded pairs → parked as Q2 (start a second recorder?).

## Items

| id | P | state | title | blocked_by | res | next |
|---|---|---|---|---|---|---|
| B01 | 1 | done | 090 exit-decision arm: verdict and record | — | CPU | Done 2026-12-21 (feaf1228): TPD KEPT +1.55 / +1.30, TMD KEPT +0.23 / +1.80, TTD DROPPED; instrument PASS |
| B02 | 1 | done | 090 f16 amendment + live path note (spec T011, T012) | — | CPU | Done 2026-12-21: amendment 11 (1a1045b9) adds TPD and TMD as secondary f16 books with frozen f16 models; live-path note `research/exit_dec/LIVE_PATH.md` (its parity joins B18) |
| B03 | 1 | done | Kraken live readiness: audit for HE2+S25+MX | — | CPU | Done 2026-12-21: status section in `research/venue_kraken/LIVE_READINESS.md`. Warm-up fine; HE2/S25/MX are backtest-only and read stale research files → B18 |
| B04 | 2 | done 2026-12-22 | Anomaly: training diagnostics | — | GPU | Run 4 (safe ELU): 0 skipped batches, repeatable (equals run 3 to the last digit), +9.06 % / 820 trades (runs 2–3: +10.19 %, +8.92 %). Cause: MLX `nn.elu` gradient NaN for inputs > ~88. Runs 2–3 'over-fitting' was the training-loss average counting skipped batches. `research/anomaly_diag/RESULTS.md` |
| B05 | 2 | done | Anomaly: value screen (study 094) | — | CPU | Done 2026-12-21: no score passes as a veto; entries are themselves anomalous and the more anomalous ones did better (partial ρ +0.05 to +0.14, both halves). Per the rule no per-fold GANomaly is trained |
| B06 | 3 | blocked | Anomaly on today's harness | B05 PASS | GPU | Fold plans, model key, Kraken costs, vs HE2+S25+MX, both halves, placebos |
| B07 | 3 | done | Anomaly: architecture literature review | — | CPU | Done 2026-12-21: `research/literature/anomaly_arch.md`. Build order if B05 shows information: conv/patch autoencoder → Deep SAD on that encoder → USAD with a conv encoder |
| B08 | 2 | done | Short side / BTC-perpetual hedge (Binance global) | — | CPU | Done 2026-12-21 (study 093): hedge halves 2022 loss and drawdown but costs 0.6–1.2 points/yr late → not kept by its rule; reported for a lower-risk variant if ever wanted |
| B09 | 2 | done | On-chain information screen | — | CPU, DATA | Done 2026-12-21 (study 092): no feature passes 084's rule; closest ETH activity (late +3, 2022 misses by 1.6–1.9). Exchange flows untested until point-in-time snapshots exist (Q3) |
| B10 | 3 | blocked | Order-book feature screen | 2027-01-21 | CPU | Second Kraken depth recorder started 2026-12-21 for the book's 10 pairs (`depth_recorder.sh start kraken_book`, data `depth_recorder/kraken2`). After ~4 weeks: count books at the book's entries (both bots), then spec + pre-registration |
| B11 | 3 | needs-you (Q5) | Kraken pair universe | Q5 | CPU | Re-run 070's method on Kraken: candidate pairs by Kraken liquidity and fees; selected vs current vs random, both halves. Stage 1 exists (073 `universe_stage1.json`); stage 2 engine choice = Q5. Next after the answer: pre-register (copy 070's rule and amendments 1–3), then build |
| B12 | 1 | blocked | f16 blind fold | 2027-02-15 | GPU, CPU | **Before running:** the pre-registration already requires f16 crash flags and BTC file via `FT_CRASH_FLAGS` / `FT_BEAR_BTC` for every f16 book; make the runner refuse unless both cover the fold — the defaults end 2026-08-22 / 2026-09-30 and fail silently (no crash, never bear); add a check that both cover the fold. Then run amendments 6–10 of `research/kraken_hold/preregistration.json` (incl. 090 CUT HAX); then T028 shadow outcomes |
| B13 | 1 | blocked | 036 cost model + restate books | `research/live_pnl/gate.json` opens (~2027-01-08) | CPU | Fit the cost model; restate cs_aro / all3k / Kraken books at realistic cost |
| B14 | 3 | blocked | Monthly live-depth check (January) | 2027-01-14 | CPU | Check whether the monthly run needs a fresh OK; if so → needs-you; the December cron only covers Dec 14–20 |
| B15 | 3 | blocked | MX shadow outcomes refresh | 2026-12-28 | CPU | Weekly. Last run 2026-12-21 (5e11fbda): 3 dry-run exits scored, instrument PASS, no outcomes before f16. Next run on or after 2026-12-28: `zsh research/exit_pot/run_shadow.sh` (CPU, safe beside training) |
| B16 | 4 | blocked | TF GAN parity with MLX | an MLX GAN change that improved backtests | CPU | Sync TF WGAN/CTAB/MT variants to the MLX fixes. The owner's rule for this work: port only MLX changes that have demonstrably improved backtest results, bundled per GAN type. Checked 2026-12-22: the 8-arm rebuild found GAN augmentation does not help P&L, and the one change that did help (conv1d backbone) is in MT_DDPM, which has no TF version, so nothing qualifies yet. Unblocks when an MLX WGAN / CTAB / MT_WGAN / MT_CTAB change shows a backtest gain |
| B18 | 2 | done | Live path for HE2 / S25 / MX | — | CPU | Done 2026-12-21 (spec 091): live branches + tests; parity SC-001/002 PASS; backtests unchanged (SC-003 PASS, 1,214 / 1,214 trades). Starting the side-by-side bot is Q1 (`research/live_path/RUNBOOK.md`) |
| B19 | 2 | blocked | HE2+S25+MX dry-run vs backtest | 2026-12-28 | CPU | Bot #2 started 2026-12-21 (port 8083). Weekly: `user_data/data/kraken_live/status.json` fresh, `grep "live input" user_data/logs/kraken_dryrun_he2s25mx.log` empty; replay the same days in a backtest and compare trade by trade (as `research/kraken_dryrun/compare.py`): entries, stakes, crash holds, maker posts and fallbacks |
| B20 | 3 | blocked | Exchange-flow screen, point-in-time | 2027-03-22 | CPU | Daily snapshots of BTC/ETH exchange flows since 2026-12-21 (cron 06:30, `research/onchain/fetch.py`). After ~90 days: measure how much history gets restated between snapshots; any test uses only values as first published |
| B21 | 3 | done | Anomaly score as a stake-up signal (study 095) | — | CPU | Done 2026-12-22: no score passes; the best one (Isolation Forest) does no better than plain volatility. Anomaly lead closed on this book |
| B22 | 2 | proposed | Volatility stake-up on HE2+S25+MX | owner accept | CPU | From 095's control (not pre-registered there): more stake on more volatile entries gave about +1.4 / +4.7 points/yr early / late when held to the book's own peak stake (post-hoc), f15 flat. Would be a pre-registered backtest arm with a real 10k wallet, causal scaling, both seeds, 10 placebos, 2022 risk. Waits for the owner's accept |
| B17 | 4 | done | Memory tidy | — | CPU | Done 2026-12-21: two superseded November STATUS lines moved to the status-history hub; index 10.3 KB |
