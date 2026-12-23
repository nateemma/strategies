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

**Studies judged on f00–f14 since this backlog started (multiple-testing count): 7** (090 arm, 3 arms; 092 on-chain screen, 5 features; 093 hedge, 2 arms; 094 anomaly scores, 5; 095 anomaly stake-up, 5; 096 volatility stake-up, 1; 097 Kraken pairs, 1). A KEPT stays provisional until
a blind fold (f16 from 2027-02-15) confirms it.

## Questions for the owner


## Digest

- **2026-12-23 (later)** Q7 answered (yes): f16 amendment 12 adds the volatility stake-up as a secondary book, judged against HE2+S25+MX. Its volatility pool is frozen, and the sizing code now refuses to run on f16 without it (before, it would have silently used normal stakes).
- **2026-12-23** Overnight runs finished, both instruments PASS. B22 / 096 volatility stake-up **KEPT, provisional**: 20.9 / 7.5 %/yr vs 16.0 / 3.6, placebos 10/10 and 9/10, 2022 within the risk goals; first book on Kraken candles over the cash floor in both halves on seed means (seed 2 alone misses it late), and the late gain leans on a few trades. Q7 asks whether it joins f16. B11 / 097 Kraken pairs: **nothing to select** (new pairs +17 early, −3.5 late), current list stays. B25 is unblocked. Next: B24. Runs started today: 2 of 3.
- **2026-12-22 (evening)** Owner accepted B23-B26. Order after 096 and 097 are recorded: B24, B23, B25, B26. B25 waits for the 096 verdict, B26 for the depth recording.
- **2026-12-22 (priorities review)** Split of HE2+S25+MX's existing trades (no new run; seed means, points/yr early / late): 27.4 / 13.9 before costs, costs 11.4 / 10.3, net 16.0 / 3.6. Late trades earn about 73 bp each before costs and pay 48 (seed 1). Sizes of the remaining prizes: undoing S25's cost with a perfect bear switch about +1.7 / +3.0 (HE2 vs HE2+S25); Kraken's fee tier at a 50k wallet +2.9 / +3.6 if fills scale; perfect take-profit choices +10.3 / +13.8, of which the model captures +1.6 / +1.3. Four new proposed items, B23-B26; README has the factor table.
- **2026-12-22 (later)** Owner accepted B11 step 1 and B22 (Q5 answered: option (a), step 1 first). Both are pre-registered and built (097 `research/pair_earn/`, 096 `research/vol_sizer/`); no backtest has run. Today's three starts are used, so they are queued to start after midnight, 096 first, then 097.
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
| B11 | 3 | done | Kraken pair universe, step 1 | — | CPU | Done 2026-12-23 (study 097): NOTHING_TO_SELECT. New pairs earn early (+17.7 / +16.3 %/yr) and lose late (−4.9 / −2.1), so step 2 is not run and the current list stays |
| B12 | 1 | blocked | f16 blind fold | 2027-02-15 | GPU, CPU | **Before running:** the pre-registration already requires f16 crash flags and BTC file via `FT_CRASH_FLAGS` / `FT_BEAR_BTC` for every f16 book; make the runner refuse unless both cover the fold — the defaults end 2026-08-22 / 2026-09-30 and fail silently (no crash, never bear); add a check that both cover the fold. Then run amendments 6–12 of `research/kraken_hold/preregistration.json` (incl. 090 CUT HAX, 090 TPD / TMD, 096 volatility stake-up); then T028 shadow outcomes |
| B13 | 1 | blocked | 036 cost model + restate books | `research/live_pnl/gate.json` opens (~2027-01-08) | CPU | Fit the cost model; restate cs_aro / all3k / Kraken books at realistic cost |
| B14 | 3 | blocked | Monthly live-depth check (January) | 2027-01-14 | CPU | Check whether the monthly run needs a fresh OK; if so → needs-you; the December cron only covers Dec 14–20 |
| B15 | 3 | blocked | MX shadow outcomes refresh | 2026-12-28 | CPU | Weekly. Last run 2026-12-21 (5e11fbda): 3 dry-run exits scored, instrument PASS, no outcomes before f16. Next run on or after 2026-12-28: `zsh research/exit_pot/run_shadow.sh` (CPU, safe beside training) |
| B16 | 4 | blocked | TF GAN parity with MLX | an MLX GAN change that improved backtests | CPU | Sync TF WGAN/CTAB/MT variants to the MLX fixes. The owner's rule for this work: port only MLX changes that have demonstrably improved backtest results, bundled per GAN type. Checked 2026-12-22: the 8-arm rebuild found GAN augmentation does not help P&L, and the one change that did help (conv1d backbone) is in MT_DDPM, which has no TF version, so nothing qualifies yet. Unblocks when an MLX WGAN / CTAB / MT_WGAN / MT_CTAB change shows a backtest gain |
| B18 | 2 | done | Live path for HE2 / S25 / MX | — | CPU | Done 2026-12-21 (spec 091): live branches + tests; parity SC-001/002 PASS; backtests unchanged (SC-003 PASS, 1,214 / 1,214 trades). Starting the side-by-side bot is Q1 (`research/live_path/RUNBOOK.md`) |
| B19 | 2 | blocked | HE2+S25+MX dry-run vs backtest | 2026-12-28 | CPU | Bot #2 started 2026-12-21 (port 8083). Weekly: `user_data/data/kraken_live/status.json` fresh, `grep "live input" user_data/logs/kraken_dryrun_he2s25mx.log` empty; replay the same days in a backtest and compare trade by trade (as `research/kraken_dryrun/compare.py`): entries, stakes, crash holds, maker posts and fallbacks |
| B20 | 3 | blocked | Exchange-flow screen, point-in-time | 2027-03-22 | CPU | Daily snapshots of BTC/ETH exchange flows since 2026-12-21 (cron 06:30, `research/onchain/fetch.py`). After ~90 days: measure how much history gets restated between snapshots; any test uses only values as first published |
| B21 | 3 | done | Anomaly score as a stake-up signal (study 095) | — | CPU | Done 2026-12-22: no score passes; the best one (Isolation Forest) does no better than plain volatility. Anomaly lead closed on this book |
| B22 | 2 | done | Volatility stake-up on HE2+S25+MX | — | CPU | Done 2026-12-23 (study 096): KEPT, provisional, 20.9 / 7.5 %/yr vs 16.0 / 3.6. f16 amendment 12 adds it as a secondary book with a frozen volatility pool. A live version would need the pool computed in the bot |
| B23 | 1 | ready | Regime switches on more bear markets | — | CPU | Every switch so far (051, 075, 084, 092) was judged on one hostile year, 2022. Kraken 15m candles already on disk reach back before 2018 for BTC, ETH, LTC, XRP, BCH and ZEC. First check the model-free width book trades there (fewer pairs, thin volume); then pre-register: does S25, or a past near-miss (dollar index, stablecoin supply, ETH activity), hold in 2018 and spring 2021 as well as 2022? No new switches are fitted |
| B24 | 1 | ready | Cost levers on Kraken: fee tier, wallet size, venue fees | — | CPU, DATA | Cheap, no backtest at first. Refresh the published fees of the US venues; then test whether larger stakes still fill (volume cap, recorded depth). Fees alone at a 50k wallet put the book at 18.9 / 7.3 %/yr, just above the late cash floor of 6.9, if fills scale |
| B25 | 2 | ready | Cost-aware entries | — | CPU | Skip or shrink entries whose expected move is small next to the fee. Late trades keep only about a quarter of what they earn before costs. Expected move fitted on earlier folds only; random-skip placebos; build on 096's volatility sizing (kept 2026-12-23), and first check it adds something beyond it |
| B26 | 3 | blocked | Order-book depth at the exit | 2027-01-21 (with B10) | CPU | Exits have the largest measured ceiling and the model reaches about a tenth of it. Test whether recorded Kraken depth at the decision minute adds to 090's candle inputs. Extends B10, which looks at entries only |
| B17 | 4 | done | Memory tidy | — | CPU | Done 2026-12-21: two superseded November STATUS lines moved to the status-history hub; index 10.3 KB |
