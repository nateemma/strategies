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

**Studies judged on f00–f14 since this backlog started (multiple-testing count): 0.** A KEPT stays provisional until
a blind fold (f16 from 2027-02-15) confirms it.

## Questions for the owner

None open.

## Digest

- **2026-12-21** Backlog started. 090 arm runner (3 arms + 20 placebos) on placebo 7/20. Started B03 (look-back audit for HE2+S25+MX) and B07 (literature review), both read/write only. B07 done: build only after B05 shows information; B05 now includes a volatility-alone control.

## Items

| id | P | state | title | blocked_by | res | next |
|---|---|---|---|---|---|---|
| B01 | 1 | running | 090 exit-decision arm: verdict and record | `run_arm.sh` | CPU | When the runner ends: read the log; instrument fail → diagnose from trade keys, amend before P&L; else read `research/exit_dec/out/arm_verdict.json`, record (research log, memory, spec T010), secret scan, push |
| B02 | 1 | blocked | 090 f16 amendment + live path note (spec T011, T012) | B01 KEPT | CPU | Only for a KEPT arm: amend `research/kraken_hold/preregistration.json` before 2027-02-15 with frozen model hashes; write `research/exit_dec/LIVE_PATH.md` + parity check |
| B03 | 1 | running (claimed 2026-12-21 12:10) | Kraken live readiness | — | CPU | Checklist was written for g03; the bot still runs g03, the candidate is HE2+S25+MX. Look-back audit (item 3) for HE2+S25+MX in progress → add a status section + gap list to `research/venue_kraken/LIVE_READINESS.md` |
| B04 | 2 | ready | Anomaly: training diagnostics | — | GPU | Per-phase loss and gradient-norm logging, NaN/divergence checks in the GAN phase of `Anomaly/NNGANomalyClassifierMLX.py`; count training failures over folds × seeds; rewrite `README_Anomaly.md` to describe the code |
| B05 | 2 | blocked | Anomaly: value screen (spec) | B04 | CPU | Spec + pre-registration: anomaly score as one extra fact on the Kraken book (as 083/090), vs no-training baselines (robust z-score, shrinkage Mahalanobis, kNN distance, Isolation Forest, matrix profile), a **realised-volatility-alone control** (most anomaly scores on price data are volatility proxies) and a random score, both halves; see `research/literature/anomaly_arch.md` |
| B06 | 3 | blocked | Anomaly on today's harness | B05 PASS | GPU | Fold plans, model key, Kraken costs, vs HE2+S25+MX, both halves, placebos |
| B07 | 3 | done | Anomaly: architecture literature review | — | CPU | Done 2026-12-21: `research/literature/anomaly_arch.md`. Build order if B05 shows information: conv/patch autoencoder → Deep SAD on that encoder → USAD with a conv encoder |
| B08 | 2 | ready | Short side / BTC-perpetual hedge (Binance global) | — | CPU, DATA | Public Binance archive: perp klines + funding 2022–2026; screen a hedge or short sleeve in BTC 200-day bear days on the 085 Binance global book; 2022 risk goal + both halves |
| B09 | 2 | ready | On-chain information screen | — | CPU, DATA | Find free daily on-chain history 2022–2026 (exchange flows, stablecoin supply); screen as regime/sizer facts on HE2+S25+MX as 083/084 did; truncation test |
| B10 | 3 | ready | Order-book feature screen | — | CPU | Inventory the depth recordings (`research/live_pnl/depth_recorder*`, Kraken pairs file) — coverage vs trades; if enough, screen depth imbalance/spread at entry as facts |
| B11 | 3 | ready | Kraken pair universe | — | CPU | Re-run 070's method on Kraken: candidate pairs by Kraken liquidity and fees; selected vs current vs random, both halves |
| B12 | 1 | blocked | f16 blind fold | 2027-02-15 | GPU, CPU | Run amendments 6–10 of `research/kraken_hold/preregistration.json` (incl. 090 CUT HAX); then T028 shadow outcomes |
| B13 | 1 | blocked | 036 cost model + restate books | `research/live_pnl/gate.json` opens (~2027-01-08) | CPU | Fit the cost model; restate cs_aro / all3k / Kraken books at realistic cost |
| B14 | 3 | blocked | Monthly live-depth check (January) | 2027-01-14 | CPU | Check whether the monthly run needs a fresh OK; if so → needs-you; the December cron only covers Dec 14–20 |
| B15 | 3 | ready | MX shadow outcomes refresh | — | CPU | Re-run `research/exit_pot/run_shadow.sh` weekly as the dry-run bot adds exits (reads a DB copy only) |
| B16 | 4 | ready | TF GAN parity with MLX | — | CPU | Sync TF WGAN/CTAB/MT variants to the MLX fixes (memory: TF-MLX parity backlog) |
| B17 | 4 | ready | Memory tidy | — | CPU | Mark superseded STATUS lines in project memory as history; keep MEMORY.md < 12 KB |
