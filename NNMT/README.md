# NNMT — multi-task neural-network strategies

NNMT is the strategy family whose model predicts several things at once instead of just "buy / hold / sell".
It began as a way to get a more general, less over-fitted model. It has since become the test bed for two
questions:

1. can the model's extra heads make NNNC's trades better (the **sizer** work), and
2. can NNMT be a good strategy **on its own**, with entries from triple-barrier labels instead of NNNC's gbb label
   (the **NNMT2** work)?

> **ARO** — the name used all over this page — is NNNC's reference model, `NNNC/NNNC_A_Raw_Open.py` ("**A**
> **R**aw, **O**pen"): a bare LSTM (`LSTM_RAW`) trained on the gbb_path label from 24 indicators, run at the
> guards-**open**, threshold-0.80 operating point. Its p(buy) is the score in `cs_aro`, its operating point is the
> one NNMT models run at, and `w_aro` takes its width cut from ARO's entry count. Its walk-forward plan is
> `evaluation/folds/plan_wf_aro_b030.json`; its signal tables are `ARO_fNN` in `research/nnnc_framework/signals/`.

This page is the human guide: what was tried, in what order, what it found, and a key to the classes. The
detailed numbers live in `research/nnmt/report.md` (feature 040) and `research/nnmt2/report.md` (feature 041).
Everything below is **PROVISIONAL**: one market era (2023-26), mostly one training seed, and nothing in this
family has been adopted for live trading.

---

## At a glance (2026-11-04)

| Question | Current answer |
|---|---|
| Default NNMT model | `NNMT_MLX` = `NNMT_LR_RI`: one shared LSTM on 24 indicators + 8 raw price inputs, a small head per task |
| Does multi-task training help? | No evidence. A trading-head-only twin does as well |
| Do the auxiliary heads (regime, risk, …) help trading? | They learn their own targets, but none ranks trades usefully. Don't use them |
| Best NNMT standalone so far | `mt2b`: NNMT2 with a **binary** gbb trade / no-trade head, 52.3 pp = **14.2%/yr** (early 19.4, late 8.2) |
| Most consistent NNMT standalone | `mt2tevo` (triple-barrier heads, EV-ranked, mt2b's exits): 40.6 pp = **11.0%/yr, 11.5 early / 10.5 late**, the only NNMT run above 10%/yr in both halves. It FAILs its pre-registered test vs `mt2b` (early half lower) |
| Do triple-barrier entries beat gbb entries? | No. MT2T, MT2F (floored barrier), MT2W (loss weighted by barrier size) and two early-gap fixes all FAIL vs `mt2b` |
| Bear market (2022)? | Descriptive check, models trained on 2023-26: `mt2b` **−52%** over 2022 (worst quarter −30%, drawdown 40%); ARO −8%; equal-weight buy-and-hold −99% (quarterly sum). `mt2tevo` −53%, the same. The label oracles make +269% / +372%. The models do find 2022's setups; they also fire 2.3× as often and their non-setup entries lose more (`research/bear2022/miss.json`) |
| Any bear-market fix adopted? | **No.** Nothing passed its pre-registered walk-forward rule. Near-miss: the rate cap, three seeds: 13.2%/yr vs 13.7 uncapped, 2022 −32.5% vs −51.3%. Below. |
| Best NNMT sizer for NNNC's trades | `cs_nnmt2d` 57.6 pp, still below NNNC's own sizer `cs_aro` 59.9 (not a significant gap) |
| Next | Post-model rules sandbox (`research/rules_sandbox/BRIEF.md`), then GARCH and other screens in it. Not started: a 48-bar-return direction label; MT2D seed 2; MT2D × ARO composite |

---

## Vocabulary you need first

Most of this work is judged on the same walk-forward harness and against the same few yardsticks.

**Walk-forward folds.** 15 folds, `f00`–`f14`. Each trains on everything from 2021-01 up to the fold's start and
tests on the next 90 days. "Early" = f00–f07, "late" = f08–f14. An edge has to show in **both** halves.

**What the profit numbers mean ("pp").** Each fold is a separate backtest that starts from a fresh **10,000 USDT**
wallet (`config/config_wf.json`: 900 USDT stake, at most 10 open trades, 0.1% fee each side; no slippage model
yet). A fold's result is its profit as a % of that 10,000 (`wallet_profit_pct`), and a quoted figure is the
**sum over the 15 test windows**, not a compounded return. The windows cover:

| | folds | test period | days | years |
|---|---|---|---:|---:|
| all | f00–f14 | 2023-01-01 → 2026-09-07 | 1,345 | 3.68 |
| early | f00–f07 | 2023-01-01 → 2024-12-21 | 720 | 1.97 |
| late | f08–f14 | 2024-12-21 → 2026-09-07 | 625 | 1.71 |

So **divide a 15-fold figure by 3.68 for a simple yearly rate.** Examples:

| run | 15-fold pp | ≈ per year | on a 10,000 USDT wallet |
|---|---:|---:|---:|
| `mt2b` (best NNMT standalone) | 52.31 | 14.2% | ≈ +1,420 USDT / yr |
| — its early half | 38.26 | 19.4% | ≈ +1,940 USDT / yr |
| — its late half | 14.06 | 8.2% | ≈ +820 USDT / yr |
| `mt2tevo` (most consistent NNMT) | 40.64 | 11.0% (11.5 early / 10.5 late) | ≈ +1,100 USDT / yr |
| `cs_aro` (NNNC reference sizer) | 59.95 | 16.3% | ≈ +1,630 USDT / yr |
| `w_aro` (width book) | 51.44 | 14.0% | ≈ +1,400 USDT / yr |

These are backtest figures before slippage. The live cost model (`research/live_pnl`) has not been applied yet.

**Standalone run.** The strategy's own model decides entries. Tags like `mt`, `mt_lr_ri_g24`, `mt2b` are
standalone NNMT runs (records in `regime/arms/<tag>_fNN_FNN.json`).

**Operating point.** Which gates sit in front of the model. NNMT originally had a chain of entry guards (rvol,
ATR, ADX, band width, …). They turned out to decide almost every entry, so the model barely mattered (the
model-decided share of entries was 0.001). Since feature 040, NNMT models run at ARO's operating point
(`_nnmt_operating_point.py`): guards opened, model threshold 0.80. **The model decides the entries.**

### Books

A **book** is just the set of trades a rule produces. It is *not* an order book: no order-book data is used.

- **gbb trigger.** NNNC's entry rule: a Bollinger-band reversion setup, which is also the source of NNNC's
  `gbb_path` training label.
- **Width book (`w_aro`).** In 2026-10 we found that, among gbb-eligible bars, NNNC's model mostly sorts by
  Bollinger-band **width**. A model-free book (gbb rule + "band width above a cut") matched all four NNNC model
  books. So the width book became the baseline every model has to beat. `w_aro` takes its cut from the ARO
  model's entry count. It has 930 trades and makes **51.44 pp**.
- **`w_free`** is the model-free version (cut from a trailing 90-day width quantile), **57.37 pp**. It became the
  width yardstick for new NNNC work on 2026-10-25. The NNMT sizer studies kept `w_aro` so they stayed
  comparable with each other.

### Sizers

A **sizer** keeps a book's trades exactly as they are and changes only **how much is staked** on each one. That
way, a score is judged on whether it ranks trades well, without also changing which trades happen.

The design used everywhere here, named after `cs_aro` ("control sizer, ARO"):

- entries = the width book (`w_aro`), unchanged;
- on each entry, read a score. If it is at or above the fold's threshold, stake **1.333×**, otherwise **0.667×**;
- the threshold is set on each fold's **validation tail** (the end of its training window, never test data) so
  that half the entries "agree". With a 50/50 split the two stakes average 1×, so capital use matches the width book.

| Sizer | Score | 15-fold pp | Note |
|---|---|---:|---|
| `w_aro` | none (all 1×) | 51.44 | the unsized book |
| **`cs_aro`** | NNNC's ARO model p(buy) | **59.95** | the bar every NNMT sizer was pre-registered against |
| `cs_aro_tr`, `cs_free`, `cs_free_tr` | ARO, + regime-transition scaler / on `w_free`'s book | 65.4 / 67.2 / 76.1 | later NNNC references (not used as NNMT bars) |
| `NNMT_LR_RI_CS` | NNMT trading head p(buy) | 59.3 / 54.4 | seed 1 passed, seed 2 failed |
| `cs_nnmt2` | NNMT2 signal head, fixed-% triple barrier | 53.85 | FAIL vs `cs_aro` |
| `cs_nnmt2a` | NNMT2 signal head, ATR barrier, 3-class | 55.38 | FAIL vs `cs_aro`, PASS vs `w_aro` |
| `cs_nnmt2b` | as 2a + binary trading head as input | 51.70 | FAIL vs both |
| **`cs_nnmt2d`** | direction-only head + trading input | **57.62** | FAIL vs `cs_aro` (−2.3 pp, not significant), PASS vs `w_aro` |
| `cs_nnmt2e` | direction-only head, no trading input | 54.89 | FAIL vs `cs_aro` |

A sizer arm is an NNNC strategy (`NNNC/NNNC_CS_<X>.py`) that reads a per-bar score table written by
`research/head_sizer/signals.py`. NNMT only supplies the score.

**How a verdict is reached.** Each arm has a pre-registration, committed before any of its results exist. The
verdict comes from `judge_one` (`research/nnnc_switches/judge.py`):

- **PASS** needs a gain in both halves, a paired bootstrap that is not significantly worse, and risk (Sharpe,
  max drawdown) that is not worse;
- a margin under 1 pp in either half makes a PASS **INCONCLUSIVE** until a second seed confirms it;
- any PASS stays PROVISIONAL until a seed-2 repeat.

---

## History

### 1. A multi-task model (2026-04 → 2026-06)

The idea: predict six related labels from one network, so that balancing them acts as a regulariser and gives a
more general model. The labels are trading (sell / hold / buy, the gbb_path label), regime, risk, momentum, flow
and profit.

- Built TensorFlow and MLX factories with 14 architectures (`NNMTClassifier.py`, `NNMTClassifierMLX.py`).
- Added multi-task GAN augmentation (CTAB-GAN+ `NNMT_CGP*`, WGAN-GP `NNMT_WGAN*`, DDPM `NNMT_DDPM*`). The
  repo-wide verdict on GANs: augmentation does not improve P&L.
- `BaseNNMTStrategy` was folded into `NNMTStrategy` (2026-06-12).

### 2. Diagnosis: the guards were deciding (2026-09)

- **Task ablations and head balancing** (`NNMT_MLX_noflow`, `_nomom`, `_norisk`, `_tronly`, `_trprofit`, …): no
  combination of heads was distinguishable. The model was squeezed out of both entry and exit decisions.
- **Operating-point study** (feature 005, `regime/NNMT_OPERATING_POINT.md`): with the guards on, even a perfect
  entry signal (`NNMT_Oracle`) was worth less than no model at all (`NNMT_NoModel`). Model, label and GAN work
  was foreclosed at that gate. The one positive result was on the exit side.

### 3. Parity, a simpler model and the head study (feature 040, 2026-10)

- **Framework port.** `NNMTStrategy` now shares NNNC's entry framework (`EntryFrameworkMixin`). It is
  trade-identical to the old NNMT on 15/15 folds.
- **Baseline as it was:** `mt` = 21.0 pp (guard-decided).
- **Operating point opened** (guards off, model threshold 0.80) and a plain shared-LSTM model selected:
  `NNMT_LR_RI`, on 24 indicators + raw8 (`_nnmt_inputs.py`). Since 2026-10-26 it **is** `NNMT_MLX`. The old
  Conv+LSTM network is `NNMT_MLX_Conv`.
- **Adopted NNMT defaults (2026-10-24):**
  - 24 h stop-loss grace: `mt_lr_ri_g24`, 40.9 / 42.2 pp on two seeds, versus 9.5 at 2.6 h;
  - the regime-transition exposure scaler `tr_scale`: 44.9 / 49.5 on NNMT.

  The late half is still about break-even. Old records are pinned to the old values through `_pre_g24.py`
  (`*_PreG24`, `*_PreTR` classes).
- **Auxiliary heads.** Each beats its persistence baseline (it learns), but none ranks width-book trades (it
  isn't relevant to trading). A trading-head-only twin (`NNMT_LR_RI_TR`) showed no benefit from multi-task
  training.
- **Heads as an entry veto on NNMT's own trades.** The heads-trained model's P(profit) ranked trades
  (`NNMT_LR_RI_G24_HDP`), but a model-free twin vetoing on low ATR (`NNMT_LR_RI_G24_ATRV`) did better and passed
  on both seeds. It is a candidate NNMT entry filter.
- **Vol-expansion heads** (`NNMT_LR_RI_VX`, `_vx_labels.py`): binary "will price move ≥ k×ATR within H bars",
  for H = 8 … 192. These learn well (AUC 0.66–0.76) and led directly to NNMT2.

### 4. NNMT2: binary heads and triple-barrier labels (feature 041, 2026-11)

**Why.** The gbb label is very learnable but is NNNC's rule in disguise. Triple-barrier labels ("does price hit
+x before −x within N bars?") describe a trade more directly. But as one tri-state head (up / timeout / down)
they had learned poorly. NNMT2 splits the problem into **binary** heads.

**Architecture** (`NNMT2Strategy.py`, `NNMT2_LR_RI.py`):

- **No shared trunk:** each head has its own LSTM (`ClassifierTypeMLX.LSTM_HEADS`). Heads are declared in
  `HEAD_SPECS`.
- **A stacked `signal` head** reads the five vx heads' probabilities through a stop-gradient. Its own loss never
  trains them, but their training-row outputs are in-sample, which is a known risk.
- **The checkpoint epoch** is picked by `val_signal_mcc`.

**As a sizer for NNNC's trades** (the table above). The ATR-scaled barrier (±4×ATR, 48 bars; MT2A) was roughly
neutral against the fixed-% barrier (MT2). The useful finding is an **interaction**:

| | 3-class signal head | direction-only head (up/down, timeouts masked) |
|---|---:|---:|
| no trading input | 55.38 (MT2A) | 54.89 (MT2E) |
| binary gbb p(trade) as input | 51.70 (MT2B) | **57.62 (MT2D)** |

The direction-only head only works when p(trade) supplies the "will it move" part, which it cannot learn itself
because timeouts are masked out of its loss.

**As its own strategy** (standalone sums, not yet judged):

| run | entries from | total | early | late |
|---|---|---:|---:|---:|
| `mt_lr_ri_g24` | 3-class gbb head | 40.86 | 43.22 | −2.35 |
| `mt2` / `mt2a` / `mt2e` | 3-class gbb head | 32–36 | 35–39 | −3 to −1 |
| **`mt2b`** | **binary** gbb head, p(trade) ≥ 0.80 | **52.31** | 38.26 | **+14.06** |
| `mt2d` | binary gbb head | 46.05 | 40.92 | +5.13 |

Making the gbb head binary is the first change that made NNMT's late half clearly positive.

**Triple-barrier entries (MT2T and follow-ups, 2026-11-03 → 04).** Hypothesis: entries from triple-barrier
labels make a better NNMT than entries from gbb. Entries come from two binary barrier heads:

- **`hit`:** will a ±4×ATR barrier be reached within 48 bars? It reads the vx heads only.
- **`signal`:** given a hit, up or down? This is MT2D's head, reading the vx heads plus p(trade).
- **The score:** p(hit) × p(up), or the **expected value** EV = p(hit) × (2·p(up) − 1) × w − cost, where w is the
  barrier width. The threshold is picked on each fold's validation tail so every arm enters on the same share of
  bars as MT2B (`research/nnmt2/pick_mt2t.py`).
- **The bar:** beat `mt2b` with `judge_one`, pre-registered per study (`research/nnmt2/<study>/preregistration.json`).

| run | what changed | 15-fold pp | %/yr (early / late) | verdict vs `mt2b` |
|---|---|---:|---|---|
| `mt2b` | (the bar) | 52.31 | 14.2 (19.4 / 8.2) | — |
| `mt2tr` | MT2T, p(hit) × p(up), mt2b's exits | −25.85 | −7.0 | FAIL |
| `mt2tev` | MT2T, EV-ranked, exits at the label's own barriers | 35.21 | 9.6 (12.2 / 6.5) | FAIL |
| **`mt2tevo`** | MT2T, EV-ranked, mt2b's exits | **40.64** | **11.0 (11.5 / 10.5)** | FAIL (early −15.6, late +3.9) |
| `mt2fevo` | MT2F: barrier floored at 2% | 32.17 | 8.7 (11.0 / 6.2) | FAIL |
| `mt2wevo` | MT2W: direction loss weighted by barrier size | 23.37 | 6.3 (5.6 / 7.3) | FAIL |
| `mt2wev` | MT2W, barrier exits | 35.88 | 9.7 (9.8 / 9.7) | FAIL |
| `mt2wcap` | mt2wevo with the EV barrier capped at 3% | 13.80 | 3.8 | FAIL (vs mt2wevo too) |
| `mt2wspk` | mt2wevo with a volatility-spike veto | −2.81 | −0.8 | FAIL (vs mt2wevo too) |

What it found:

- **EV ranking is the lever.** On the same weights and exits it adds 66 pp over p(hit) × p(up) (`mt2tevo` vs `mt2tr`).
- **The gap to `mt2b` is the early half** (2023-24), concentrated in f00, f01 and f04 (`research/nnmt2/early_gap.py`).
  It is not the barrier floor, the loss weighting, wide barriers or volatility spikes: each fix aimed at those
  lowered P&L. The late half (2025-26) is as good as or better than `mt2b`'s in most EV arms.
- Every arm passed its instrument check (thresholds loaded, no entry below threshold or on a vetoed bar, barrier
  exits replayed 99.97%+).

**Bear market: 2022 check** (`research/bear2022/`, descriptive only). 2022 is training data in the walk-forward,
so the 2023-26 models never trade it. To look anyway, `mt2b` and ARO were each trained once on 2023-01-02 →
2026-09-07 (including `mt2b`'s transition stand-in, fitted on the same window into `saved_data/transition_v2_y22/`)
and tested on the four 2022 quarters. The models have seen the future, so this is not a verdict.

| | Q1 | Q2 (LUNA, 3AC) | Q3 | Q4 (FTX) | 2022 | 2023-26 %/yr |
|---|---:|---:|---:|---:|---:|---:|
| equal-weight buy-and-hold | −13.6 | −63.4 | +6.6 | −28.4 | −98.7 (sum) | |
| `mt2b` | −6.7 | −29.6 | −3.0 | −13.1 | **−52.5** | 14.2 |
| `mt2tevo` | −6.9 | −28.5 | −5.9 | −12.0 | **−53.2** | 11.0 |
| ARO | +1.5 | −5.0 | −2.1 | −2.0 | **−7.6** | 11.6 |
| `mt2b` label oracle | +97.2 | +83.9 | +49.4 | +38.6 | +269 | 138 |
| ARO label oracle | +131.2 | +123.2 | +65.2 | +52.1 | +372 | 179 |

- **Neither does `mt2tevo`** (−53.2%, threshold picked on its own 2025-26 validation tail): the most consistent run
  is no more bear-robust than `mt2b`; its trade counts per quarter match `mt2b`'s.
- **`mt2b` does not survive a bear market** as trained: it loses half the wallet's value over the year (max drawdown
  40% in Q2). ARO, which trades far less, loses 8%.
- **The label still works in a bear market.** Its oracles (entries where the gbb_path label is a true BUY, everything
  else unchanged) make more in 2022 than their 2023-26 rate, so the setups exist; the models trained on 2023-26 do
  not find them.
- **Why: not missed setups** (`research/bear2022/miss.json`). In 2022 `mt2b` ranks the oracle's setups about as well
  as in the walk-forward (AUC 0.90 vs 0.93) and catches more of them (46% vs ~30%). But its whole score distribution
  shifts up, so the fixed 0.80 threshold fires on 11% of bars (4.8% walk-forward). About half its entries are on a
  setup in every era; on-setup entries earn +2.3% per trade as usual, while off-setup entries lose −2.7% (−1.6 to −1.9
  walk-forward), with twice the hard-stop share. Candidate fixes: a rate-matched threshold, a bear-regime entry gate,
  a volatility-scaled hard stop.
- **Three fixes, pre-registered** (`research/bear2022/fixes_*.json`, post-model on mt2b's weights; NNMT/_bear_fixes.py).
  All five steps FAIL the walk-forward rule; 2022 is the descriptive readout.

  | arm | %/yr (early / late) | down-market folds pp | 2022 | 2022 max DD |
  |---|---:|---:|---:|---:|
  | `mt2b` | 14.2 (19.4 / 8.2) | +3.6 | −52.5 | 40.1 |
  | rate cap (rc) | 14.1 (18.9 / 8.6) | +4.6 | **−28.3** | 29.3 |
  | BTC bear gate (bg) | 6.7 (12.7 / −0.1) | −5.9 | −2.6 | 6.7 |
  | high-vol grace stop (hv) | 8.4 (14.7 / 1.1) | −6.5 | −58.8 | 42.3 |
  | rc + bg | 8.6 (12.5 / 4.0) | −2.6 | +0.8 | 6.7 |
  | rc + bg + hv | 8.4 (13.0 / 3.0) | −2.2 | −1.4 | 6.6 |

  On seed 1 the rate cap costs nothing in the walk-forward (paired p 0.96) and nearly halves the 2022 loss (seeds 2
  and 3 below); the bear gate
  removes it but halves the walk-forward return (WORSENED); the tighter high-vol stop loses everywhere.
- **Round 2 + seed 2** (`research/bear2022/fixes2_*.json`, `fixes_s2_*.json`, pre-registered). All FAIL.

  | arm | %/yr (early / late) | down-market folds pp | 2022 | 2022 max DD | verdict |
  |---|---:|---:|---:|---:|---|
  | rc + BTC crash gate (BtcRegimeGate crash mode) | 6.7 (12.6 / −0.2) | −11.3 | −33.8 | 40.2 | FAIL vs rc, WORSENED p 0.006 |
  | rc at half rate | 12.8 (17.7 / 7.1) | +8.5 | −33.9 | 26.3 | FAIL vs mt2b, −3.5 / −1.9, p 0.70 |
  | `mt2b` seed 2 | 15.2 (21.0 / 8.5) | −0.5 | −45.5 | 36.1 | control |
  | rc seed 2 | 13.2 (16.6 / 9.2) | +0.1 | −39.3 | 34.4 | FAIL vs mt2b s2, −8.7 / +1.2, p 0.43 |

  On seed 2 the rate cap's 2022 gain shrinks (−45.5 → −39.3, vs −52.5 → −28.3 on seed 1) and its early
  half costs 8.7 pp (n.s.): seed 1's "neutral walk-forward" does not replicate.
- **Rate cap on the seed-1 + seed-2 average** (`research/bear2022/fixes_e12_*.json`, pre-registered;
  `SeedEnsembleMixin` averages every head over both seeds' weights; rate = the average's own tail rate,
  `rates_e12.py`, which reproduced both seeds' committed rates and tables exactly). FAIL.

  | arm | %/yr (early / late) | down-market folds pp | 2022 | 2022 max DD | verdict |
  |---|---:|---:|---:|---:|---|
  | `mt2b` average (e12) | 15.3 (21.5 / 8.1) | +1.6 | −53.7 | 38.0 | control; vs seed 1 +4.1 / −0.2, vs seed 2 +1.0 / −0.7 (n.s.) |
  | rc on the average | 11.0 (14.6 / 6.8) | −1.6 | −43.3 | 30.7 | FAIL vs e12, −13.6 / −2.2, p 0.12 |

  Averaging does not steady the cap: its early cost is the largest of the three (f04 −7.5, f07 −3.4,
  f03 −2.3 pp) and the 2022 gain (+10.3) sits between the seeds'.
- **Rate cap seed 3** (`research/bear2022/fixes_s3_*.json`, pre-registered; rates by `rates_s2.py --seed 3`). FAIL
  on the rule (early gain −0.3 < +1 pp), but the cleanest of the three seeds.

  | arm | %/yr (early / late) | down-market folds pp | 2022 | 2022 max DD | verdict |
  |---|---:|---:|---:|---:|---|
  | `mt2b` seed 3 | 11.6 (17.5 / 4.8) | +1.2 | −56.0 | 42.5 | control; vs seed 1 −3.7 / −5.8, vs seed 2 −6.8 / −6.3 (n.s.) |
  | rc seed 3 | 12.3 (17.4 / 6.4) | +0.2 | −30.0 | 34.6 | FAIL vs mt2b s3, −0.3 / +2.7, p 0.85 |

  Three seeds, rc minus uncapped: early −1.1 / −8.7 / −0.3 pp (0 of 3 ≥ 0), late +0.6 / +1.2 / +2.7
  (3 of 3), 2022 +24.1 / +6.3 / +26.1 (3 of 3). Seed 2's early cost is the outlier.
- **Cross-sectional rank cap, three seeds** (`research/bear2022/fixes_xr_*.json`, pre-registered; `RankCapMixin`:
  an entry needs fewer than K other pairs with a higher p(trade) on its bar; backtest-only as written). FAIL on every
  part of the rule (K = 2): 0 of 3 seeds pass, seed 3 WORSENED, mean gains −10.8 / −6.0.

  | K = 2 vs uncapped | seed 1 | seed 2 | seed 3 | mean |
  |---|---:|---:|---:|---:|
  | early pp | −9.4 | −7.8 | −15.3 | −10.8 |
  | late pp | −5.7 | −4.3 | −7.9 | −6.0 |
  | 2022 pp | +17.6 | +18.3 | +16.2 | +17.4 |

  Its 2022 gain is steadier across seeds than the rate cap's (+24.1 / +6.3 / +26.1, mean +18.8) but costs far more in
  the walk-forward: three-seed mean 33.6 pp vs rate cap 48.5 vs uncapped 50.4, for about the same mean 2022 (−34.0 vs
  −32.5 vs −51.3). K = 1 (descriptive): 2022 +31.5 / +39.2 / +34.5, walk-forward WORSENED on all seeds.
- **A/B: training with vs without 2022** (`research/bear2022/ab_*.json`, pre-registered, `mt2bn22` = mt2b with
  2021-12-30..2022-12-31 dropped from every fold's training rows). **NO CLEAR EFFECT**: without 2022 makes 64.59 pp
  (17.5%/yr; early 25.9, late 7.9) vs 52.31 (14.2%/yr; 19.4 / 8.2). The early gain (+12.8 pp) is mostly one fold
  (f03, +11.9); late −0.5; paired p 0.49. Down-market folds +6.7 vs +3.6 pp, worst fold −1.6 vs −5.1. Dropping 2022
  does not hurt; there is no evidence it helps either.

---

## NNMT_Width: the width book, ready to train and run

`NNMT_Width` is `NNMT_LR_RI_CS` (the width book sized by NNMT's own p(buy)) with its band-width cut and agree threshold learned in training, so it can be
trained on any dates. Backtests on a fixed 10,000 wallet, mean of two training seeds:

| | Early (2023-24), a year | Late (2025 to September 2026), a year |
|---|---|---|
| Learned | +22.8 % | +11.1 % |
| Hand-set | +18.4 % | +12.0 % |
| Cash (3-month US T-bills) | 5.0 % | 3.9 % |

- **Binance.US raises its fees on 15 January 2027.** These figures use 0.10 % a side. We have not worked this book out at the new ones (0.50 / 0.90 %
  maker / taker for most altcoins at small volumes); the NNNC book lost about 15 / 14 points a year to them, and this one starts lower.
- 2022 was not tested: no models of this book exist for it. Provisional, like everything on this page.

Run everything from the freqtrade folder, with this repository in `user_data/strategies`. The model needs an Apple Silicon Mac (MLX). `no_api.json` turns
off freqtrade's web interface, whose login is empty in the settings file; leave it out once you have set your own.

```
export PYTHONPATH=user_data/strategies

# 1. candles (BTC/USDT is needed by the stake scaler, although it is not traded)
freqtrade download-data -c user_data/strategies/config/config_wf.json -c user_data/strategies/config/no_api.json -p BTC/USDT ZEC/USDT XRP/USDT SOL/USDT LINK/USDT NEAR/USDT AAVE/USDT AVAX/USDT LTC/USDT BCH/USDT DOT/USDT --timeframes 15m --timerange 20210101-

# 2. scalers, once; keep an existing saved_data/main_scaler.pkl, as replacing it invalidates every model trained with it
freqtrade backtesting -c user_data/strategies/config/config_wf.json -c user_data/strategies/config/no_api.json --strategy-path user_data/strategies/Framework --strategy CreateScalers --timerange 20210101-20260101

# 3. train: the first backtest trains the model and saves calibration.json beside it. Its printed profit means nothing
freqtrade backtesting -c user_data/strategies/config/config_wf.json -c user_data/strategies/config/no_api.json --strategy-path user_data/strategies/NNMT --strategy NNMT_Width --timerange 20210101-20260101

# 4. fit the stake scaler's small model. The date must be at least a day before the first candle you test or trade
(cd user_data/strategies && PYTHONPATH=.:evaluation:NNNC:utils python -m research.nnmt.transition fit --cutoff 20251231 --root transition_v2 --source history)

# 5. test on later candles
freqtrade backtesting -c user_data/strategies/config/config_wf.json -c user_data/strategies/config/no_api.json --strategy-path user_data/strategies/NNMT --strategy NNMT_Width --timerange 20260101-

# 6. dry run (never trains)
freqtrade trade --dry-run -c user_data/strategies/config/config_wf.json -c user_data/strategies/config/no_api.json --strategy-path user_data/strategies/NNMT --strategy NNMT_Width --db-url sqlite:///tradesv3.nnmt_width.sqlite
```

We ran all steps but the download in a clean copy (trained on 2023 to 2025), and the dry run for a few minutes only.

Step 4 is particular to NNMT: its stakes also follow a small "regime transition" model, which must be older than the candles it scores. The training run goes
without it, as it does not affect the learned numbers. Without step 4 the test stops with an error that names the command. Study 125 (`specs/125-learned-width-numbers/`, `research/width_learned/`).

---

## Key to the main classes

There are about 770 files here. About 650 of them are **generated fold classes** (`<TAG>_fNN.py`, e.g.
`MT2B_f08`, `NNMT_LR_RI_G24_f03_s2`): one per fold, pinned to its training window and seed. Never edit those;
`evaluation/run_folds.py` writes them from a plan in `evaluation/folds/plan_*.json`.

### Family bases and infrastructure

| File | What it is |
|---|---|
| `NNMTStrategy.py` | Family base: the six-task label dict, multi-task pipeline, exits, defaults (24 h grace, `tr_scale`) |
| `NNMTClassifierMLX.py` / `NNMTClassifier.py` / `NNMTClassifierTF.py` | Model factories (MLX = production on Apple Silicon; TF/Keras for other hosts) |
| `NNMT2Strategy.py` | NNMT2 base: heads from `HEAD_SPECS`, one LSTM each; the aux tasks are written as neutral |
| `_nnmt_inputs.py` | Input sets (24 indicators, raw8, both) |
| `_nnmt_operating_point.py` | ARO's operating point: guards open, threshold 0.80 |
| `_vx_labels.py` | Vol-expansion (move / no-move) labels |
| `_regime_state.py` | Regime-state retarget; also the masked one-hot (label −1 → no loss) the direction heads use |
| `_transition.py`, `_head_veto.py`, `_stake_weight.py` | Transition-label retarget; per-fold entry veto; unit stake for post-model scalers |
| `_pre_g24.py` | Pins pre-2026-10-24 defaults on old record classes |

### NNMT (six-task) models

| Class | What it is |
|---|---|
| **`NNMT_MLX`** = `NNMT_LR_RI` | The default: plain shared LSTM, 24 indicators + raw8, at the operating point |
| `NNMT_MLX_Conv` | The pre-2026-10-26 network (Conv preamble + LSTM, guards on) |
| `NNMT_LR`, `NNMT_LR_Raw`, `NNMT_Raw`, `NNMT_LS`, `NNMT_MLX_OP` | 040 model / input / architecture variants |
| `NNMT_LR_RI_TF` | TensorFlow twin of `NNMT_LR_RI` |
| `NNMT_LR_RI_AH` | Every auxiliary head trained (the "heads" model for the head studies) |
| `NNMT_LR_RI_VX` | Aux heads retargeted to the vol-expansion ladder |

### 040 arms on `NNMT_LR_RI`

| Class | Arm |
|---|---|
| `_G24` | 24 h stop-loss grace (adopted) |
| `_TRS*`, `_TR*` | `tr_scale` exposure scaler; `_TR` = trading-head-only twin; `_TRH96`/`_TRH672` transition cells |
| `_GATE`, `_HPA`, `_TP` | gbb gate, held-pair add, ATR take-profit: none adopted |
| `_CS`, `_CS2`, `_WB` | p(buy) sizer on the width book (seed 1 / 2); width-book identity twin |
| `_RG`, `_RGM` | Regime-state heads |
| `_G24_HDP`, `_G24_ATRV` | Entry veto by P(profit) of the heads model; model-free ATR veto (candidate filter) |

### NNMT2 models (feature 041)

| Class | Folds | Signal head | Trading head | Entries |
|---|---|---|---|---|
| `NNMT2_LR_RI` | MT2 | 3-class, fixed-% barrier | 3-class gbb | gbb head |
| `NNMT2_LR_RI_TBA` | MT2A | 3-class, ±4×ATR barrier | 3-class gbb | gbb head |
| `NNMT2_LR_RI_TBA_BT` | MT2B | 3-class, ATR + p(trade) input | **binary** gbb | p(trade) ≥ 0.80 |
| `NNMT2_LR_RI_TBA_BT_DIR` | MT2D | **direction-only**, + p(trade) | binary gbb | p(trade) ≥ 0.80 |
| `NNMT2_LR_RI_TBA_DIR` | MT2E | direction-only, no trading input | 3-class gbb | gbb head |
| **`NNMT2_LR_RI_TBE`** | MT2T | direction-only + p(trade), **plus a `hit` head** | binary gbb | **p(hit) × p(up) ≥ per-fold threshold** |
| `NNMT2_LR_RI_TBF` | MT2F | as TBE, both barrier labels floored at 2% | binary gbb | as TBE |
| `NNMT2_LR_RI_TBW` | MT2W | as TBE, direction loss weighted by barrier size | binary gbb | as TBE |

Post-model entry and exit variants share their parent's weights (same model key):

| Suffix | What it does |
|---|---|
| `_EVO` | EV-ranked entries, the parent's own exits (`EVEntryMixin`, `NNMT2_LR_RI_TBE_EV.py`) |
| `_EV` | EV-ranked entries, exits at the label's own barriers (`_barrier_exits.py`) |
| `_EVC`, `_EVS` | `_EVO` plus a 3% cap on the EV barrier term / a volatility-spike veto (mt2wfix) |
| `_ORA` | label oracle: entries on the true gbb_path BUY label (`utils/LabelOracle.py`, a lookahead ceiling) |
| `_Y22` | 2022 check: reads the transition stand-in fitted on 2023-26 only |
| `_RC`, `_BG`, `_HV`, `_RCH`, `_RCCG`, stacks | bear2022 fixes: rate cap, BTC bear gate, high-vol stop, half-rate cap, crash gate (`_bear_fixes.py`). None adopted |
| `_E12` | every head averaged over seeds 1 and 2 (`SeedEnsembleMixin`) |
| `_XR`, `_XR1`, `_XR99` | cross-sectional rank cap at K = 2 / 1 / null (`RankCapMixin`, backtest-only). Failed |

Every NNMT2 model also has the five vx heads (vx8 … vx192) feeding its barrier heads.

### Diagnostics, ablations and older variants

| Class | What it is |
|---|---|
| `NNMT_Oracle*`, `NNMT_Ora_*` | Lookahead ceilings: the training label used as the entry signal |
| `NNMT_NoModel` | Guard chain alone, model bypassed |
| `NNMT_MLX_tronly`, `_trprofit`, `_noflow`, `_nomom`, `_norisk`, `_profit`, `_ctrl` | 2026-09 task ablations |
| `NNMT_Band*`, `NNMT_Cap*`, `NNMT_Lbl02_*`, `NNMT_Path_*`, `NNMT_Ctl_*`, `NNMT_RvL02` | Older band / cap / label / seed studies |
| `NNMT_CGP*`, `NNMT_WGAN*`, `NNMT_DDPM*` | GAN-augmented variants (no P&L benefit) |
| `NNMT_MLX_MultiLSTM`, `_MultiAttention`, `_Transformer`, `NNMT_MLX_Base` | Older architecture variants |

---

## Working on NNMT

- **Model keys.** Weights are found by a hash of everything that shapes them (`Framework/ModelKey.py`). Put new
  label methods in `MODEL_KEY_METHODS` and new label attributes in `MODEL_KEY_ATTRIBUTES`; post-model settings
  (thresholds, guards, exits) don't change the key, so a variant that only changes those reuses its base's
  weights. Evaluation is strict: a missing model is an error, never a silent retrain.
- **Param dicts merge from the parent** (`{**Parent.X, ...}`). A fresh dict silently drops the parent's keys.
- **Adding a variant:** subclass the closest class, override only what changes, add a test in `tests/`, then
  write a plan and train with `evaluation/run_folds.py`. Pre-register the verdict rule before any result exists.
- **NNMT2 heads:** declare them in `HEAD_SPECS` (classes, target class, input heads, horizon, k) and their class
  names in `HEAD_CLASSES`. Head probabilities appear in the dataframe as `%p_<head>_<class>`.
- **One trainer at a time** on this machine (MLX memory).

### Six-task label format (NNMT)

```python
{
    "trading":  one_hot,  # (N, 3) sell / hold / buy   -- gbb_path
    "regime":   one_hot,  # (N, 3) bear / sideways / bull
    "risk":     one_hot,  # (N, 3) low / normal / high
    "momentum": one_hot,  # (N, 3) negative / stable / positive
    "flow":     one_hot,  # (N, 3) decrease / neutral / increase
    "profit":   one_hot,  # (N, 3) loss / neutral / profit
}
```

NNMT2 uses the same dict shape, keyed by its `HEAD_SPECS` heads (binary heads are `(N, 2)`; an all-zero row
means "no label" and carries no loss).

## Further reading

- `research/nnmt/report.md`: feature 040 in full (parity, models, heads, transition).
- `research/nnmt2/report.md`: feature 041 in full (NNMT2, every sizer arm, the 2×2).
- `regime/NNMT_OPERATING_POINT.md`: the 2026-09 headroom study.
- `research/control_sizer/report.md`: where the `cs_aro` sizer design comes from.
- `research/model_calibration/findings.md`: the "model ≈ band-width sort" finding behind the width book.
