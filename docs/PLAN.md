# Strategies Research Plan

_Updated 1 Jan 2027. Generated from [plan-page.html](plan-page.html) by `scripts/plan_md.py`; do not edit by hand._ [Full page](https://claude.ai/artifact/9YrA5xvamRP6o2gkH3dY7V).

Long-only crypto spot strategies on 15-minute candles, built on freqtrade. The reference book (cs_aro) trades a Bollinger-band-width rule and uses a neural model to size the stakes. US spot venues proved too thin for it to pay after costs, so the main line now moves the book to Kraken: candidate g03 runs in a dry-run bot, and execution with maker orders (E2) is the newest kept improvement. Every change is pre-registered, walk-forward tested on 2023-26 in two halves against random placebos, then confirmed on a blind fold of fresh data.

> [!NOTE]
> DRAFT PLAN, 16 Dec. The history, status and candidates are from the research log. The plan itself is a proposal until the owner settles three questions: (1) the end state (the cash floor, spec 077, is now the minimum): live trading with real money on Kraken, at what size and by when? (2) which track is the main line and which are side bets? (3) what result would stop or switch a track?

## Main line: a book worth running

| | Step | State | Notes |
|---|---|---|---|
| 072 | Kraken price test | done | The NNNC book transfers to Kraken candles (Nov). |
| 073 | Move the model to Kraken | done | g03 (label threshold 0.03) KEPT_STRONG on two seeds and 10 placebos: early 13.7 %/yr, late about break-even after taker fees (8 Dec). |
| f15 | First blind fold | done | Sep-Dec 2026: all3k PASS on binance.us; Kraken g03 FAIL (-24 %/yr taker, in a market down 34 %). |
| DRY | Kraken dry-run bot | **current** | g03 running since 7 Dec; width cut set to the causal 0.0944 on 16 Dec. First trade-by-trade comparison (19 Dec): all 6 trades match a 1-minute backtest; re-run as trades accumulate. |
| MK | Maker execution (E2) | done | Post-only entries with a taker fallback. KEPT on 15-minute candles, and again on 16 Dec simulated minute by minute: +2.0 / +1.7 %/yr over g03 (seed means; 15m had +1.0 / +4.6). |
| ◆ A | **Gate:** f16 blind fold (data ~Mar 2027) | | |
| LR | Live readiness | not started | Checklist: inputs computed live, warm-up within 720 candles, retraining cadence, wallet size. |
| ◆ B | **Gate:** Owner: real money? | | |
| LIVE | Live on Kraken, small stake | not started | Proposed end state (to be confirmed). |

## Goals for a book (since 16 Dec 2026)

| Goal | State | Notes |
|---|---|---|
| FLOOR: beat cash by 3 points, each half | **in progress** | Must. Excess over the 3-month T-bill rate of the same days >= 3 points a year in each half, net of all costs at the most realistic simulation, and on the blind folds. Floor = 8.03 %/yr early, 6.90 late. Kraken books pass early and miss late, except the two volatility-sized books (096 and the stronger 104), which pass both halves on seed means, provisionally; binance.us books pass, before live US costs. |
| RISK: 2022 loss <= 15 %, drawdown <= 25 % | **in progress** | Must. cs_aro 2022: -11.7 % (met), chained drawdown 27.1 % (misses by about 2 points). Fixing it needs new information, not more tuning. |
| AIM: 10 %/yr or more | **in progress** | Reported, not required. Replaced as the pass/fail bar on 16 Dec 2026 (spec 077). |
| CONSISTENCY: better in both halves | met | The rule for keeping any change: it beats its comparator in early (f00-f07) AND late (f08-f14). The floor judges whole books, not changes. |

## Needs the owner

**Settle the plan**

- Answer the three questions in the draft box: end state, main line, stop or switch rules. _(This page)_
- Turn on link sharing for this page if watchers should see the full version (docs/PLAN.md on GitHub shows the same content). _(README link)_

**Decisions coming up**

- Cost gate: when the live-depth recording is long enough (about 8 Jan), fit the cost model and restate all3k at realistic costs. _(036 / 053)_
- f16 blind fold data: Kraken f16 (7 Dec 2026 - 14 Feb 2027, pre-registered 19 Dec) built from Kraken trade prints, runnable from 15 Feb 2027; binance.us 057/056 f16 arms need data to 25 Jan. _(f16)_
- Kraken real wallet size and whether to go live. _(Live readiness item 7)_

## Claude does next

**Doing next**

- Kraken crash hold (082) KEPT: crash entries keep the -27 % backstop instead of the -5 % cut after 24 h. Its 2022 check (18 Dec): no Kraken book meets the 2022 risk goals, g03 included (g03 -30 %, H -48 %, drawdowns 38-50 %); neither bear switch fixes it. Option 1 (18 Dec): crash hold plus maker entries (HE2) KEPT at 1-minute detail, 15.1 / 6.4 %/yr. Option 3: quarter stakes while BTC is below its 200-day average (HE2 + S25) meets the 2022 risk goals (-13.5 %, drawdown 14 %) at 13.5 / 3.4 %/yr; the late half is 3.5 points short of the cash floor. Option 2: neither per-entry information (083) nor market-wide measures (084) improve on it. f15 check (19 Dec): HE2 + S25 -0.9 % vs g03 -5.6 % over 90 days. Next: the Kraken f16 blind fold from 15 Feb 2027. _(082 crash hold)_
- Keep this page in step with the research log after every verdict, and push. _(record-result skill)_

**When it arrives**

- Cost gate data: fit the cost model; restate all3k and cs_aro at live costs. _(≈ 8 Jan)_
- Dry-run trades: compare the bot's trades with a backtest of the same days. _(Live readiness item 6)_
- f16 data: blind fold of every kept candidate together (pre-registered rules). _(≈ Mar 2027)_

**Watch**

- Monthly live-depth check (cron, mid-month). _(053)_
- 053 depth-gate forward reading: about 30 losing trades needed. _(≈ May 2027)_

## Candidates waiting on fresh data

| Candidate | Venue | Last verdict | Next check |
|---|---|---|---|
| Longs and shorts together (122, NNNC_LongShort) | Binance global futures | CANDIDATE, provisional: 57.0 / 19.5 %/yr, 2022 +46.5 %. Cash floor MET: excess +52.0 / +15.6. Without October 2025 late is 6.8 %/yr | Paper forward test (123): preliminary look 5 Apr 2027, first reading 5 Jul 2027, final 5 Jan 2028 |
| HE2 + S25 + MX + stronger volatility tilt (104) | Kraken | KEPT, provisional: 25.1 / 11.2 %/yr vs 20.9 / 7.5 for the mild tilt (096); 2022 -11.1 to -11.7 %. Kraken floor MET on both seeds: excess +20.1 / +7.3 (1-minute). Nearly all of the late gain over 096 is the October 2025 crash | f16 (amendment 13) |
| HE2 + S25 + MX + volatility stake-up (096) | Kraken | KEPT, provisional: 20.9 / 7.5 %/yr vs 16.0 / 3.6 without it; 2022 -12.6 to -13.2 %. Kraken floor MET on seed means: excess +15.8 / +3.6 (1-minute); seed 2 alone misses it late | f16 (amendment 12) |
| all3k (cs_aro, stake up to the fillable cap) | binance.us | Top binance.us book (114 pp over f00-f14, both seeds); f15 PASS 9.99 pp vs cs_aro 2.34. binance.us floor MET (provisional) at 0.10 % fees: excess +34.9 / +16.6; NOT MET late at the Binance.US fees from 15 Jan 2027 (24.6 / 6.7 %/yr before spread) | Cost gate restatement; f16 |
| g03 (Kraken model, label threshold 0.03) | Kraken | KEPT_STRONG f00-f14 (early 13.7 / late -0.1 %/yr taker); f15 FAIL. Kraken floor NOT MET: excess +6.2 / -5.5 (1-minute) | Dry-run comparison; f16 |
| E2 maker entries on g03 | Kraken | KEPT on 15m and at 1m: +2.04 / +1.96 (seed 1), +1.94 / +1.53 (seed 2) %/yr over g03, both simulated minute by minute. Kraken floor NOT MET: excess +8.2 / -3.8 (1-minute) | f16 |
| 057 q90 entry | binance.us | Late PASS, early not significant | f16 (pre-registered) |
| 056 volatility-regime cascade | binance.us | Pre-registered for f16 | f16 |
| 054 depth sizer | binance.us | PASS, not blind (+12 pp vs w_free) | Needs a live depth source |

## Tracks

| Track | State | Notes |
|---|---|---|
| Kraken book | **in progress** | Main line (proposed). Passes the cash floor early, misses it late. The late gap is 13 crash stop-outs (-16 to -18 %/yr). Skipping crash entries, tightening the backstop (079), smaller crash stakes or a cap on open crash trades (080), delaying or tightening the first crash entries (081) all made both halves worse. Holding crash entries through the crash instead of cutting them at -5 % after 24 h (082) lifts the book to 15.0 / 5.4 %/yr: KEPT; the late half is still 1.5 points short of the cash floor. 2022 check: every Kraken book misses the 2022 risk goals (g03 -30 %, H -48 %); at the backtest's own 0.10 % fee g03's 2022 is -3 %, so Kraken fees are most of the loss. Adding maker entries to the crash hold (HE2, 1-minute detail) gives 15.1 / 6.4 %/yr, 0.5 points short of the late cash floor; 2022 at 1-minute detail: HE2 -48 %, g03 -47 %, maker entries alone -35 %. With quarter stakes while BTC is below its 200-day average (HE2 + S25): 2022 -13.5 %, drawdown 14 % (meets the risk goals), 13.5 / 3.4 %/yr. Maker exits (MX) lift that to 16.0 / 3.6 and a volatility stake-up (096) to 20.9 / 7.5 %/yr, over the cash floor in both halves on seed means; provisional until f16. Adding other liquid Kraken pairs (097) does not help late. |
| binance.us NNNC | open | Suspended until the cost gate opens (~8 Jan). all3k is the best book there; US depth is the limit. |
| Bear-market robustness | open | 2022 drawdown misses by ~2 points. Price-only fixes (profit lock, cascade cap, regime gates, DVOL, option flow) all failed; needs new information. |
| Better models | open | 058 forward-label harness: 103 + 5 cells, all MODEL_FAIL; on these inputs the model is close to a band-width sort. New inputs, not new architectures. |
| Live data recording | **in progress** | binance.us dry-run bot records order-book depth since 16 Oct; feeds the cost gate and the 053 forward reading. |

## How we got here

- **2021 - 2023 · Version 1:** A broad collection of freqtrade strategies (indicators, patterns, early ML).
- **Apr - Aug 2026 · Version 2 framework:** A common entry/exit framework; neural models on Apple Silicon (MLX); GANs to enlarge thin signal data (they did not improve P&L).
- **Sep 2026 · Walk-forward discipline:** 15-fold walk-forward harness, early/late halves, placebos; SimpleTrigger merged into NNNC; 24-hour stop grace adopted.
- **Oct 2026 · The width book:** The model check found the model behaves like a sort on Bollinger band width: a model-free width book became the bar to beat. cs_aro and all3k emerged as the reference books; live depth recording started.
- **Nov 2026 · Searching for new information:** Oracles, value-of-information screens, sizers, cross-venue, regime gates (043-076). Most failed; the conclusion was that US spot depth is the binding limit, which led to the Kraken price test.
- **Dec 2026 · Kraken:** g03 KEPT_STRONG; dry-run bot; first blind fold (f15); forward-label harness closed; stake downgrades dropped; maker execution E2 kept.

## Recent results

- **1 Jan:** Should the Kraken book hold volatile coins longer before selling? (130) No. Selling a day later costs 9.3 / 2.2 points a year early / late, and trailing the price costs 18.7 / 6.7. Prices do rise after such sales, but the book often buys the coin back and earns that rise anyway, so waiting mostly gives up its next trades.
- **31 Dec:** The same filter inside the combined long/short strategy (129): KEPT, provisional, but only just. It makes 57.9 / 19.9 %/yr early / late against 57.0 / 19.5 without it, and 42.4 % against 46.5 % in 2022. With the default long settings the late half gets slightly worse (39.3 against 40.0). The current version stays the main one and its paper forward test (123) is unchanged. The long/short study is now parked: no new work on it, and the paper forward tests already frozen keep their dates.
- **31 Dec:** The short rule does better when it skips the most volatile fifth of coins (128): KEPT, provisional. It makes 6.4 / 23.5 / 9.9 %/yr in 2020-21, early and late, against 2.3 / 21.0 / 9.4 without the filter, with smaller falls. The weak points: it gives up 3.4 points in 2022, the late gain is small, and in 2020-21 skipping random coins did as well. The paper forward tests stay as they are.
- **31 Dec:** Can the squeeze warning help the Kraken long trades? (127) Not proven: longs on squeeze-prone coins earn +0.31 / +1.24 points more a trade early / late, and prices rise about 2 points more in the day after such a coin is sold, but neither clearly beats chance in both halves. Open interest and long/short ratios on their own do worse than recent price movement. No backtest follows.
- **31 Dec:** Can short squeezes be seen coming? (126) Yes, partly: the riskiest fifth of days holds about half of them. But recent volatility already tells us that; open interest and long/short ratios add nothing. Skipping those days is not enough to make the simple shorts earn after costs (-0.26 / +0.11 % and -0.18 / -0.06 % a trade early / late), so no model is trained on shorts. 
- **30 Dec:** The Binance.US, NNMT and NNPredict width books are now one strategy each that anyone can train and run (125). They repeat all 76 recorded runs. With the numbers they learn themselves they make 51.3 / 20.0, 22.8 / 11.1 and 17.2 / 6.8 %/yr early / late at 0.1 % a side. That is too optimistic from 15 January 2027, when Binance.US raises its fees: the hand-set NNNC book then makes 24.6 / 6.7, just under the cash floor. It also lost 29.4 % in 2022, twice our limit. Kraken stays the main line.
- **29 Dec:** The best Kraken book is now one strategy that anyone can train and run (124, NNNC_Kraken). It repeats 3,784 of 3,790 recorded trades. With the numbers it learns itself it makes 24.6 / 8.6 %/yr early / late, against 25.1 / 11.2 with hand-set ones, and loses 10.4 % in 2022. The cash floor is met, but without October 2025 the late half is 6.0 %/yr, just under it. Building it uncovered a bug: a running dry-run bot read today's Bitcoin regime as not bear. Fixed; backtests are not affected.
- **29 Dec:** One strategy that trades both ways (122) is built and passes its pre-set test (candidate, provisional). It buys ten coins with the existing models and shorts thirty others by the short rule, in one wallet, on Binance global futures: +46.5 % in 2022, +57.0 / +19.5 %/yr early / late, largest fall 12.2 %. Longs alone made -3.0 % and 33.3 / 12.3. The weak point is the recent half: October 2025 gives about two thirds of it, and without that month it makes 6.8 %/yr, just under the floor. All these years were studied before, so only new days can confirm it. It is now frozen as a paper forward test (123, first reading July 2027).
- **29 Dec:** Should a short signal sell an open long? (121) Not as a general rule: it adds 8.2 points in 2022, costs 3.5 %/yr early and adds 1.2 late. It works like crash insurance, cutting the long book's drawdown from 17.7 to about 11 points, but 70 to 75 % of the longs it sells would have ended in profit. For the combined long/short class, separate coins for each side earn about the same as switching from long to short on one coin, with a smaller drawdown (21 against 25 points).
- **28 Dec:** The short rule in years it has never seen (119) passes its pre-set test, only just: +2.3 %/yr from June 2020 to December 2021, a bull market where random shorts typically lost 17 %/yr. It beats 90.5 % of random timings (90 needed). It is fragile: drawdown 29.5 points, and a loss if costs double. It is frozen as a paper forward test (120, first reading July 2027). Next: one combined long/short strategy class, backtests on Binance global only. Longs and shorts should trade different coins, because sharing coins takes away most of the shorts' recent profit.
- **28 Dec:** The short rule on coins it has never seen (118) LEANS: +21.0 / +9.4 %/yr early / late and +49.3 % in 2022 on 185 futures coins, delisted ones included, almost the same as on its original ten. It is not confirmed: in the late half, shorting at random moments did nearly as well, because these coins fell. Next, if accepted: the same rule on 2020 and 2021, dates it has never seen (B46). Nothing is built yet.
- **28 Dec:** A short's own label, guards and exits (117): the first shorting rule to pass its pre-set test (EDGE, provisional). Shorting coins that are already falling near their 7-day low, target 8 %, stop 4 %, no model, made +23.6 / +16.4 %/yr early / late and +52.4 % in 2022 on Binance futures. The late half is fragile: checking at other hours averages about 7.5 %/yr. Next, if accepted: the same rule on coins it has never seen (B45). Nothing is built yet.
- **28 Dec:** A long and short version of NNNC (B44), step 1 (116): the cheap check that said no to shorts does find the long edge we know exists, so its no stands. Picked long dips earn +0.62 / +0.98 % a trade early / late, against +0.28 / -0.13 % for all of them. Small linear and tree models sort long trades about as well as the neural one, so testing a short's own label, guards and exits can start with simple models.
- **27 Dec:** A model trained on short trades (115): the cheap check says NO_GO, so nothing is trained. Small models put shorts in slightly the right order, but the ones they pick do not earn after costs in both halves: rare losses of around 30 % cancel many small wins. The coin-type-by-regime rule (112) is frozen as a second paper forward test (114), first reading July 2027.
- **27 Dec:** One-day funding signal with fewer trades (113) NO_EDGE: keeping coins longer cut trading costs to a third, but the better version still made -3.3 / -0.5 %/yr early / late and +2.4 % in 2022. Of the shorting ideas only a model trained on short trades is left.
- **27 Dec:** Two more shorting screens on Binance futures. Coin type by regime (112), volatile coins while BTC is rising over 90 days and calm ones while it falls, is NOT_CONFIRMED: +25.3 / -0.4 %/yr early / late and -3.4 % in 2022 on coins ranked 31 to 60. Shorting crowded longs by funding rate (111): the weekly version LEANS but is flat late (+18.5 / +0.1 %/yr) and lost 13.8 % in 2022; the one-day version loses to its trading costs. Neither is built. 108's rule on its 10 coins is frozen as a forward test (110), first reading July 2027.
- **27 Dec:** Relative value on unseen coins (109) NOT_CONFIRMED: the 30-day rule from 108, unchanged, makes -6.5 / +5.5 %/yr early / late and -4.3 % in 2022 on 185 futures coins it had never seen, delisted ones included. The good result in 108 belonged to its 10 coins, so it is not built. Two shorting ideas are left to test: crowded longs and a model trained on shorts.
- **27 Dec:** Other shorting ideas (108, Binance futures screens): relative value, buying the 3 strongest of 10 coins and shorting the 3 weakest by 30-day return, LEANS: +25.9 / +35.5 %/yr early / late and +5.8 % in 2022 after costs. It is not enough yet: it deepens the long book's 2022 drawdown, a few months make most of the profit, and the latest 12 weeks lost 13 %. Slow trend shorts show NO_EDGE. Next, if accepted: the same rule on coins it has never seen.
- **26 Dec:** Volatile pairs (107) DROPPED: the 10 most volatile liquid Kraken pairs, with models retrained on the wider list, make 23.6 %/yr early but only 0.4 late, against 13.4 / 5.6 for the current 10. They beat all 10 random lists early and 5 of 10 late. Retraining changed little, because the model only sets stake sizes. The current pair list stays.
- **26 Dec:** Short side (106, Binance futures backtest) NO_EDGE: the main rules turned upside down, shorting sharp rallies, lose 16.9 % a year early and 30.6 % late, and 7.4 % in 2022. They lose before fees, and shorting at random times lost less: strong rallies in these coins tend to keep going. Other short ideas are still open.
- **26 Dec:** Binance global refresh (085, backtests only): the newer Kraken books now run on Binance global too. Volatility sizing carries over: the stronger version makes 43.9 / 23.7 %/yr there (25.1 / 11.2 on Kraken), with 2022 at -4.0 %. Maker exits do not help there, because Binance charges the same fee either way. Much of the recent half comes from the October 2025 crash.
- **26 Dec:** Crowd attention (105): does a jump in a coin's Wikipedia page views help pick entries? No. Skipping those entries loses 1.4 points a year early and 2.4 late; staking more on them does nothing early and is no better than chance late. Social-media mentions themselves could not be tested, for lack of a long history.
- **26 Dec:** Stronger volatility sizing (104) KEPT, provisional: stakes from 0 to 2 times normal instead of 0.5 to 1.5 make 25.1 / 11.2 %/yr against 20.9 / 7.5, on both seeds, beating 10 of 10 and 9 of 10 placebos; 10.4 late at measured order costs. 2022 loses 11 to 12 %, inside the risk goals. The early gain is broad, but nearly all of the late gain comes from the October 2025 crash, so only fresh data can confirm it.
- **25 Dec:** Cost-aware entries (103): skipping trades whose expected move is smaller than their cost does not help (early 20.9 to 12.2 %/yr, late 7.5 to 9.5). The forecast learned from 2022 is too gloomy, and it ranks trades no better than plain volatility, which the volatility-sized book already uses.
- **24 Dec:** Real order-book costs (102, part 1: 2025-26): market orders cost more than the 0.02 % we assume, because the book sends them in violent markets. Late half: 3.6 to 3.0 %/yr for the candidate, 7.5 to 6.7 with volatility sizing, just under the 6.9 floor. The size is uncertain (0.2 to 0.8 points). 2022 and the early half follow after 23 Jan.
- **24 Dec:** Loss-size feed (101): big dip losses are slightly foreseeable (4.7 % of dips after bad months, 3.7 % otherwise), but too weakly to size stakes with. Halving stakes on those days costs return in both halves, and as a bear switch 2022 falls to about -22 %. The candidate is unchanged.
- **24 Dec:** Our own regime feed (100): scoring every recent dip on 149 Kraken pairs does not tell whether the next dips will bounce, so it fails as a switch (2022 stays at -35 to -37 %). The useful finding: the crash-hold book wins 77 % of its trades in good and bad periods alike; 2022 was bad because its losers fell 11.5 % on average, against 4.3 to 6.5 % in 2023-26. The BTC 200-day average is a convention; anything from 150 to 300 days gives similar results. The candidate is unchanged.
- **24 Dec:** More bear markets (099): the plain width book on Kraken candles made money in all four BTC bears before 2022 (2018-19, late 2019, spring 2020, mid 2021; +1.5 to +2.8 points each) and lost 16.7 points in 2022. So 2022 is still the only hostile bear of five. Quarter stakes in bears cost a little in most of them and pay in a year like 2022. The dollar-index switch fails there, ETH activity leans the right way but is not resolved, and stablecoin supply cannot be tested. The candidate is unchanged.
- **24 Dec:** Cost levers (098, re-pricing only): on Kraken a wallet of about 25k is the best size. With fill limits on, the volatility stake-up book makes 22.2 / 8.0 %/yr there against 19.3 / 6.9 at 10k; above that, thin trading volume undoes the fee saving. Binance.US ends its near-zero fees on 15 January 2027: most of our pairs then start at 0.50 % maker / 0.90 % taker, where our backtests assume 0.10 %. On fees alone all3k drops from 39.9 / 20.4 to 24.6 / 6.7 %/yr and cs_aro to 9.0 / -1.0, below the late cash floor.
- **23 Dec:** Kraken volatility stake-up (096) KEPT, provisional: larger stakes on more volatile entries make 20.9 / 7.5 %/yr against 16.0 / 3.6, in both halves on both seeds, beating 10 of 10 and 9 of 10 random placebos; 2022 stays within the risk goals (-12.6 to -13.2 %). First book on Kraken candles over the cash floor in both halves on seed means. The late gain rests on a few trades and the idea came from the same data, so only f16 can confirm it.
- **23 Dec:** Kraken pair test (097): the liquid Kraken pairs we do not trade earned early (+16 to +18 %/yr) and lost late (-2 to -5). Nothing to select; the current 10 pairs stay.
- **19 Dec:** Kraken maker exits (086) KEPT on HE2 + S25: take-profit and time exits sell post-only one tick above the close, taker after 15 minutes if unfilled; 16.0 / 3.6 %/yr (was 13.5 / 3.4), 2022 still within the risk goals (-14.0 %), f15 -0.2 % (was -0.9 %). 85 % fill as maker; the 16 % that fall back sell 0.8 % below the close, which takes most of the late-half saving. The late half is still 3.3 points short of the cash floor. Candidate for f16: HE2 + S25 + MX. Kraken dry-run vs backtest: all 6 bot trades (8-19 Dec) match a 1-minute backtest, same entries, exits and reasons; the bot pays ~8 bp more on entry.
- **19 Dec:** Binance global comparison (085, backtests only): on Binance global prices and costs the Kraken candidate HE2 + S25 makes 32.6 / 12.1 %/yr (Kraken 13.5 / 3.4) and meets the 2022 risk goals (-7.4 %, drawdown 10 %); g03 31.1 / 14.5 (Kraken 11.3 / -1.6). Swapping costs on the same trades shows most of the Kraken gap is fees (g03: 16 of 20 points early, 28 of 32 in 2022). The binance.us books gain in the halves but lose heavily in 2022 there (cs_aro -31 %, all3k -55 %). Report: docs/BINANCE_GLOBAL.md, linked from the README; one command re-runs it as data arrives.
- **19 Dec:** Kraken market-wide regime screen (084): none of six market-wide measures (S&P 500 trend, VIX, dollar index, perpetual funding, stablecoin supply, Fear & Greed) separates 2022's bear from 2025-26's well enough to trade full size on benign bear days and still meet the 2022 risk goals. Closest: the dollar index (2022 -17 to -19 %, late half +3 points). HE2 + S25 goes to the f16 blind fold unchanged; f16 is pre-registered for 7 Dec 2026 - 14 Feb 2027 and can run from 15 Feb.
- **19 Dec:** Kraken candidate on f15 (Sep-Dec 2026, market -34 %), 1-minute detail: HE2 + S25 lost 0.9 % over the 90 days against g03's 5.6 % (drawdown 3.9 % vs 8 %); crash hold and maker entries alone each saved about half a point, quarter stakes on 200-day bear days did the rest. Not a blind test (g03's f15 loss was known); f16 (data to late Jan 2027) remains the blind check.
- **18 Dec:** Kraken crash-hold information screen (083): none of five non-price measures at the entry (funding rate, open-interest change, taker-buy share, perpetual premium, top-trader positioning) tells a crash entry worth holding from one that fails, in either half or in 2022. The value of holding is a market-regime effect, which the 200-day sizing already uses. HE2 + S25 stays the Kraken candidate.
- **18 Dec:** Kraken option 3 (082): trading at a quarter of normal size while BTC is below its 200-day average (HE2 + S25) is the first Kraken book to meet the 2022 risk goals: 2022 -13.5 % (drawdown 14 %), and 13.5 / 3.4 %/yr in 2023-26 (HE2 alone 15.1 / 6.4). Sizing everything down to the same 2022 loss would leave only 2.7 / -0.1 %/yr. The late half is now 3.5 points short of the cash floor. Next: information that tells recovering crash entries from failing ones.
- **18 Dec:** Kraken option 1 (082): holding crash entries plus maker entries (HE2) is the new Kraken candidate at 1-minute detail: 15.1 / 6.4 %/yr, beating crash hold alone (13.8 / 3.8) and maker entries alone (13.3 / 0.1) in both halves on both seeds. The late half is 0.5 points short of the cash floor. 2022 is still a heavy loss for every book at 1-minute detail (HE2 -48 to -49 %, maker entries alone -35 %). Next: smaller stakes in a sustained bear.
- **18 Dec:** Kraken 2022 check (082): g03 trained on 2023-26 and tested on 2022 loses 30 % (drawdown 38 %); holding crash entries (H) makes it 48 % (drawdown 49 %). Neither bear switch rescues the year: the 200-day switch is g03 in 2022, the 30-day drawdown switch loses as much as H. No Kraken book meets the 2022 risk goals. Most of g03's loss is fees (-3 % at 0.10 % per side).
- **17 Dec:** Kraken crash hold (082) KEPT: letting crash entries ride out the crash (no -5 % cut after the 24-hour grace window; the -27 % backstop and the book's own exits stay) gives 15.0 / 5.4 %/yr against g03's 13.7 / -0.1, in both halves on both seeds, and beats holding random trades in the late half (10 of 10). The late half still misses the cash floor by 1.5 points.
- **17 Dec:** Kraken crash-entry timing (081) DROPPED: waiting out the first hour of a crash, a -15 % backstop for entries in its first 2 hours, and both together all lost in both halves; the delay did worse than delaying random signals by the same amount. The first hour of a crash holds the edge.
- **16 Dec:** Kraken crash exposure (080) DROPPED: half stakes on crash entries and a cap of 3 open crash trades both lost in both halves and did worse than random cuts of the same size. The later entries in a crash are the best ones.
- **16 Dec:** Kraken crash guard (079) DROPPED: skipping new entries while the market falls (breadth or BTC) lost in both halves and to random removal of the same trades; a -15 % backstop lost too. Crash-time entries earn more than they lose.
- **16 Dec:** Kraken late-half breakdown: the extra 'dust' trades break even; the late half is lost to 13 crash stop-outs (Feb and Oct 2025) at the 24-hour grace backstop (-27 %), worth -16 to -18 %/yr. Without them late would be about +17 %/yr.
- **16 Dec:** Goals restated (spec 077): a book must beat cash (3-month T-bill) by 3 points a year in each half. Cash was 5.0 % early and 3.9 % late. Kraken g03 and E2 pass early, miss late; binance.us all3k, cs_aro and w_free pass before live US costs.
- **16 Dec:** E2 1-minute check KEPT: every bar simulated minute by minute on Kraken's 1-minute candles. Minute-level simulation costs every book 0.6-5.2 %/yr, but E2 still beats g03 in both halves on both seeds (+2.0 / +1.7 %/yr).
- **16 Dec:** Kraken dry-run width cut set to the causal 0.0944 (was 0.0784, one fold early).
- **15 Dec:** Maker execution: E2 (post-only entry, taker fallback) KEPT; E1, X, E2X DROPPED. Stake downgrades C, M, B DROPPED.
- **13 Dec:** f15 loss diagnostic: one week (23-29 Nov) of simultaneous entries hitting trailing stops made most of g03's loss; fees and spread $448.
- **11 Dec:** f15 blind fold: all3k PASS; cs_aro ties w_free; Kraken g03 FAIL.
- **10 Dec:** g03 + tree combined sizer DROPPED (tree better early, g03 better late).
- **8 Dec:** g03 confirmed on seed 2 with placebos: KEPT_STRONG.
- **7 Dec:** Kraken dry-run bot started (g03, 10 slots).

---

Rebuilt by Claude Code from docs/RESEARCH_LOG.md and the study folders after each verdict. Source: docs/plan-page.html (data block); docs/PLAN.md is generated from it. Figures are backtests at a 10,000 USD test wallet unless stated. Full record: [RESEARCH_LOG.md](RESEARCH_LOG.md).
