# Data model: 090

## Decision (`out/labels.csv`, one row per base decision trade per seed)

| field | meaning |
|---|---|
| id | `<point>_<period>_<seed>_<PAIR>_<open yyyymmddThhmm>` (unique) |
| point | TP / TIME / CUT |
| period, era, seed, fold_id, pair, open_date | the base trade (era: early / late / 2022 / f15) |
| reason | base exit reason |
| t | decision minute (R1) |
| exit_net, hold_net | base net and matched rule-off net ($, 086/089 Kraken net) |
| exit_close, hold_close | close times of the two |
| blocked_ids, blocked_net | same-pair base trades opening in [exit_close, hold_close) and their net sum |
| label | hold_net − exit_net − blocked_net |
| stake | base stake ($) |
| known_at | max(exit_close, hold_close, blocked closes): when the outcome is fully known |
| matched | False → excluded (counted) |

Validation: ids unique; `matched` rows reproduce 089's pair-consistent bound (R7).

## Feature row (`out/features.csv`, keyed by id)

Pair candle returns `p_ret_1/5/15/60/240`, ranges `p_rng_15/60`; BTC `b_ret_15/60/240`; state `ret_now`, `age_h`,
`peak_ret`, `from_peak`, `is_1d` (TIME), `crash`, `bear`. `trunc_ok` per row where tested.

## Screen result (`out/screen.json`)

Per point → per model (`logit`, `tree3`, `tree2`, `candle`, `state`, `logit_2fit`) → per seed → per fold: n, fitted
(bool), train_n, train_pos, hold_share, train_hold_share, gain_usd; per half: gain_pts, hold_share; placebo gains
(10) and rank; share of the 089 ceiling; conditions; verdict PASS / STOP.
