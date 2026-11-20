# Data model: Forward-label discovery and value screen (059)

## FutureStat

| field | meaning |
|---|---|
| `name` | e.g. `ret_48`, `mae_16`, `rv_96`, `bfirst_48_k2`, `xs_rank_16`, `mkt_rel_8` |
| `kind` | `ret` / `mfe` / `mae` / `rv` / `rng` / `bfirst` / `xs_rank` / `mkt_rel` |
| `h` | horizon in bars (future window t+1 … t+h) |
| `uses_past` | declared trailing quantity (`sigma96` for σ-scaled kinds, else none) |
| `leak_check` | `{forward_reach, past_reach, changed_before_window, pass}` from the perturbation test |

Table `cache/future/<code hash>/<PAIR>.parquet`: `date`, one float32 column per stat (NaN = unknown: fewer than h
future bars, or the window contains a gap bar).

## InputSet

| field | meaning |
|---|---|
| `name` | registry key (`aro24`, `raw8`, …, `depth053`) |
| `builder` | callable(pair) → frame of causal columns, or a Provider strategy class |
| `columns` | base columns |
| `summary` | trailing summary declaration (`windows=(16, 64, 256)`, `stats=("mean", "change")`, `pca_k` if > 40 cols) |
| `coverage` | first / last date per pair; per-fold covered flag (≥ 80% test, ≥ 50% train bars) |
| `causal_check` | `{pass, first_changed_before_k}` |

Table `cache/inputs/<set>__<hash>/<PAIR>.parquet`: `date`, `volume`, base and summary columns (unscaled; PCA and
scaling are per fold).

## Label

| field | meaning |
|---|---|
| `name` | e.g. `dir_vs_k1_h48_all`, `vol_up_h16_all`, `cca_aro24_p1` |
| `kind` / `h` / `params` | grid kind, horizon, thresholds |
| `state` | `all` / `low_bbw` / `burst` (rows outside the state are unknown) |
| `type` | `direction` (entry valuation) or `volatility` (width-book valuation) |
| `source` | `grid` or `proposed:<set>:<pair index>` |

Values: 3-class int (0 / 1 / 2, −1 unknown) or binary (0 / 1, −1 unknown).

## Proposal (per input set, per run raw | volpartial)

`results/propose/<set>.json`: per fold the CCA weights' summary, per pair k ∈ 1..4: `strength` per era {value, ci},
`ret_corr` per era {value, ci}, `loadings` (future stat → weight, f02-aligned), `stability` (mean |corr| of aligned
loadings across folds); controls block (positive recovered, null at chance).

## Cell (label × input set)

`cache/cells/<label>__<set>__<hash>/<fold>.json` (per learner): rows, class shares, own AUC, return AUC, top-decile
net bp. `results/skill_<era>.parquet`: one row per (label, set, learner, era) with values and CIs.

## OracleCurve (per label)

`results/oracle/<label>.json`: per target AUC: value (mean net bp per trade or paired filter value), trades / day,
CI; `perfect_value`; `break_even_auc` {value, ci} or `no_ceiling` / `insufficient_events`; valuation used.

## Verdict

`results/verdict_early.json` (committed before the late read) and `results/verdict.json`: per cell `{achievable
(best learner, lower CI), break_even, p_holm, early: pass|fail, late: confirm|fail|unread, status}` with `status` ∈
{`feasible`, `not_feasible`, `no_ceiling`, `insufficient_events`, `not_covered`}.

## Summary

`results/summary.md`: per input set (coverage, beyond-volatility answer, feasible labels, paired Δ vs price-only),
the ranked feasibility table, and the named next lever with its evidence.

## Pre-registration

`research/fld/preregistration.json`: folds, eras, statistics list, input sets, summary rule, CCA λ and k, grid,
states, learners, oracle grid and seeds, valuations, cost, coverage thresholds, Holm α, verdict rule, controls and
their pass conditions. Committed before any result; amendments dated and only before the results they affect.
