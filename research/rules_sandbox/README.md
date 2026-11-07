# Post-model rules sandbox

Screens entry gates, caps, sizers and exit variants on **fixed model scores**, with no freqtrade: one rule over 15 folds and 3 seeds takes about 23 seconds. Spec and design: `specs/042-rules-sandbox/`.

**A screen is never a verdict.** It only earns a freqtrade confirmation, following [PROMOTION.md](PROMOTION.md). Adoption is the user's decision.

## How close it is to freqtrade

Against existing walk-forward records, with tolerances frozen before the comparison ([verification.md](verification.md)):

| Class | Rating | Largest half-gain error |
|---|---|---|
| Gate | VERIFIED | 0.01 pp |
| Exit | VERIFIED | 0.02 pp |
| Held-pair add | VERIFIED | 0.05 pp |
| Sizer | VERIFIED | 0.18 pp |
| Cap (rate cap, seed average) | VERIFIED | 0.55 pp |

Every row matches at least 99.2% of trades, with fold wallets within 0.42 pp. The replay fixes were found on those rows, so seed 3 was held out afterwards: `mt2brc_s3` vs `mt2b_s3` matches 99.7%, wallets within 0.08 pp, gains -0.26 / +2.69 vs freqtrade -0.32 / +2.69 ([verification_holdout.json](verification_holdout.json)). Each fix is in [replay_fixes.json](replay_fixes.json) with its freqtrade mechanism.

The cap has also been checked on NNNC, on a freqtrade arm run after the rating froze: 99.9% trade match, wallets within 0.07 pp, gains -9.24 / +1.04 vs freqtrade -9.29 / +1.04 ([nnnc_first_uses.md](nnnc_first_uses.md)).

**Not modelled:** all3k stake-to-fill and partial fills (they wait on the 036 cost model), and rules that change a model or its training.

## Use

Run from `user_data/strategies`, with `PYTHONPATH=.:evaluation ../../.venv/bin/python -m` before each command.

```bash
research.rules_sandbox.screen --rule volreg_gate                    # default book by rule kind
research.rules_sandbox.screen --book mt2b --rule rate_cap --seeds 1,2,3
research.rules_sandbox.screen --rules-tried                         # state this in any confirmation
research.rules_sandbox.screen --mark-near-miss <log line id>
```

Exit codes: 0 pass, 1 fail, 2 refused, 3 inert, 4 cannot pass (fewer than 2 seeds), 5 inconclusive or missing. Each screen appends one line to `screening_log.jsonl`.

To add a rule, register it in `rules.py`: a pure function of a `Context`, returning an `Effect`, naming the columns it reads in `needs`. It takes no pair-specific parameter. Every screen runs `check_lookahead` first and refuses a rule whose output on earlier bars changes when later bars are removed.

## What lives where

| Item | Where | Committed |
|---|---|---|
| Existing score tables | `research/nnnc_framework/signals`, `research/bear2022/tables` | No (7.5 GB) |
| New tables, bars, weights, runs | `user_data/data/rules_sandbox/` | No |
| Table manifest (provenance, hash, summaries) | `manifest.json` | Yes |
| Book snapshots (what each arm actually ran) | `books/` | Yes |
| Test fixture (ARO f00, four pairs) | `fixtures/` | Yes |
| Tolerances | `verification_preregistration.json` | Yes, frozen |

To rebuild on a new machine: `cache build-bars`, `cache tr-weights --root transition_v2 --plan mt2b`, `cache tr-weights --root transition_v2_y22 --plan y22b`, then `zsh research/rules_sandbox/score_chain.sh` (inference, one MLX job at a time; about 10 minutes). Tables need the local weights; if those are lost, only retraining brings them back.

## Tests

```bash
PYTHONPATH=.:evaluation ../../.venv/bin/python -m pytest research/rules_sandbox/tests -q
```

They pass from a clean checkout with no tables or weights, using the fixture.
