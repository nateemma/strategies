# From a sandbox screen to an adopted rule

A screen is not a claim. It only earns a confirmation run. A rule becomes a finding through the freqtrade walk-forward below, and it is adopted only if the user decides so.

## 1. A screen passes, or the user sends a near-miss

A pass means the `judge_one` PASS rule on every cached seed, with at least 2 seeds. If the rule's class is UNVERIFIED, each half gain must also exceed the class's measured gain error (FR-031).

To send a near-miss anyway, record the decision. It is a new log line, and the original stays as it was:

```bash
PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.rules_sandbox.screen --mark-near-miss <log line id>
```

## 2. Pre-register before any confirmation run

Commit a `preregistration.json` beside the rule's research, holding:

- the rule and its exact values
- the 15 folds, the early (f00-f07) and late (f08-f14) split, and the arm and control tags
- the pass condition: `research/rules_sandbox/screen_rule.json` (the `judge_one` rule), unchanged
- the number of rules screened on these folds: `python -m research.rules_sandbox.screen --rules-tried`

`research/nnnc_switches/judge.py::refusals` refuses records older than the pre-registration commit, and values that differ from what was frozen.

## 3. Build the arm

Add the rule as a declared class attribute, off by default, on a strategy class under `NNNC/` or `NNMT/`, with its own plan in `evaluation/folds/`. Merge parameter dictionaries from the parent, and add no pair-specific code. Put any new attribute in `MODEL_KEY_IGNORED`, so the arm reuses the control's weights.

## 4. Confirm on freqtrade

Run the arm one plan at a time; one MLX job at a time; never touch pids 2661 or 41849.

```bash
PYTHONPATH=.:evaluation ../../.venv/bin/python -m evaluation.run_folds --plan evaluation/folds/plan_<arm>.json
```

| Check | Requirement |
|---|---|
| Verdict | `judge_one` on the freqtrade records, 15 folds, early and late |
| Seed | Seed 2 before any claim |
| Small deltas | A delta under 1 pp also needs paired runs at further seeds (same-seed reruns are bit-identical; constitution gate 5) |
| Liveness | Downstream counts show the rule changed trades; an unchanged arm is INERT, a defect and not a null result |
| Distant era | Descriptive 2022 where models for it exist. Otherwise the result is labelled **PROVISIONAL** and is not recorded as a finding until a distant-era run exists (constitution gate 2) |
| Forward window | Descriptive run on bars after f14, where a model covers them, or a statement that none does. It does not change PASS or FAIL (FR-032) |
| Selection | State the number of rules screened on these folds |
| Sandbox gap | Compare the freqtrade gain with the screen's gain. If it differs by more than the verification tolerance, record that in `verification.md`; it may mean a replay fix |

## 5. Models

A rule confirmed on NNNC is claimed for NNNC only. No claim is made for NNMT until it is checked on NNMT, and the reverse.

## 6. Promote, only if the user adopts it

1. Add it to `utils/EntryFramework.py` as a declared switch, off by default, validated at class creation like `HELD_PAIR_ADD` and `REVERSION_REGIME_GATE`. `Framework/` stays the NN base and gets no rule code.
2. Add its names to `MODEL_KEY_IGNORED`, and run `Framework/tests/test_model_key_audit.py`.
3. Run the byte-identical regression on existing arms with the switch off: `trades_hash` must match the records on 15 of 15 folds (`research/rules_sandbox/bytecheck.py`).
4. A strategy turning it on is a separate, explicit commit, on the user's decision.
