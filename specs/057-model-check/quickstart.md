# Quickstart: 057 model check

Validation guide: proves the check works end to end. Details of each table are in [data-model.md](data-model.md);
the commands are in [contracts/cli.md](contracts/cli.md); writing an adapter is in [contracts/adapter.md](contracts/adapter.md).

## Prerequisites

- In `user_data/strategies`, with the repo `.venv`; local 15m feathers for the plan's pairs (no downloads).
- The fold models are already trained (the check never trains). Check: every `model_dir` in the plan exists.
- `research/model_check/preregistration.json` (pass bar, eras per model, thresholds) is committed and clean.
- Nothing heavy is running (`ps` shows only the live bots); the inference step refuses otherwise.

## Scenario 1 — the instrument on a synthetic model (no MLX, seconds)

```
PYTHONPATH=.:evaluation ../../.venv/bin/python -m pytest research/model_check/tests -q
```

Expected: all pass, including
- a synthetic "model" equal to the target plus noise → MODEL_PASS;
- a synthetic model of pure noise → MODEL_FAIL with the null at chance;
- a deliberately broken scorer (labels shifted by one fold) → REFUSED_INSTRUMENT;
- a shared fixed input scaler → permitted with its shift reported; a shared non-scaler fitted artefact → fold VOID (XI 1.2.0);
- a causal input with a warm-up shorter than its window → `short_warmup` bars tagged and scored separately;
- two runs → byte-identical report.

## Scenario 2 — the first real card: NNPredict tgt_raw16

```
zsh -ic 'PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.model_check all --adapter nnpredict --plan tgt_raw16 --extra-plan tgt_raw16_f15'
```

Expected:
- `research/model_check/runs/nnpredict__NNP_TGT_RAW16__tgt_raw16/` holds `predictions/f02..f14.parquet`,
  `report.json`, `card.md`;
- the card's instrument section is all pass (else the verdict is REFUSED_INSTRUMENT and names the failed check);
- the states section shows rank IC with CIs for `bbw_hi=False` and `bbw_hi=True` in each era — the answer to the
  056 label question;
- f15 appears only in a separate "already-read fold" block; f16 does not appear;
- the instrument section lists the shared fixed input scaler (permitted, XI 1.2.0) with its per-fold shift, SHORT_HISTORY on f02, and the warm-up parity shares;
- the card shows the re-score wall time (< 10 min, SC-001).

Re-score without inference (must take minutes and give an identical card):

```
PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.model_check score --adapter nnpredict --plan tgt_raw16 --extra-plan tgt_raw16_f15
PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.model_check card  --adapter nnpredict --plan tgt_raw16 --extra-plan tgt_raw16_f15
```

## Scenario 3 — a model the repo has never seen (the guide's worked example)

Follow `docs/MODEL_CHECK.md` → "Add your own model". It adds `research/model_check/adapters/example_ridge.py`
for a minimal ridge-regressor strategy and runs Scenario 2's command with `--adapter example_ridge`.

Expected: a card is produced, and `git diff --stat research/model_check/core` is empty (only the adapter was added).

## Scenario 4 — optional diagnostics (NNNC / NNMT references)

```
zsh -ic '... -m research.model_check all --adapter nnnc --plan <cs_aro model plan>'
zsh -ic '... -m research.model_check all --adapter nnmt --plan <NNMT_LR_RI plan>'
```

Expected: one card per model (NNMT: one verdict per head). These are model checks only; NNNC strategy research
stays suspended.
