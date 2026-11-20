# Forward-label discovery and value screen (059)

Spec and design: `specs/059-label-discovery/`. Pre-registration: [preregistration.json](preregistration.json).

**What it answers.** For an input set: which combinations of the future price path are predictable from it (and
whether anything is predictable once forward volatility is taken out), and for each candidate label, whether the
skill a cheap learner can reach is above the skill the label's trades need to pay after costs. CPU-only and light
(2 threads, `nice`); it runs beside a GPU trainer. Nothing is adopted: a feasible label is a candidate for a 058
harness cell or a backtested arm.

## The pieces

| step | module | what it does |
|---|---|---|
| future statistics | `future.py` | per bar, statistics of bars t+1 … t+h only (returns, excursions, realised vol, range, barrier first-touch, cross-sectional rank, market-relative return); perturbation leak check |
| input sets | `inputs.py`, `builtin.py` | causal base tables, trailing summaries (current, mean, change over 16 / 64 / 256 bars), coverage; wide sets get per-fold de-duplication and PCA |
| proposal | `propose.py` | ridge CCA between inputs and the future block, per fold, out-of-sample strength with day-block CIs, raw and volatility-partialled; controls |
| labels | `labels.py` | grid kinds, state conditioning, proposed-label rule, label-kind leak check |
| achievable skill | `skill.py` | logistic + HGB (057 tree) per label × set, purged walk-forward folds, own AUC (class 2 vs rest), return AUC, top decile / width-book filter value |
| required skill | `oracle.py` | AUC-matched degraded oracle; long-only entries, or a w_free width-book filter; break-even AUC |
| verdict | `verdict.py`, `report.py` | early test vs break-even under Holm; late confirmation; ranked map and summary |

## Commands

From `user_data/strategies`, prefix `PYTHONPATH=.:evaluation ../../.venv/bin/python -m`:

```bash
research.fld build --sets aro24        # future stats + leak checks; set causality + coverage -> results/checks.json
research.fld controls                   # CCA positive / null, oracle calibration (every later step needs these)
research.fld propose --set aro24        # -> results/propose/aro24.json ("beyond volatility?")
research.fld skill --era early --sets aro24
research.fld oracle --era early
research.fld verdict --era early        # -> results/verdict_early.json: COMMIT it before reading the late era
research.fld skill --era late --sets aro24 && research.fld oracle --era late && research.fld verdict --era late
research.fld report                     # -> results/summary.md
research.fld status
```

Exit codes: 0 ok, 1 check failed, 2 refused (controls not passed, early verdict not committed, memory floor), 5
incomplete.

## Registering your own input set or label kind

```python
from research.fld.registry import register_input_set, register_label_kind
from research.fld.labels import _three

# builder(pair, ohlcv) -> DataFrame(date, <columns>), causal in ohlcv (perturbation + truncation checked)
register_input_set("my_set", builder=lambda pair, px: my_columns(pair, px), summary={"windows": (16, 64, 256)})

# fn(F, h, **params) -> int8 0 / 1 / 2 (-1 unknown); F holds the future statistics and the state columns;
# class 2 is the scored (long / high-volatility) class
register_label_kind("my_kind", lambda F, h, **p: _three(F[f"ret_{h}"] > 0, F[f"ret_{h}"] < 0, F[f"ret_{h}"].notna()),
                    type="direction")
```

A label kind that reads anything before the bar except `sigma96` (or a declared state mask) fails
`labels.leak_check`; an input set that reads a later bar fails `inputs.causal_check`. Both are refused.

## Reading the report

- **beyond volatility**: TRUE only if a volatility-partialled canonical pair is above chance in both eras.
- **own AUC [lo] vs break-even**: the early-era test; `p Holm` is across every scored cell.
- **break-even 0.50**: random long entries already pay in that era (drift); the cell still needs skill
  significantly above 0.50.
- **late realised**: the learner's own top-decile net (direction) or width-book filter value (volatility); it must
  be > 0 for a late confirmation.

## Pitfalls found while building it

- A real zero-volume candle is not a gap: thin binanceus pairs have 20–52% of them. Gaps are candles absent from
  the data file.
- Volatility is predictable in ways a naive null keeps: more than 90 days of memory, pair identity (a volatile pair
  vs a quiet one), and intraday seasonality. The CCA null therefore draws random rows of any pair and any time.
