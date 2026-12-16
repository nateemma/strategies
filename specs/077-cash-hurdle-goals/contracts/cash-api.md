# Contract: research/cash_hurdle/cash.py

Run from `user_data/strategies` with `PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.cash_hurdle.cash <cmd>`.

## Functions

- `rates() -> pandas.Series` — daily rate (percent / yr) indexed by calendar date, blanks and weekends carried forward,
  from the first to the last published date.
- `cash_pct(start, end) -> float` — mean rate over calendar days `[start, end)`; raises `CoverageError` if `end - 1 day`
  is after the last published date or `start` before the first.
- `half_periods() -> dict` — `{"early": (start, end), "late": (start, end)}` from the walk-forward plan's fold dates.
- `add_floor(book_pct: dict, periods: dict | None = None, basis: str = "", provisional: str | None = None) -> dict` —
  `book_pct` maps period name -> %/yr (default periods = the halves); returns the `cash_floor` block of the data model.
- `MARGIN = 3.0`

## CLI

- `manifest` — (re)write `dtb3.json` from `dtb3_raw.csv` (provenance, coverage, sha256).
- `halves` — print the cash %/yr of each half and of f15.
- `restate` — write `out/restatement.json` (all candidates, both seeds, seed means) and print a table.

## Callers

- `research/kraken_maker/mk.py verdict`, `m1.py verdict`: add `cash_floor` per arm/book (and the arm's seed mean).
- record-result skill: every new verdict's report includes the floor per half (from the block or computed with
  `add_floor`).
