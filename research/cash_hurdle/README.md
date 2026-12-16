# Cash hurdle (077)

The cash benchmark every book is judged against (specs/077-cash-hurdle-goals): the **US 3-month Treasury bill rate**,
FRED series `DTB3` (secondary market, discount basis, percent per year, daily).

- `dtb3_raw.csv` — the series as fetched on 2026-12-16 from
  `https://fred.stlouisfed.org/graph/fredgraph.csv?id=DTB3&cosd=2021-01-01` (2021-01-04 .. 2026-12-14; blank rows are
  market holidays). `dtb3.json` holds the source, coverage and sha256.
- **Cash %/yr of a period** = the mean daily rate over its calendar days, weekends and holidays taking the last
  published rate. This is a simple annual rate, the same kind of number as the books' %/yr (profit / 10,000 / years).
  The discount-basis rate is about 0.1 point below the investment yield at 4-5 %; that is well inside the 3-point margin.
- **Floor**: book %/yr - cash %/yr >= 3.0 in each half (early f00-f07 = 2023-01-01..2024-12-21: cash 5.03; late
  f08-f14 = 2024-12-21..2026-09-07: cash 3.90).
- **Extending** (a newer forward fold): re-fetch the CSV (a download: ask first), then
  `PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.cash_hurdle.cash manifest`. A period past the last date is
  refused, never filled with a guess.
- `cash.py`: `cash_pct(start, end)`, `half_periods()`, `add_floor(book_pct, ...)` (the `cash_floor` block verdicts
  carry), CLI `manifest | halves | restate` (`out/restatement.json`: the current candidates against the floor).
