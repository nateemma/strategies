# Data Model: Cash-Hurdle Return Goals

## Cash rate record (`research/cash_hurdle/dtb3_raw.csv` + `dtb3.json`)

| Field | Meaning |
|---|---|
| `observation_date` | calendar date (business days only; holidays blank) |
| `DTB3` | 3-month T-bill rate, percent per year |
| manifest `source`, `series`, `fetched`, `first`, `last`, `rows`, `blank`, `sha256` | provenance |

Rules: blanks and non-business days take the last published rate; a period ending after `last` is refused (FR-009).

## Period cash return

`cash_pct(start, end)` -> float: mean daily rate over calendar days `start <= d < end`. A half = union of its folds'
test days (contiguous here).

## Floor result (`cash_floor` block)

| Field | Meaning |
|---|---|
| `margin_pts` | 3.0 |
| `basis` | e.g. "Kraken tiers, 1-minute simulation, 10,000 USD wallet" |
| `halves.<early/late>.book_pct` | book %/yr |
| `halves.<h>.cash_pct` | cash %/yr of the same days |
| `halves.<h>.excess_pts` | book - cash |
| `halves.<h>.met` | excess >= margin |
| `met` | all halves met |
| `provisional` | text or null (e.g. "binance.us: live costs not yet in") |
| `rates` | "FRED DTB3 fetched 2026-12-16" |

## Candidate restatement (`research/cash_hurdle/out/restatement.json`)

One row per candidate and seed plus a seed-mean row: `candidate`, `venue`, `seed`, `source` (file + run ids), the
`cash_floor` block, `trades`. Header: the cash %/yr of each half, the margin, the rate source.

## Goal statement (documents)

FLOOR / RISK / AIM / CONSISTENCY, dated 2026-12-16, "replaces the 2026-12-02 goals (10 %/yr full cycle as the bar)".
