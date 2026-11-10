# Tasks: 051 non-price regime gate

## Phase 1: Setup
- [ ] T001 Create `research/nonprice_gate/` with `common.py` (paths, eras, B25, refusals)
- [ ] T002 Literature check, written to `specs/051-nonprice-regime-gate/literature.md` (FR-007)

## Phase 2: Foundational (fetch)
- [ ] T003 `research/nonprice_gate/fetch.py`:
  - daily F&G, stablecoins and Yahoo macro into `data/external/daily_051/`, with `manifest_051.json`;
  - UM funding archives (alts, BTC, ETH) into `data/external/um_funding/`;
  - BTC/ETH global spot, premium and metrics via 035's fetcher (FR-001)

## Phase 3: US1, causal regime dataset (P1)
- [ ] T004 [US1] `research/nonprice_gate/dataset.py`:
  - parse the sources and align them causally (plan table);
  - write `results/regime.feather` and `results/coverage.json` (first/last stamp, missing share, coverage of trade
    signal bars per era)
- [ ] T005 [US1] Truncation test in `research/nonprice_gate/tests/test_dataset.py`, plus `dataset.py --truncation 20`
  writing `results/truncation.json` (FR-002, SC-002)

## Phase 4: US2, gates (P1)
- [ ] T006 [US2] `research/nonprice_gate/preregistration.json`: gates, composite, rules, baselines, B25 and the
  single-episode rule. Commit it BEFORE screening (FR-003)
- [ ] T007 [US2] `research/nonprice_gate/screen.py`:
  - gate bits at the trades' signal bars;
  - 045 stage-3 score, baselines, price-only bar, B25, single-episode, overlap;
  - writes `results/screen.json` (FR-004, FR-006)

## Phase 5: US3, sizer view and reach (P2)
- [ ] T008 [US3] In `screen.py`: 047 stage-1 sizer split per variable, a 2022 monthly table per PASS gate, and the
  live-period values for any candidate (FR-005, FR-008)

## Phase 6: Polish
- [ ] T009 `research/nonprice_gate/report.py`, producing `report.md` (verdict, loss avoided / gain forgone, forward-check
  plan if any candidate) and `README.md` (SC-003, SC-005)
- [ ] T010 Tests pass; update memory, STATUS and AGENT_GUIDE; commit the explicit files
