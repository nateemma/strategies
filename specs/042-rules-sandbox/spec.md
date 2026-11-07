# Feature Specification: Post-Model Rules Sandbox

**Feature Branch**: `042-rules-sandbox` (spec directory; work is committed to master)

**Created**: 2026-11-07

**Status**: Built 2026-11-07

**Input**: User description: "Rules sandbox — feature description is in the brief at research/rules_sandbox/BRIEF.md": a fast, freqtrade-free environment for screening entry gates, caps, sizers and exit variants on FIXED model scores, verified against freqtrade on NNNC and NNMT, with a promotion path for rules that pass into the shared strategy-agnostic layer (utils/EntryFramework.py).

**Motivation**: Most recent work (bear2022 rate cap, BTC bear and crash gates, high-vol grace stop, seed ensemble; 026 regime gate; 031 held-pair add; sizers) changes rules applied AFTER the model. The model's per-bar scores can be computed once per (strategy, fold, seed), then each variant evaluated in seconds instead of a full backtest per arm.

**Defaults taken for the brief's open decisions** (brief section "Decisions for /speckit-clarify"; review at `/speckit-clarify`):

1. **Investigation base:** both NNNC books. cs_aro for gates and sizers; ARO's own model entries for score caps.
2. **Verification tolerances:** the brief's trade and wallet numbers; the gain test was replaced at clarification (FR-018).
3. **v1 execution detail:** held-pair add and the standing candle-liquidity stake cap IN; all3k stake-to-fill and partial fills OUT.
4. **Cache location:** full tables stay on disk and uncommitted, regenerable while the local weights exist. A manifest and one small fixture are committed (FR-027, FR-028).

## Clarifications

### Session 2026-11-07

- Q: How should the sandbox's arm-minus-control gain be judged against freqtrade? → A: Pass or fail per half: within the larger of 1 pp or 25% of the freqtrade gain, same sign when either side exceeds 1 pp; per-fold differences are reported, not pass/fail. Measured on existing records: median per-fold gains are 0.47 to 0.99 pp, so a 1 pp per-fold test would pass a zero-gain replay on 53 to 80% of folds.
- Q: If a verification arm misses a tolerance and the cause is explained, is that rule class trusted for screening? → A: No. An explained miss does not pass; the class stays usable, but its screens are labelled UNVERIFIED with the measured gain error until a replay fix brings it within the unchanged tolerances.
- Q: What should a rule have to achieve in a sandbox screen to earn a freqtrade confirmation run? → A: The `judge_one` PASS rule on sandbox trades, on every cached seed; for an UNVERIFIED class, each half gain must also exceed the class's measured gain error. The user may send a near-miss to confirmation by hand, and the screening log records it.
- Q: How many seeds must a strategy have cached before a screen can count as a pass on it? → A: A minimum of 2. NNNC uses seeds 1 and 2, with ARO seed 2 tables generated first by inference; NNMT uses its 3. The 15 folds x 3 seeds speed target is run on NNMT.
- Q: Since screens and the freqtrade confirmation use the same 15 folds, what should protect a confirmation from selection bias? → A: State the number of rules tried, and also run the confirmation on an untouched forward window (bars after f14) where a model covers it. The forward result is descriptive and does not change PASS or FAIL; screens never read those bars.

## User Scenarios & Testing *(mandatory)*

The user is the researcher running the walk-forward programme. Stories 1, 2 and 3 are the minimum useful sandbox. Story 3's score-rule arms also need story 4.

### User Story 1 - Reusable score cache (Priority: P1)

The researcher asks for a strategy's per-bar model outputs for a fold and seed. They get the test window and the validation tail, plus the indicator and guard columns the entry chain reads, with a record of exactly which model produced them. Existing tables are reused, not recomputed.

**Why this priority**: Everything else reads from it, and a wrong score silently invalidates every later screen.

**Independent Test**: Regenerate or load scores for existing tables and compare them with the tables on disk; no replay is involved.

**Acceptance Scenarios**:

1. **Given** an existing signal table for (strategy, fold, seed), **When** the cache serves it, **Then** every value matches that table within 1e-6 and provenance (model key hash, seed, timeranges) is recorded.
2. **Given** a cache entry whose recorded model key differs from the strategy's current model key, **When** it is requested, **Then** the request is refused and names the mismatch.
3. **Given** a missing entry, **When** it is requested, **Then** scores are computed from that fold's own weights only, or the request fails because the weights are missing; another fold's weights are never substituted.
4. **Given** a table on disk whose content no longer matches its committed manifest entry, **When** it is requested, **Then** the request is refused and names the table and what differs.
5. **Given** a clean checkout with no tables or weights, **When** the regression test runs, **Then** it passes from the committed fixture alone.

---

### User Story 2 - Screen a rule in minutes (Priority: P1)

The researcher declares a rule (entry gate, cap, sizer or exit variant) and replays it over 15 folds and 3 seeds without freqtrade. The output trades are in the backtest-record shape, so the existing evaluators produce the usual early/late, risk and bootstrap numbers.

**Why this priority**: This is the feature's purpose. A screen of many rules replaces a full backtest per arm.

**Independent Test**: Replay a null rule against a control book's cached scores and confirm the output is identical to the same control replayed with no rule; then replay one real rule and run the existing evaluators on its output.

**Acceptance Scenarios**:

1. **Given** cached scores for 15 folds x 3 seeds, **When** one rule is screened, **Then** the run finishes in minutes and produces trades for every fold and seed.
2. **Given** a null rule, **When** it is replayed, **Then** its trades are byte-identical to the control replay.
3. **Given** a rule that leaves every trade unchanged, **When** the screen reports, **Then** the rule is flagged INERT with a downstream count of affected entries and is not reported as a null finding.
4. **Given** a sandbox result, **When** it is evaluated or reported, **Then** it is labelled a screen and cannot be read as a freqtrade verdict.
5. **Given** a rule or exit that needs an input the replay does not support, **When** it is requested, **Then** the replay refuses it; it never ignores it silently.

---

### User Story 3 - Verified against freqtrade (Priority: P1)

Before any rule is compared, the researcher freezes numeric tolerances. They then compare sandbox replays with existing freqtrade walk-forward records on NNNC and NNMT, at trade level, wallet level and in the arm-minus-control gain. Each divergence is explained and bounded.

**Why this priority**: Feature 027's replay gains were about twice the real arms' gains. Level agreement alone did not reveal this, so a screen is only trustworthy if gains agree too.

**Independent Test**: Run the verification set from existing records alone and read the report; no new freqtrade run is needed.

**Acceptance Scenarios**:

1. **Given** frozen tolerances committed before the comparison, **When** verification runs, **Then** it reports per arm the trade match share, per-fold wallet difference, and arm-minus-control gain per fold and per half.
2. **Given** a divergence beyond tolerance, **When** it is reported, **Then** it is attributed to a named cause (wallet contention, pair re-sequencing, fills or other) and sized; the arm does not pass, and neither tolerances nor replay parameters are adjusted to remove the miss.
3. **Given** the verification outcome, **When** it is read, **Then** it states per rule class (gate, cap, sizer, exit) whether screens are VERIFIED or UNVERIFIED, and what would fix any UNVERIFIED class.
4. **Given** a rule class that is UNVERIFIED, **When** a rule in it is screened, **Then** the screen runs and its output carries the UNVERIFIED label and the class's measured gain error.
5. **Given** a replay fix for an UNVERIFIED class, **When** the class's arms are back within the unchanged tolerances, **Then** the class becomes VERIFIED; a fix is a correction to how the replay models freqtrade, justified by the named cause.

---

### User Story 4 - Declared entry score (Priority: P2)

Each strategy declares which output is its entry score (NNNC: p(buy); NNMT2: p(trade)), so a score-based rule such as a rate cap or seed average is written once and runs on any model.

**Why this priority**: It lets score rules move between models, and the first planned port (rate cap to NNNC) needs it. Gates and sizers do not.

**Independent Test**: Run the regression on existing arms with the declaration in place and confirm byte-identical results.

**Acceptance Scenarios**:

1. **Given** the hook is in place and off by default, **When** existing arms are re-run, **Then** results are byte-identical on 15 of 15 folds.
2. **Given** a score rule and a strategy with no declared entry score, **When** the rule is requested, **Then** it is refused with a clear message.
3. **Given** the same score-rule definition, **When** it runs on NNNC and on NNMT2, **Then** each reads its own declared output with no model-specific rule code.

---

### User Story 5 - Promotion path (Priority: P3)

A rule that passes a sandbox screen is confirmed by a pre-registered freqtrade walk-forward. Only then, and on the user's decision, is it promoted into the shared layer as a declared switch, off by default.

**Why this priority**: It keeps sandbox results from becoming adoptions, but it is only needed once a rule passes a screen.

**Independent Test**: Walk the procedure on paper with an already-judged arm (rate cap on mt2b) and confirm every required artefact and check exists; no rule is promoted by this feature.

**Acceptance Scenarios**:

1. **Given** a rule that passed a screen (FR-031) or a near-miss the user chose to send, **When** confirmation is prepared, **Then** the rule, folds, early/late split and pass condition are committed before any confirmation run, with seed 2 required before any claim.
2. **Given** a confirmed rule, **When** the user chooses to adopt it, **Then** it becomes a declared switch, off by default, with a byte-identical regression on existing arms.
3. **Given** a rule confirmed on NNNC only, **When** it is reported, **Then** no claim is made for NNMT until it is checked on NNMT.
4. **Given** a confirmation report, **When** it is read, **Then** it states the number of rules screened on the same folds and the descriptive forward-window result, or that no model covers that window.

---

### Edge Cases

- **Warm-up and missing scores:** bars with no valid score produce no entry and are counted in the report, as in freqtrade.
- **Entry timing:** a signal on one bar fills at the next bar's open, as in freqtrade; verification audits this directly (recorded failure: an oracle arm entered 2 bars early and a theory was built on the bug).
- **Same-bar contention:** when more pairs signal than `max_open_trades` allows, the order of entries must match freqtrade's; mismatches surface as pair re-sequencing in verification.
- **Trades open at fold end:** closed the way freqtrade closes them at the end of a backtest.
- **Zero-trade fold:** reported as a completed fold with no trades and no return, never as a zero return.
- **Thresholds for score rules:** taken from the validation tail, never from the test window.
- **Seed average with unequal coverage:** a bar needs a score from every seed in the average; otherwise it produces no entry and is counted.
- **Rule reading future bars:** a rule whose entries on earlier bars change when later bars are removed is refused as lookahead (FR-033).
- **Near-zero gains:** a same-sign test on a gain inside the 1 pp band is meaningless, so the sign test applies only when either side's half gain exceeds 1 pp. For the same reason, a 2x replay error on a half gain near 1 pp can pass; only larger half gains are protected against it.
- **Pair absent from part of the window** (for example XRP 2021-01 to 2023-07): the pair is absent from replay in the same bars as in freqtrade, with no pair-specific handling.
- **Exit paths ending at the window edge:** an exit that would need bars beyond the test window closes as in freqtrade and never reads later bars.

## Requirements *(mandatory)*

### Functional Requirements

**Score cache (brief part A)**

- **FR-001**: The cache MUST hold, per strategy, fold and seed, the model's per-bar outputs over the test window and the validation tail, plus the indicator and guard columns the entry chain reads, and the strategy's startup-window rows wherever a rule reads score history.
- **FR-002**: Each cache entry MUST record provenance: model key hash, seed and timeranges. An entry whose provenance does not match the current request MUST be refused.
- **FR-003**: The cache MUST reuse the existing tables under `research/nnnc_framework/signals` and `research/bear2022/tables` and reproduce them within 1e-6.
- **FR-004**: Scores for a fold MUST come only from that fold's own walk-forward weights; a missing model MUST be an error, never a fallback (Constitution XI).
- **FR-005**: Score generation MUST run one MLX job at a time and MUST NOT touch pid 2661 or pid 41849.
- **FR-027**: A committed manifest MUST hold one entry per table: model key hash, seed, timeranges, row count, a content hash and per-column summary numbers. It MUST be enough to detect a changed table, and to test a regenerated table for larger drift when the original is gone.
- **FR-028**: One fold of one strategy MUST be committed as a small fixture outside the ignored table paths, so the regression test runs from a clean checkout with no tables or weights.
- **FR-029**: `research/bear2022/tables/` MUST be gitignored, full score tables MUST NOT be committed, and the out-of-date size in the existing `.gitignore` comment on the signal tables MUST be corrected.

**Entry-score hook (brief part B)**

- **FR-006**: Each strategy MUST be able to declare which of its outputs is its entry score (NNNC: p(buy); NNMT2: p(trade)), in the shared layer, off by default.
- **FR-007**: With the hook in place, existing arms MUST stay byte-identical.

**Sandbox replay (brief part C)**

- **FR-008**: Replay MUST run without freqtrade and derive entries from cached scores, the guard chain and the rule under test.
- **FR-009**: Replay MUST model one position per pair, `max_open_trades`, stake and sizer weights, the in-profit held-pair add, the standing candle-liquidity stake cap and fees (Constitution V).
- **FR-010**: Exits MUST go through the existing exit replay, with the shared exit rules and freqtrade's bar-by-bar ordering.
- **FR-011**: Replay MUST produce trades in the backtest-record shape, so that `research.nnnc_switches.judge.judge_one`, `evaluation/halves.py`, `risk.py` and `bootstrap.py` run with their evaluation logic unchanged.
- **FR-012**: Sandbox output MUST be stored apart from freqtrade arm records and marked as sandbox output, so it can never be pooled or judged as a freqtrade arm by accident.
- **FR-013**: Every screen MUST report a downstream liveness count (entries added, removed or resized; stakes changed), and a rule with no effect MUST be reported as INERT (Constitution IV).
- **FR-014**: A null rule MUST yield byte-identical trades to its control replay (a liveness check on the instrument itself).
- **FR-015**: Replay MUST refuse any rule, exit or execution detail it does not model rather than ignore it.
- **FR-033**: Every rule MUST pass an end-to-end lookahead check before it can screen: its entries and weights computed on a truncated table MUST equal those computed on the full table over the overlapping bars (Constitution V).
- **FR-016**: Each screen MUST add an entry to an append-only screening log (rule, parameters, date, result), and the count of screens tried on the same folds MUST be stated in any confirmation report.

**Verification (brief part D)**

- **FR-017**: Verification MUST cover, from existing walk-forward records: NNNC cs_aro (reference), w_aro (width book), the ARO model-entry book (wf_aro_g24, wf_aro_a029), one gate arm (sw_aro_gate, the 026 volreg gate, against sw_aro_gateoff, which shares its 4096-bar startup), one exit arm (sw_aro_c2, the ATR take-profit) and one held-pair add arm (cs_aro_hp); NNMT mt2b and mt2brc seeds 1 and 2, the e12 pair, and the y22b / y22brc 2022 quarters.
- **FR-018**: Tolerances MUST be committed before any comparison. Defaults: at least 98% of trades matched on (pair, entry bar, exit bar); per-fold absolute wallet difference at most 0.5 pp; and, per half (early f00-f07, late f08-f14), the sandbox arm-minus-control gain within the larger of 1 pp or 25% of the freqtrade gain, with the same sign when either side exceeds 1 pp. Per-fold gain differences are reported but are not pass/fail. The 2022 quarters have no halves, so the same gain test applies to their summed window. The trade and wallet tests apply to both the arm and the control of every row.
- **FR-019**: Verification MUST report agreement of the arm-minus-control gain per fold and per half, as well as agreement of levels.
- **FR-020**: Each divergence beyond tolerance MUST be explained and bounded with a named cause; divergences MUST NOT be tuned away. An explained divergence MUST NOT count as a pass.
- **FR-030**: A rule class with any verification arm outside tolerance MUST be UNVERIFIED. Its screens MAY run but MUST carry that label and the measured gain error, until a replay fix brings its arms within the unchanged tolerances.

**Promotion (brief part E)**

- **FR-031**: A screen pass MUST mean the `judge_one` PASS rule on sandbox trades (gain above 0 in both halves, paired verdict and both risk verdicts not failing) on every cached seed, with at least 2 seeds cached; with fewer, the screen MUST report that it cannot pass. For an UNVERIFIED class, each half gain MUST also exceed the class's measured gain error. A `judge_one` result of INCONCLUSIVE or MISSING on any seed MUST NOT count as a pass and MUST be reported as such. The user MAY send a near-miss to confirmation by hand, and the screening log MUST record that it was a near-miss.
- **FR-021**: A rule MUST NOT be claimed from a sandbox result. A claim requires a pre-registered freqtrade walk-forward (15 folds, early/late, `judge_one`) and seed 2. An accepted delta under 1 pp MUST also be confirmed on paired repeated runs at further seeds, because same-seed reruns are bit-identical (Constitution gate 5).
- **FR-022**: The confirmation MUST include a temporally distant era where models for it exist (descriptive 2022); where none exist, the result MUST be labelled PROVISIONAL and MUST NOT be recorded as a finding until a distant-era run exists (Constitution II, gate 2).
- **FR-032**: Screens MUST NOT read bars after f14. A confirmation MUST also run on that forward window where a model covers it and report the result as descriptive, without changing PASS or FAIL. Where no model covers it, the report MUST say so.
- **FR-023**: A promoted rule MUST become a declared switch in `utils/EntryFramework.py`, off by default, with a byte-identical regression on existing arms. Adoption MUST remain the user's decision.

**Scope and constraints**

- **FR-024**: Investigations MUST default to NNNC: cs_aro for gates and sizers, ARO's own model entries for score caps. A rule MUST NOT be claimed for NNMT until checked on NNMT.
- **FR-025**: Rules needed by the verification set (rate cap, volreg gate, the cs_aro and w_aro sizers, seed average) MUST be expressible in the sandbox. Their presence there MUST NOT change any strategy default.
- **FR-026**: `Framework/` MUST stay the NN-strategy base and receive no sandbox or rule code; there MUST be no pair-specific code; parameter dictionaries MUST merge from the parent.

**Out of scope**: the GARCH volatility screen and porting the rate cap or seed average to NNNC (first uses, listed so the design serves them); all3k stake-to-fill and partial fills, until the 036 cost model gate opens; any change that retrains or alters a model.

### Key Entities

- **Score table**: per-bar model outputs and entry-chain columns for one (strategy, fold, seed), split into test window and validation tail.
- **Provenance record**: model key hash, seed and timeranges for a score table.
- **Table manifest**: the committed set of provenance records, each with row count, content hash and per-column summary numbers.
- **Regression fixture**: one committed fold of one strategy, used to test without tables or weights.
- **Entry-score declaration**: a strategy's statement of which output is its entry score.
- **Rule**: a post-model change (gate, cap, sizer or exit variant) with declared parameters, screened or promoted.
- **Sandbox trade record**: replay output in the backtest-record shape, marked as sandbox output.
- **Screening log entry**: one screened rule, its parameters, date and result.
- **Verification pre-registration**: the frozen arm list and tolerances, committed before comparison.
- **Verification report**: per-arm match share, wallet differences, gain agreement and explained divergences, with a VERIFIED or UNVERIFIED rating and measured gain error per rule class.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: Every existing signal table the cache replaces is reproduced with a maximum absolute difference of at most 1e-6, and every entry carries provenance.
- **SC-002**: Existing arms stay byte-identical on 15 of 15 folds after the entry-score hook lands.
- **SC-003**: A screen of one rule over 15 folds x 3 seeds on NNMT finishes in at most 10 minutes on cached scores.
- **SC-004**: Every divergence outside the pre-registered tolerances has a named cause and a stated size, and every rule class is rated from those results alone.
- **SC-005**: The verification report rates each rule class VERIFIED or UNVERIFIED, using gain agreement as well as level agreement.
- **SC-006**: 100% of null-rule replays are byte-identical to control, and 100% of no-effect rules are flagged INERT.
- **SC-007**: No sandbox result can be read as a freqtrade verdict: every output is marked, and none is stored among freqtrade arm records.
- **SC-008**: Every table on disk has a committed manifest entry, and altering any table is detected on its next use.
- **SC-009**: The regression test passes on a clean checkout with no full tables or weights present.

## Assumptions

- **Tables are not committed.** The brief calls them committed, but `research/nnnc_framework/signals/*.parquet` (6.7 GB) is gitignored and `research/bear2022/tables/` (853 MB) is untracked. "Reproduce" therefore means the tables on disk, checked against the committed manifest. Committing about 7.5 GB of compressed files would bloat history permanently, and each regeneration could add more.
- **Regeneration depends on local weights.** The weights are also gitignored and exist only on this machine. If they are lost, tables come back only by retraining; training is deterministic per seed, but this is untested across library upgrades. Backing up the weights is outside this feature.
- **Manifest summaries are a coarser check than 1e-6.** The content hash detects any change to a table on disk. Once the original is gone, a regenerated table can only be tested against the summary numbers, unless its hash also matches.
- **NNNC seed 2 can be scored without training.** `NNNC_ARO_*_s2` strategy files exist and cs_aro has seed 2 records; the plan confirms the weights are present for all 15 folds before scoring. NNNC seed 3 is not needed by this feature.
- **Candle-liquidity cap is in v1.** Existing arm records carry a filled stake capped at candle liquidity by `BaseStrategy`, so parity needs it; this is separate from the all3k stake-to-fill, which stays out. The plan confirms the exact behaviour.
- **ARO model-entry book added to verification.** The brief's NNNC list has no model-entry book, but score caps are investigated on one, so without it that rule class would go unverified on NNNC.
- **Screening log added.** It is not in the brief. Cheap screens make it easy to try many rules on the same 15 folds, and the freqtrade confirmation reuses those folds, so the number tried must be visible.
- **10-minute target.** "Minutes, not hours" in the brief is read as at most 10 minutes, excluding first-time score generation.
- **Evaluators can be pointed at sandbox output.** `evaluation/pool.py` finds records by tag under `regime/arms`; reading sandbox output from a separate location needs redirection only, with no change to evaluation logic. The plan settles how.
- **Which ARO record to verify against.** Both, each replayed on its own params snapshot: `wf_aro_g24` (24 h grace, the current default) and `wf_aro_a029` (the 2026-10-12 settings, the control of `sw_aro_gate` and `sw_aro_c2`).
- **Reuse satisfies reproduction.** The cache serves existing tables as they are, so FR-003 is proven by the manifest's hash for every table and by regenerating a sample (ARO f00 and f14, MT2B f00) within 1e-6. Regenerating all 773 tables would be many hours of inference and is not required.
- **Score-based rules share the cap class.** Rate cap and seed average both act on a declared entry score, so `cap` covers both; `mt2b_e12` against `mt2b` verifies seed average.
- **The held-pair add is rated separately.** It is an execution detail, not a rule class, so it gets its own VERIFIED or UNVERIFIED row. cs_aro and w_aro run with it off (`WidthBookMixin`), so only cs_aro_hp exercises it.
- **Screens are not verdicts.** Judgement stays on freqtrade walk-forward P&L (Constitution III, V); the sandbox only screens.
- **Existing assets are reused:** `research/head_sizer/signals.py` and `research/bear2022/rates_s2.py` (two-pass validation-tail scoring), `research/bear2022/rates_e12.py` (ensemble tables), `research/exit_coupling/paths.py` and `utils/ExitPolicy.py` (exit replay), `evaluation/books.py` (shared wallet), `NNMT/_bear_fixes.py` (rules to port).
- **Named modules in requirements are deliberate.** This is a research-instrument spec; the existing records, evaluators and shared layer it must match are its requirements, as in prior specs here.
