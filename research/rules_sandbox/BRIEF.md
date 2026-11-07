# Brief: post-model rules sandbox (input for /speckit-specify)

**Superseded by `specs/042-rules-sandbox/spec.md` (built 2026-11-07; see `README.md` here).** Its "Decisions" and "Acceptance" sketches below are history: the spec's tolerances differ (the gain test is per half, not per fold) and an explained divergence does not pass.

Status: drafted 2026-11-06 (user request). The bear2022 thread it waited on completed 2026-11-07 (no rule passed); the
cross-sectional rank cap was tested there, failed, and is out of this brief (user 2026-11-07). Ready for
/speckit-specify.

## Feature description (paste after `/speckit-specify`)

Feature: post-model rules sandbox -- a fast, freqtrade-free environment for screening entry gates, caps, sizers and
exit variants on FIXED model scores, verified against freqtrade on NNNC and NNMT, with a promotion path for rules that
pass into the shared strategy-agnostic layer (utils/EntryFramework.py). Motivation: most recent work (bear2022 rate
cap, BTC bear / crash gates, high-vol grace stop, seed ensemble; 026 regime gate; 031 held-pair add; sizers) changes
rules applied AFTER the model, so the model's per-bar scores can be computed once per (strategy, fold, seed) and every
variant evaluated in seconds instead of a full backtest per arm. Five parts: (A) SCORE CACHE -- per strategy, fold and
seed, the model's per-bar outputs over the test window and the validation tail (research/head_sizer two-pass scheme,
as research/bear2022/rates_s2.py), plus the indicator / guard columns the entry chain reads, with provenance (model key
hash, seed, timeranges); reuses the committed tables (research/nnnc_framework/signals, research/bear2022/tables) and
must reproduce them exactly. (B) ENTRY-SCORE HOOK -- each strategy declares which output is its entry score (NNNC:
p(buy); NNMT2: p(trade)) so score-based rules (rate cap, seed average) are written once for any model; lives
in utils/EntryFramework.py, off by default, existing arms byte-identical. (C) SANDBOX REPLAY -- numpy, no freqtrade:
entries from cached scores + the guard chain + the rule under test; one position per pair, max_open_trades, stake and
sizer weights, the in-profit held-pair add (NNNC default since 031), fees; exits through research/exit_coupling/paths.py
(utils/ExitPolicy rules, freqtrade's bar-by-bar ordering); output trades in the backtest-record shape so
research.nnnc_switches.judge.judge_one, evaluation/halves.py, risk.py and bootstrap.py run unchanged. (D) VERIFICATION
-- pre-registered before any comparison: sandbox vs freqtrade on existing walk-forward records for NNNC (cs_aro =
reference, w_aro / width book, one gate arm e.g. the 026 volreg gate) and NNMT (mt2b and mt2brc seeds 1 and 2, the
e12 pair, y22b / y22brc 2022 quarters): trade-level match share, per-fold wallet pp difference, and -- the 027 lesson
(replay gains were ~2x the real arms') -- agreement of the ARM-MINUS-CONTROL gain per fold and per half, not just of
levels; divergences are explained (wallet contention, pair re-sequencing, fills), never tuned away. (E) PROMOTION PATH
-- a rule that passes a sandbox screen is confirmed by a pre-registered freqtrade walk-forward (15 folds, early/late,
judge_one; seed 2 before any claim), and only then promoted into utils/EntryFramework.py as a declared switch, off by
default, byte-identical regression on existing arms. First uses (OUT of this feature's scope, listed so the design
serves them): a GARCH volatility screen (vol-shock = return / GARCH forecast sigma, GJR/EGARCH downside asymmetry,
persistence alpha+beta; fit per pair on training data only, per fold, on deseasonalised 15m or on 1h/4h returns;
correlation with atr_pct_roll checked FIRST; `arch` not installed yet), and porting the rate cap / seed average to
NNNC. Investigations run on NNNC by default (faster, single entry score, cs_aro reference);
a rule is claimed for NNMT only after it is checked on NNMT. Constraints: Framework/ stays the NN-strategy base
(training, model keys, scalers) -- the shared model-free layer is utils/EntryFramework.py; no pair-specific code; param
dicts merge from the parent; one MLX job at a time (score caching runs inference); never touch pid 2661 or pid 41849;
judge on walk-forward P&L (freqtrade for verdicts, the sandbox only screens); pre-register rules before results;
adoption is the user's call.

## Existing pieces to build on

| Need | Already there |
|---|---|
| per-bar model scores per fold | `research/nnnc_framework/signals/*.parquet` (`fold_table`), e.g. ARO, GBR, CS_*, MT2B, MT_* (15 folds each) |
| validation-tail scoring | `research/head_sizer/signals.py` `two_pass`, `tails`; `research/nnmt2/pick_mt2t.tail_rows` |
| seed-2 / ensemble tables | `research/bear2022/tables/*_s2_*`, `*_e12_*` (`rates_s2.py`, `rates_e12.py`) |
| exit replay (freqtrade ordering) | `research/exit_coupling/paths.py` (027, 99.6% faithful on exits) + `utils/ExitPolicy.py` |
| shared entry layer | `utils/EntryFramework.py` (029), `utils/FamilyExits.py`, `utils/BtcRegimeGate.py` |
| books / shared wallet | `evaluation/books.py --shared-wallet` (026) |
| verdicts and risk | `research/nnnc_switches/judge.py` `judge_one`, `evaluation/halves.py`, `risk.py`, `bootstrap.py` |
| post-model rules to port | `NNMT/_bear_fixes.py` (rate cap, BTC bear / crash gates, high-vol stop, seed ensemble) |

## Decisions for /speckit-clarify

1. **Which NNNC book is the investigation base?** cs_aro's ENTRIES are the model-free width book (the model only
   sizes), so an entry gate tested on cs_aro tests model-free entries, while a score cap (rate cap) needs a
   model-entry book (e.g. ARO's own entries). Likely both: cs_aro for gates / sizers, ARO model entries for score caps.
2. **Verification tolerances** (pre-registered numbers): e.g. >= 98% of trades matched on (pair, entry bar, exit bar);
   per-fold |wallet diff| <= 0.5 pp; per-fold arm-minus-control gain within 1 pp and the same sign on both halves.
3. **v1 scope of execution detail:** held-pair add (needed for NNNC parity), the all3k liquidity cap / stake-to-fill
   (cs_aro_all3k is the top book but waits on the 036 cost model), partial fills -- in or out for v1.
4. **Where the score cache lives** and whether it is committed (size) or regenerated from the model keys.

## Acceptance (sketch)

- The cache reproduces every committed signal table it replaces (max |diff| <= 1e-6) and records provenance.
- Existing arms byte-identical after the entry-score hook lands (as 029's 15/15).
- Sandbox vs freqtrade within the pre-registered tolerances on the NNNC and NNMT verification arms, or each
  divergence explained and bounded.
- A sandbox screen of one rule over 15 folds x 3 seeds runs in minutes, not hours.
