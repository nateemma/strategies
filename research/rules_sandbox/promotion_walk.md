# Promotion walk: rate cap on mt2b (paper only)

Walked `PROMOTION.md` with the rate cap on mt2b, because that rule already has a full freqtrade record. Nothing was promoted, and no strategy default changed.

| Step | Requirement | Found | Result |
|---|---|---|---|
| 1 | Screen outcome | `screening_log.jsonl`: FAIL on seeds 1, 2 and 3, class VERIFIED, gains -0.98 / +0.67 on seed 1 | Would stop here. A near-miss needs `--mark-near-miss` |
| 2 | Pre-registration committed first | `research/bear2022/fixes_preregistration.json` and `fixes_s2_preregistration.json` | Artefact exists |
| 2 | Rules screened on these folds | `screen --rules-tried` | Check exists |
| 3 | Arm built as a declared, off-by-default attribute | `NNMT/_bear_fixes.py::RateCapMixin`, `NNMT2_LR_RI_TBA_BT_RC`; attributes in `MODEL_KEY_IGNORED` | Artefact exists; not yet in `utils/EntryFramework.py` |
| 4 | `judge_one`, 15 folds, early and late | `plan_mt2brc.json`, 15 records | Exists: FAIL on rule |
| 4 | Seed 2 before any claim | `plan_mt2brc_s2.json`, 15 records; also seed 3 | Exists |
| 4 | Delta under 1 pp on paired further seeds | Seed 1 late gain +0.57 pp is under 1 pp; seeds 2 and 3 exist | Check is satisfied by existing runs |
| 4 | Liveness | Screen: 13,418 of 41,191 signals removed on seed 1 | Live |
| 4 | Distant era | `plan_y22brc.json`, four 2022 quarters, descriptive +24.12 pp | Exists, so the result need not be PROVISIONAL |
| 4 | Forward window after f14 | No model scored past 2026-09-07 for this arm | Report must state that none covers it |
| 4 | Sandbox gap | Screen -0.98 / +0.67 vs freqtrade -1.06 / +0.57 | Within tolerance |
| 5 | NNMT claim only after an NNMT check | The rule ran on NNMT; porting it to NNNC is a separate first use | Procedure holds |
| 6 | Shared-layer switch with byte-identical regression | `research/rules_sandbox/bytecheck.py` exists; not run for this rule because it did not pass | Tool exists |

**Result**: every required artefact and check exists. The walk adds one gap to `PROMOTION.md`'s reading: no tool runs the forward window automatically, so a confirmation states its window by hand. That is what FR-032 asks for: descriptive, and a statement when no model covers it.
