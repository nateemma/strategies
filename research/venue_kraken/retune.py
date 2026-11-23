"""073 A5 frozen-model re-tune on Kraken candles (preregistration_phaseA.json, space a: entry veto by p_buy share).

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.venue_kraken.retune plans     # derive the arm plans
    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.venue_kraken.retune pick      # thresholds, all folds
    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.venue_kraken.retune select    # early read + selection

Thresholds are picked by research/control_sizer/pick.py's rule (first bar of each width-book candidate run in the fold's
validation tail = training data) on the KRAKEN candles: freqtrade ignores a config-file datadir, so the fold context's
datadir is overridden after load, and one close per fold is checked against the Kraken file before the pick is used.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
STRAT = HERE.parents[1]
FOLDS = STRAT / "evaluation" / "folds"
KRK = STRAT.parents[1] / "user_data" / "data" / "kraken_priced"
SRC = "krk_cs_aro"
ARMS = {"rp50": ("NNNC_CS_ARO_RP50", 0.5), "v50": ("NNNC_CS_ARO_V50", 0.5), "v30": ("NNNC_CS_ARO_V30", 0.3),
        "v20": ("NNNC_CS_ARO_V20", 0.2)}
EARLY = [f"f{i:02d}" for i in range(8)]


def plans() -> None:
    from evaluation.foldplan import derive

    sp = json.loads((FOLDS / f"plan_{SRC}.json").read_text())
    for a, (cls, _) in ARMS.items():
        tag = f"krk_csa_{a}"
        p = derive(sp, "NNNC", cls, tag, model_source="NNNC_CS_ARO", class_prefix=cls,
                   params_file=STRAT.parents[1] / sp["params_snapshot"], run_id=tag)
        assert not p["validation_errors"], p["validation_errors"]
        p["config"] = sp["config"]
        (FOLDS / f"plan_{tag}.json").write_text(json.dumps(p, indent=2) + "\n")
        print(tag, cls)


def _kraken_context():
    import pick_threshold as P

    orig = P._load_fold_context

    def ctx(cls, family, config):
        strat, cfg = orig(cls, family, config)
        cfg["datadir"] = KRK
        strat.config["datadir"] = KRK
        return strat, cfg

    P._load_fold_context = ctx


def pick() -> None:
    pick_for("krk_csa_rp50", {f"krk_csa_{a}": share for a, (_, share) in ARMS.items()}, HERE / "retune_a_thresholds.json")


def pick_for(base_tag: str, targets: dict, out_json: Path) -> None:
    """agree thresholds per fold on the Kraken training tails of `base_tag`'s fold classes (their models), written to
    each target plan at its share. Used for space a (frozen models) and for Phase B (native models)."""
    import run_folds as rf
    from research.control_sizer.pick import _snapshot
    from research.label_screen.pick import p_buy
    from research.width_relative import pick as WP

    _kraken_context()
    base = json.loads((FOLDS / f"plan_{base_tag}.json").read_text())
    out = {}
    for f in base["folds"]:
        fid = f["fold_id"]
        if not (STRAT / "NNNC" / f"{f['strategy_class']}.py").is_file():
            rf.generate_fold(f, base["base_strategy"], base["family"], _snapshot(base), seed=1)
        frames, strat = WP._frames(base, fid, 0.0)
        pair, s = next(iter(frames.items()))                  # data check: these must be Kraken candles
        k = pd.read_feather(KRK / f"{pair.replace('/', '_')}-15m.feather")
        k["date"] = pd.to_datetime(k["date"], utc=True)
        d = pd.to_datetime(s["date"].iloc[-1], utc=True)
        kc = float(k.loc[k.date == d, "close"].iloc[0])
        if not np.isclose(kc, float(s["close"].iloc[-1]), rtol=1e-9):
            raise RuntimeError(f"{fid}: frames are not Kraken candles ({pair} {d}: {s['close'].iloc[-1]} vs {kc})")
        pb = [p_buy(x[list(WP.PROB)].to_numpy())[WP.run_starts(x["enter_long"].fillna(0).to_numpy() == 1)]
              for x in frames.values()]
        score = np.concatenate(pb)
        out[fid] = {}
        for tag, share in targets.items():
            t, achieved = WP.threshold_for_share(score, share)
            out[fid][tag] = {"threshold": round(float(t), 4), "share": share, "achieved": round(float(achieved), 4),
                             "run_starts": int(len(score))}
        print(fid, {a: v["threshold"] for a, v in out[fid].items()}, "run_starts", len(score), flush=True)
    out_json.write_text(json.dumps(out, indent=1) + "\n")
    for tag in targets:
        p = FOLDS / f"plan_{tag}.json"
        d = json.loads(p.read_text())
        d["thresholds"] = {fid: v[tag]["threshold"] for fid, v in out.items()}
        d["threshold_picks"] = {fid: v[tag] for fid, v in out.items()}
        p.write_text(json.dumps(d, indent=2) + "\n")


def _trades(rid: str, folds) -> pd.DataFrame:
    """research.wfilter.judge.trades restricted to `folds` (it refuses a plan with any fold missing)"""
    from evaluation.pool import pool

    plan = json.loads((FOLDS / f"plan_{rid}.json").read_text())
    plan["folds"] = [f for f in plan["folds"] if f["fold_id"] in folds]
    p = pool(plan)
    if p["folds_missing"]:
        raise SystemExit(f"REFUSED: {rid} missing {p['folds_missing']}")
    t = pd.DataFrame(p["trades"])
    t["era"] = np.where(t.fold_id.isin(EARLY), "early", "late")
    return t


def select() -> int:
    from research.venue_kraken.tiers import YEARS, with_tiers

    trades = lambda rid: _trades(rid, EARLY)

    rows = {}
    for a in ARMS:
        t = trades(f"krk_csa_{a}")
        t = with_tiers(t[t.fold_id.isin(EARLY)])
        rows[a] = {"trades": int(len(t)), "pct_per_year_taker": round(100 * float(t.net_taker.sum()) / 10000 / YEARS["early"], 2)}
    t = with_tiers(trades(SRC).pipe(lambda x: x[x.fold_id.isin(EARLY)]))
    ref = round(100 * float(t.net_taker.sum()) / 10000 / YEARS["early"], 2)
    best = max(rows, key=lambda a: rows[a]["pct_per_year_taker"])
    doc = {"space": "a_entry_veto", "early": rows, "current_early_pct_per_year_taker": ref, "selected": best,
           "replaces_current": rows[best]["pct_per_year_taker"] > ref}
    (HERE / "retune_a_selection.json").write_text(json.dumps(doc, indent=1) + "\n")
    print(json.dumps(doc, indent=1))
    return 0


def confirm() -> int:
    """late read for every arm of space a (selection already committed); the space rule of preregistration_phaseA"""
    from research.venue_kraken.tiers import YEARS, with_tiers
    from research.wfilter.judge import trades

    sel = json.loads((HERE / "retune_a_selection.json").read_text())
    # tiers from the WHOLE book's traded notional (A1: previous calendar month), then the late half: tiering the late
    # half alone made its first month use its own volume (fixed 2026-11-23; space a's verdict unchanged)
    late = lambda t: round(100 * float(with_tiers(t).pipe(lambda w: w[~w.fold_id.isin(EARLY)]).net_taker.sum())
                           / 10000 / YEARS["late"], 2)
    rows = {a: late(trades(f"krk_csa_{a}")) for a in ARMS}
    ref = late(trades(SRC))
    best = sel["selected"]
    doc = sel | {"late_pct_per_year_taker": rows, "current_late_pct_per_year_taker": ref,
                 "confirmed": bool(sel["replaces_current"] and rows[best] > 0 and rows[best] > ref)}
    (HERE / "retune_a_verdict.json").write_text(json.dumps(doc, indent=1) + "\n")
    print(json.dumps(doc, indent=1))
    return 0


if __name__ == "__main__":
    sys.path[:0] = [str(STRAT), str(STRAT / "evaluation"), str(STRAT / "NNNC")]
    {"plans": plans, "pick": pick, "select": select, "confirm": confirm}[sys.argv[1]]()
