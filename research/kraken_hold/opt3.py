"""082 option 3 (research/kraken_hold/preregistration.json amendment 4): HE2 with smaller stakes while BTC is in a bear.

  arms S50 / S25 (sma200 x 0.5 / 0.25), D50 / D25 (dd30 x 0.5 / 0.25), all at 1-minute detail with maker entries
  2022 (2022-check models and thresholds, seeds 1+2):  {arm}y22m_s{s}
  f00-f14 (g03's models, seeds 1+2):                   {arm}1m_s{s}
  comparators HE2y22m_s{s} / HE21m_s{s} (option 1), g03_1m_s{s} (m1)

    PYTHONPATH=.:evaluation:NNNC ../../.venv/bin/python -m research.kraken_hold.opt3 build|keys|check|verdict
"""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
STRAT = HERE.parents[1]
sys.path[:0] = [str(STRAT), str(STRAT / "evaluation"), str(STRAT / "NNNC")]

from research.kraken_hold import opt1 as O  # noqa: E402  (registers HE2 and g03 1m books)
from research.kraken_hold import y22 as Y  # noqa: E402
from research.kraken_hold import hold as HO  # noqa: E402
from research.kraken_maker import m1 as M1  # noqa: E402
from research.kraken_maker import mk  # noqa: E402

GC, GT, NNNC = O.GC, O.GT, O.NNNC
OUT = HERE / "out_opt3"
ARMS = {"S50": ("sma200", 0.5), "S25": ("sma200", 0.25), "D50": ("dd30", 0.5), "D25": ("dd30", 0.25)}
WCLS = {a: f"{O.G03}_CHE2{a}" for a in ARMS}
YCLS = {a: f"{Y.BASE}_CHE2{a}" for a in ARMS}
BOOKS_Y = {f"{a}y22m_s{s}": (f"y22m_he2{a.lower()}_{s}", s) for a in ARMS for s in (1, 2)}
BOOKS_W = {f"{a}1m_s{s}": (f"kn_he2{a.lower()}_1m{'' if s == 1 else '_2'}", s) for a in ARMS for s in (1, 2)}
mk.BOOKS.update({**BOOKS_Y, **BOOKS_W})
UNIFORM = (0.5, 0.25)


def _class(name: str, base: str, bear: str, scale: float) -> None:
    (NNNC / f"{name}.py").write_text(
        "# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301\n# type: ignore\n"
        f'"""{name}: 082 option 3, HE2 with {scale} x stakes while {bear} is BEAR (research/kraken_hold/opt3.py; GENERATED)."""\n'
        "import sys\nfrom pathlib import Path\n\nsys.path.append(str(Path(__file__).parent))\n\n"
        "from _bear_size import BearSizeMixin  # noqa: E402\nfrom _crash_hold import CrashHoldMixin  # noqa: E402\n"
        f"from _mk_exec import MakerMixin  # noqa: E402\nfrom {base} import {base}  # noqa: E402\n\n\n"
        f"class {name}(BearSizeMixin, CrashHoldMixin, MakerMixin, {base}):\n"
        f'    BS_BEAR = "{bear}"\n    BS_SCALE = {scale}\n    CH_ON = True\n    MK_ENTRY = True\n    MK_FALLBACK = True\n'
        "    MODEL_KEY_IGNORED = BearSizeMixin.MODEL_KEY_IGNORED + CrashHoldMixin.MODEL_KEY_IGNORED + MakerMixin.MODEL_KEY_IGNORED\n"
        "    MODEL_KEY_METHODS_IGNORED = (BearSizeMixin.MODEL_KEY_METHODS_IGNORED + CrashHoldMixin.MODEL_KEY_METHODS_IGNORED\n"
        "                                 + MakerMixin.MODEL_KEY_METHODS_IGNORED)\n")
    d = json.loads((NNNC / f"{O.G03}.json").read_text())
    d["strategy_name"] = name
    (NNNC / f"{name}.json").write_text(json.dumps(d, indent=4) + "\n")


def build() -> int:
    for a, (bear, scale) in ARMS.items():
        _class(YCLS[a], Y.BASE, bear, scale)
        _class(WCLS[a], O.G03, bear, scale)
        for s in (1, 2):
            src = f"y22m_he2_{s}"                      # option 1's HE2 2022 plan (same quarters, threshold, config)
            p = copy.deepcopy(Y._plan(src))
            r = BOOKS_Y[f"{a}y22m_s{s}"][0]
            p.update(run_id=r, base_strategy=YCLS[a], derived_from=src,
                     note=f"082 option 3 (amendment 4): HE2 {a} in 2022 at 1-minute detail, seed {s}")
            for f in p["folds"]:
                f.update(strategy_class=f"{YCLS[a]}_{f['fold_id']}",
                         model_dir=f"user_data/strategies/saved_data/{YCLS[a]}_{f['fold_id']}",
                         arm_tag=f"{r}_{f['fold_id']}", status="planned")
            p.pop("validated", None)
            Y._write(r, p)
            src = O.BOOKS_W[f"HE21m_s{s}"][0]
            p = copy.deepcopy(GC._plan(src))
            r = BOOKS_W[f"{a}1m_s{s}"][0]
            p.update(run_id=r, base_strategy=WCLS[a], derived_from=src,
                     note=f"082 option 3 (amendment 4): HE2 {a} f00-f14 at 1-minute detail, seed {s}")
            for f in p["folds"]:
                f.update(strategy_class=f"{WCLS[a]}_{f['fold_id']}", arm_tag=f"{r}_{f['fold_id']}", status="planned")
            GC._write(r, p)
    print("built")
    return 0


def keys() -> int:
    tr = json.loads((Y.OUT / "keys.json").read_text())["train_keys"]
    bad = [(b, f) for b, (r, s) in BOOKS_Y.items() for f in Y.Q if GT._key(r, f, s) != tr[str(s)]]
    bad += [(b, f) for b, (r, s) in BOOKS_W.items() for f in GC.ALL if GT._key(r, f, s) != GC._expected_key("g03", s, f)]
    print("model keys differing from expected:", bad or "none")
    return 1 if bad else 0


# ---- readout ------------------------------------------------------------------------------------------------------
def net(t: pd.DataFrame) -> pd.DataFrame:
    return O.net("HE2y22m_s1", t)       # every book here is a maker-entry book (opt1.net keys only on the label)


def _arm(b: str) -> str:
    return b[:3]


def _bs_log(b: str) -> dict:
    """(pair, ISO time) -> the last stake decision logged for it"""
    r, s = mk.BOOKS[b]
    base = GC._plan(r)["base_strategy"] if b in BOOKS_W else YCLS[_arm(b)]
    out = {}
    for fid in (Y.Q if b in BOOKS_Y else GC.ALL):
        f = HO.SIDECAR / (f"{base}_{fid}" + ("" if s == 1 else "_s2") + "_bs.jsonl")
        if f.is_file():
            for d in map(json.loads, filter(str.strip, f.read_text().splitlines())):
                out[(d["pair"], d["time"])] = d
    return out


def _log_bad(b: str, key: str | None) -> list:
    r, s = mk.BOOKS[b]
    bad = []
    for f in GC._tags(r, s)["folds"]:
        log = Path(f"/tmp/wf_arm_{f['arm_tag']}.log")
        txt = log.read_text(errors="ignore") if log.exists() else ""
        k = key or GC._expected_key("g03", s, f["fold_id"])
        if f"Using config: {O.CFG1MK} ..." not in txt or f"saved_data/models/{k}/" not in txt:
            bad.append(f["fold_id"])
    return bad


def check() -> int:
    tr = json.loads((Y.OUT / "keys.json").read_text())["train_keys"]
    refs = {f"HE2y22m_s{s}" for s in (1, 2)} | {f"HE21m_s{s}" for s in (1, 2)}
    cache = {b: M1.trades(b) for b in (*BOOKS_Y, *BOOKS_W, *refs)}
    out = {"books": {}}
    for b in (*BOOKS_Y, *BOOKS_W):
        t, s, a = cache[b], int(b[-1]), _arm(b)
        scale = ARMS[a][1]
        held, crash = O._held(b, t), HO._crash(t)
        lg = _bs_log(b)
        rec = [lg.get((p, o.isoformat())) for p, o in zip(t.pair, t.open_date)]
        bear = pd.Series([bool(x and x["bear"]) for x in rec], index=t.index)
        log_bad = sum(1 for x in lg.values()
                      if abs(x["out"] - (max(round(x["in"] * scale, 2), x["min"]) if x["bear"] else x["in"])) > 0.011)
        trade_bad = sum(1 for x, st in zip(rec, t.stake_amount) if x is None or abs(st - x["out"]) > 0.02 * x["out"] + 0.01)   # lot-size rounding (erratum, amendment 4)
        ref = cache[("HE2y22m_s" if b in BOOKS_Y else "HE21m_s") + str(s)]
        r = {"trades": int(len(t)), "bear_entries": int(bear.sum()), "bear_share": round(float(bear.mean()), 4),
             "log_records": len(lg), "log_scale_mismatch": int(log_bad), "trades_unmatched_or_stake_mismatch": int(trade_bad),
             "held_not_crash": int((held & ~crash).sum()), "crash_not_held": int((crash & ~held).sum()),
             "held_cut_after_grace": int(((t.exit_reason == "trailing_stop_loss") & held).sum()),
             "folds_bad_log": _log_bad(b, tr[str(s)] if b in BOOKS_Y else None),
             "maker_fill_ratio_vs_HE2": round(float(t.entry_first_bar.mean() / ref.entry_first_bar.mean()), 3)}
        ok = len(t) > 0 and not (log_bad or trade_bad or r["held_not_crash"] or r["crash_not_held"]
                                 or r["held_cut_after_grace"] or r["folds_bad_log"])
        ok &= 0.5 <= r["maker_fill_ratio_vs_HE2"] <= 1.5
        if b in BOOKS_Y:
            r["trade_ratio_vs_HE2"] = round(len(t) / len(ref), 3)
            ok &= 0.9 <= r["trade_ratio_vs_HE2"] <= 1.1
        else:
            r["zero_trade_folds"] = sorted(set(GC.ALL) - set(t.fold_id.unique()))
            r["entry_overlap_vs_HE2"] = {e: round(len(HO._key(t[t.era == e]) & HO._key(ref[ref.era == e]))
                                                  / max(1, len(HO._key(ref[ref.era == e]))), 4) for e in HO.H}
            ok &= not r["zero_trade_folds"] and min(r["entry_overlap_vs_HE2"].values()) >= 0.9
        r["pass"] = bool(ok)
        out["books"][b] = r
        print(b, json.dumps(r))
    out["pass"] = all(x["pass"] for x in out["books"].values())
    print("instrument", "PASS" if out["pass"] else "FAIL")
    OUT.mkdir(exist_ok=True)
    (OUT / "instrument.json").write_text(json.dumps(out, indent=1) + "\n")
    return 0 if out["pass"] else 1


def _y22(t: pd.DataFrame) -> dict:
    w = net(t)
    q = {f: round(100 * float(w.net[w.fold_id == f].sum()) / GC.WALLET, 2) for f in Y.Q}
    eq = pd.concat([pd.Series([GC.WALLET]), (w.sort_values("close_date").net.cumsum() + GC.WALLET).reset_index(drop=True)])
    dd = round(float(-100 * (eq / eq.cummax() - 1).min()), 2)
    return {"quarters": q, "y2022": round(sum(q.values()), 2), "chained_dd": dd,
            "risk_met": bool(sum(q.values()) >= -15 and dd <= 25), "trades": int(len(t))}


def _pct(t: pd.DataFrame, book: str | None = None) -> dict:
    """book given: net as that option-1 book (g03 is a taker book: no maker fee on its entries)"""
    from research.venue_kraken.tiers import YEARS

    w = net(t) if book is None else O.net(book, t)
    return {e: round(100 * float(w.net[w.era == e].sum()) / GC.WALLET / YEARS[e], 2) for e in HO.H}


def _scaled(t: pd.DataFrame, x: float) -> pd.DataFrame:
    t = t.copy()
    t["profit_abs"] = t.profit_abs * x
    t["stake_amount"] = t.stake_amount * x
    return t


def verdict() -> int:
    if not json.loads((OUT / "instrument.json").read_text())["pass"]:
        print("REFUSED: instrument failed -- INCONCLUSIVE, no P&L read")
        return 1
    from research.cash_hurdle.cash import add_floor

    he2 = {s: (M1.trades(f"HE2y22m_s{s}"), M1.trades(f"HE21m_s{s}")) for s in (1, 2)}
    g03 = {s: _pct(M1.trades(f"g03_1m_s{s}"), f"g03_1m_s{s}") for s in (1, 2)}   # erratum 2
    ref = {"HE2": {s: {"y2022": _y22(he2[s][0]), "wf": _pct(he2[s][1])} for s in (1, 2)}}
    for x in UNIFORM:   # descriptive control: every HE2 stake x the same scale
        ref[f"uniform_{x}"] = {s: {"y2022": _y22(_scaled(he2[s][0], x)), "wf": _pct(_scaled(he2[s][1], x))} for s in (1, 2)}
    arms = {a: {s: {"y2022": _y22(M1.trades(f"{a}y22m_s{s}")), "wf": _pct(M1.trades(f"{a}1m_s{s}"))} for s in (1, 2)}
            for a in ARMS}
    basis = "Kraken fee tiers, E2 maker entries, 1-minute detail, 10,000 USD wallet"
    mean = lambda d: {e: round((d[1]["wf"][e] + d[2]["wf"][e]) / 2, 2) for e in HO.H}
    rows = {}
    for a, d in {**arms, **ref}.items():
        m = mean(d)
        rows[a] = {"y2022": {s: d[s]["y2022"] for s in (1, 2)}, "walk_forward": {s: d[s]["wf"] for s in (1, 2)},
                   "seed_mean": m, "risk_met_both_seeds": all(d[s]["y2022"]["risk_met"] for s in (1, 2)),
                   "y2022_seed_mean": round((d[1]["y2022"]["y2022"] + d[2]["y2022"]["y2022"]) / 2, 2),
                   "cost_vs_HE2": {s: {e: round(d[s]["wf"][e] - ref["HE2"][s]["wf"][e], 2) for e in HO.H} for s in (1, 2)},
                   "beats_g03_both": all(d[s]["wf"][e] > g03[s][e] for s in (1, 2) for e in HO.H),
                   "cash_floor": add_floor(m, basis=basis)}
    ok = [a for a in ARMS if rows[a]["risk_met_both_seeds"] and rows[a]["beats_g03_both"]]
    adopted = max(ok, key=lambda a: sum(rows[a]["seed_mean"].values())) if ok else None
    doc = {"basis": json.loads((O.OUT / "verdict.json").read_text())["basis"],
           "arms": {a: {"switch": ARMS[a][0], "scale": ARMS[a][1]} for a in ARMS},
           "risk_met": [a for a in ARMS if rows[a]["risk_met_both_seeds"]], "adopted": adopted,
           "candidate": f"HE2+{adopted}" if adopted else "HE2",
           "closest_if_none": None if adopted else max(ARMS, key=lambda a: rows[a]["y2022_seed_mean"]),
           "g03_1m": g03, "rows": rows}
    OUT.mkdir(exist_ok=True)
    (OUT / "verdict.json").write_text(json.dumps(doc, indent=1, default=bool) + "\n")
    for a, r in rows.items():
        print(f"{a:12s} 2022 {r['y2022'][1]['y2022']:7.2f} {r['y2022'][2]['y2022']:7.2f}  dd {r['y2022'][1]['chained_dd']:6.2f} "
              f"{r['y2022'][2]['chained_dd']:6.2f}  wf {r['seed_mean']}  risk {r['risk_met_both_seeds']}  "
              f"floor {[h['excess_pts'] for h in r['cash_floor']['halves'].values()]}")
    print("risk_met", doc["risk_met"], "adopted", adopted, "candidate", doc["candidate"])
    return 0


if __name__ == "__main__":
    raise SystemExit({"build": build, "keys": keys, "check": check, "verdict": verdict}[sys.argv[1]]())
