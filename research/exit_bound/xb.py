"""089 exit-decision bounds (research/exit_bound/preregistration.json): one-switch exit variants of HE2+S25+MX, matched
trade by trade to the 086 MX books; per decision point, the perfect-foresight gain of choosing per trade.

  variants  TPX (take-profit off), TMX (unclog_12h / unclog_1d off), HAX (every trade held past the grace window)
  books     MX{V}1m_s{s} (f00-f14), MX{V}y22m_s{s} (2022), MX{V}_f15m_s{s} (f15); base = the 086 MX books

    PYTHONPATH=.:evaluation:NNNC ../../.venv/bin/python -m research.exit_bound.xb build|keys|smoke|check|bound
"""
from __future__ import annotations

import contextlib
import copy
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from research.kraken_mx import mx

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
VARIANTS = {"TPX": "XV_TP_OFF", "TMX": "XV_TIME_OFF", "HAX": "XV_HOLD_ALL"}
POINT = {"TPX": ("TP", {"take_profit"}), "TMX": ("TIME", {"unclog_12h", "unclog_1d"}), "HAX": ("CUT", {"trailing_stop_loss"})}
G = ("CLS", "PARENT", "RID", "BOOK", "REF", "OUT")
MX0 = {k: copy.copy(getattr(mx, k)) for k in G}
REST = pd.Timedelta(minutes=16)
BAR = 1.0


def _var(v: str) -> dict:
    lo = v.lower()
    return {"CLS": {p: f"{c}{v}" for p, c in MX0["CLS"].items()}, "PARENT": dict(MX0["CLS"]),
            "RID": {"wf": lambda s, lo=lo: f"kn_he2s25mx{lo}_1m{'' if s == 1 else '_2'}",
                    "y22": lambda s, lo=lo: f"y22m_he2s25mx{lo}_{s}", "f15": lambda s, lo=lo: f"f15m_he2s25mx{lo}_{s}"},
            "BOOK": {"wf": f"MX{v}1m_s{{s}}", "y22": f"MX{v}y22m_s{{s}}", "f15": f"MX{v}_f15m_s{{s}}"},
            "REF": dict(MX0["BOOK"]), "OUT": OUT / v}


for _v in VARIANTS:
    _g = _var(_v)
    mx.mk.BOOKS.update({_g["BOOK"][p].format(s=s): (_g["RID"][p](s), s) for p in _g["BOOK"] for s in mx.SEEDS})
    mx.mk.BOOKS[f"MX{_v}smoke"] = (f"kn_mx{_v.lower()}smoke", 1)


@contextlib.contextmanager
def use(v: str | None):
    g = MX0 if v is None else _var(v)
    old = {k: getattr(mx, k) for k in G}
    for k in G:
        setattr(mx, k, g[k])
    try:
        yield g
    finally:
        for k, val in old.items():
            setattr(mx, k, val)


def _class(name: str, parent: str, switch: str) -> None:
    (mx.NNNC / f"{name}.py").write_text(
        "# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301\n# type: ignore\n"
        f'"""{name}: 089 exit variant {switch} on {parent} (research/exit_bound/xb.py; GENERATED)."""\n'
        "import sys\nfrom pathlib import Path\n\nsys.path.append(str(Path(__file__).parent))\n\n"
        f"from _exit_variant import ExitVariantMixin  # noqa: E402\nfrom {parent} import {parent}  # noqa: E402\n\n\n"
        f"class {name}(ExitVariantMixin, {parent}):\n    {switch} = True\n"
        f"    MODEL_KEY_IGNORED = ExitVariantMixin.MODEL_KEY_IGNORED + {parent}.MODEL_KEY_IGNORED\n"
        f"    MODEL_KEY_METHODS_IGNORED = ExitVariantMixin.MODEL_KEY_METHODS_IGNORED + {parent}.MODEL_KEY_METHODS_IGNORED\n")
    d = json.loads((mx.NNNC / f"{parent}.json").read_text())
    d["strategy_name"] = name
    (mx.NNNC / f"{name}.json").write_text(json.dumps(d, indent=4) + "\n")


def build() -> int:
    for v, sw in VARIANTS.items():
        g = _var(v)
        for p in g["CLS"]:
            _class(g["CLS"][p], g["PARENT"][p], sw)
        for s in mx.SEEDS:
            src = MX0["RID"]["wf"](s)
            q, r = copy.deepcopy(mx.GC._plan(src)), g["RID"]["wf"](s)
            q.update(run_id=r, base_strategy=g["CLS"]["wf"], derived_from=src,
                     note=f"089 exit variant {v} ({sw}) on HE2 + S25 + MX f00-f14 at 1-minute detail, seed {s}")
            for f in q["folds"]:
                f.update(strategy_class=f"{g['CLS']['wf']}_{f['fold_id']}", arm_tag=f"{r}_{f['fold_id']}", status="planned")
            mx.GC._write(r, q)
            src = MX0["RID"]["y22"](s)
            q, r = copy.deepcopy(mx.Y._plan(src)), g["RID"]["y22"](s)
            q.update(run_id=r, base_strategy=g["CLS"]["y22"], derived_from=src,
                     note=f"089 exit variant {v} ({sw}) on HE2 + S25 + MX in 2022 at 1-minute detail, seed {s}")
            for f in q["folds"]:
                f.update(strategy_class=f"{g['CLS']['y22']}_{f['fold_id']}",
                         model_dir=f"user_data/strategies/saved_data/{g['CLS']['y22']}_{f['fold_id']}",
                         arm_tag=f"{r}_{f['fold_id']}", status="planned")
            for k in ("validated", "validation_errors", "stress_test_note"):
                q.pop(k, None)
            mx.Y._write(r, q)
            src = MX0["RID"]["f15"](s)
            mx.F._derive(g["RID"]["f15"](s), src, g["CLS"]["f15"], mx.CFG["f15"],
                         f"089 exit variant {v} ({sw}) on HE2 + S25 + MX on f15 at 1-minute detail, seed {s}",
                         mx.F._plan(src)["thresholds"]["f15"])
        sm = f"kn_mx{v.lower()}smoke"
        q = copy.deepcopy(mx.GC._plan(g["RID"]["wf"](1)))
        q.update(run_id=sm, note=f"089 smoke run ({v} mechanics only; P&L not read)")
        q["folds"] = [dict(f, arm_tag=f"{sm}_{f['fold_id']}") for f in q["folds"] if f["fold_id"] == "f14"]
        mx.GC._write(sm, q)
    print("built")
    return 0


def keys() -> int:
    rc = 0
    for v in VARIANTS:
        with use(v):
            rc |= mx.keys()
    return rc


def _switch(v: str, t: pd.DataFrame, p: str, s: int) -> dict:
    r = {"exit_reasons": t.exit_reason.value_counts().to_dict()}
    _, reasons = POINT[v]
    r["disabled_reason_exits"] = int(t.exit_reason.isin(reasons).sum())
    if v == "HAX":
        r["holds_logged"] = mx._holds(mx.CLS[p], p, s)
    r["switch_ok"] = r["disabled_reason_exits"] == 0 and (v != "HAX" or r["holds_logged"] >= len(t))
    return r


def smoke() -> int:
    out = {}
    for v in VARIANTS:
        with use(v):
            t = mx.M1.trades(f"MX{v}smoke")
            t = t[t.fold_id == "f14"]
            r = {"trades": int(len(t)), "folds_bad_log": mx._log_bad(f"MX{v}smoke", "wf", mx._key_for("wf", 1)),
                 **_switch(v, t, "wf", 1)}
            r["exit_reasons"] = {k: n for k, n in r["exit_reasons"].items()}
            out[v] = r
            print(v, json.dumps(r))
    OUT.mkdir(exist_ok=True)
    (OUT / "smoke.json").write_text(json.dumps(out, indent=1) + "\n")
    return 0 if all(r["switch_ok"] and not r["folds_bad_log"] and r["trades"] for r in out.values()) else 1


def _key(t: pd.DataFrame) -> pd.Series:
    return t.fold_id + "|" + t.pair + "|" + t.open_date.astype(str)


def _match(base: pd.DataFrame, var: pd.DataFrame) -> pd.DataFrame:
    b = base.assign(k=_key(base))
    w = var.assign(k=_key(var))[["k", "net", "close_date", "exit_reason"]]
    m = b.merge(w, on="k", how="left", suffixes=("", "_v"))
    assert len(m) == len(b), "duplicate trade keys in the variant"
    return m


def _ts(x: pd.Series) -> pd.Series:
    return pd.to_datetime(x, utc=True)


def _overlap_adj(ref: pd.DataFrame, var: pd.DataFrame) -> float:
    """amendment 1: base entries missing from the variant only count against it when the variant was NOT holding that pair"""
    ent = mx._entries(var)
    vo, vc = _ts(var.open_date), _ts(var.close_date)
    bad = 0
    for r in ref.itertuples():
        if (r.pair, r.open_date) in ent:
            continue
        o = pd.to_datetime(r.open_date, utc=True)
        if not ((var.fold_id == r.fold_id) & (var.pair == r.pair) & (vo < o) & (vc > o)).any():
            bad += 1
    return round(1 - bad / max(1, len(ref)), 4)


def _pair_consistent(m: pd.DataFrame, dec: pd.Series) -> np.ndarray:
    """amendment 1: oracle nets where holding a trade blocks the base's later same-pair trades opening before its close"""
    m = m.assign(t_o=_ts(m.open_date), t_c=_ts(m.close_date), t_cv=_ts(m.close_date_v), t_d=dec.to_numpy())
    out = m.net.to_numpy().copy()
    for _, g in m.groupby(["fold_id", "pair"], sort=False):
        g = g.sort_values("t_o")
        until = None
        for i, r in zip(g.index, g.itertuples()):
            k = m.index.get_loc(i)
            if until is not None and r.t_o < until:
                out[k] = 0.0                                  # could not open: the oracle still holds this pair
                continue
            if r.t_d:
                later = g[(g.t_o >= r.t_c) & (g.t_o < r.t_cv)]
                if r.net_v > r.net + later.net.sum():
                    out[k] = r.net_v
                    until = r.t_cv
    return out


def check() -> int:
    out, ok_all = {"books": {}}, True
    base = {(p, s): mx.M1.trades(MX0["BOOK"][p].format(s=s)) for p in MX0["BOOK"] for s in mx.SEEDS}
    for v in VARIANTS:
        _, reasons = POINT[v]
        with use(v):
            for p in mx.BOOK:
                for s in mx.SEEDS:
                    b = mx.BOOK[p].format(s=s)
                    t, ev, ref = mx.M1.trades(b), mx._events(b), base[(p, s)]
                    r = {"trades": int(len(t)), "folds_bad_log": mx._log_bad(b, p, mx._key_for(p, s)), **_switch(v, t, p, s),
                         **mx._mech(t, ev)}
                    if p == "wf":
                        r["zero_trade_folds"] = sorted(set(mx.GC.ALL) - set(t.fold_id.unique()))
                    r["entry_overlap"] = round(len(mx._entries(t) & mx._entries(ref)) / max(1, len(mx._entries(ref))), 4)
                    r["entry_overlap_adj"] = _overlap_adj(ref, t)          # amendment 1
                    m = _match(ref.assign(net=0.0), t.assign(net=0.0))
                    d = m[m.exit_reason.isin(reasons) & m.close_date_v.notna()]
                    early = (pd.to_datetime(d.close_date_v, utc=True) < pd.to_datetime(d.close_date, utc=True) - REST)
                    r["decision_trades"] = int(m.exit_reason.isin(reasons).sum())
                    r["matched_share"] = round(len(d) / max(1, r["decision_trades"]), 4)
                    r["diverged_before_decision"] = round(float(early.mean()) if len(d) else 0.0, 4)
                    ok = (r["trades"] > 0 and not r["folds_bad_log"] and not r.get("zero_trade_folds") and r["switch_ok"]
                          and r["diverged_before_decision"] <= 0.01 and r["entry_overlap_adj"] >= 0.85
                          and not (r["custom_no_post"] or r["custom_unaccounted"] or r["fills_at_or_before_post"]
                                   or r["fills_off_post_price"]))
                    r["pass"] = bool(ok)
                    ok_all &= ok
                    out["books"][b] = r
                    print(b, json.dumps({k: r[k] for k in r if k != "exit_reasons"}))
    out["pass"] = bool(ok_all)
    print("instrument", "PASS" if ok_all else "FAIL")
    OUT.mkdir(exist_ok=True)
    (OUT / "instrument.json").write_text(json.dumps(out, indent=1, default=str) + "\n")
    return 0 if ok_all else 1


def _net(b: str) -> pd.DataFrame:
    t = mx.M1.trades(b)
    return mx.net(t, mx._xm(t, mx._events(b)))


def bound() -> int:
    if not json.loads((OUT / "instrument.json").read_text())["pass"]:
        print("REFUSED: instrument failed -- no P&L read")
        return 1
    f = {"wf": mx._pct, "y22": mx._y22, "f15": mx._f15}
    res = {"basis": "086 readout (Kraken net, tiered fees, maker entries / exits, fixed 10k wallet, 1-minute detail)",
           "points": {}}
    base = {}
    for p in MX0["BOOK"]:
        for s in mx.SEEDS:
            with use(None):
                base[(p, s)] = _net(MX0["BOOK"][p].format(s=s))
    for v in VARIANTS:
        name, reasons = POINT[v]
        pr = res["points"].setdefault(name, {"variant": v, "seeds": {}})
        for s in mx.SEEDS:
            row = {}
            for p in MX0["BOOK"]:
                with use(v):
                    w = _net(mx.BOOK[p].format(s=s))
                bw = base[(p, s)]
                m = _match(bw, w)
                dec = m.exit_reason.isin(reasons) & m.net_v.notna()
                gain = np.where(dec, np.maximum(m.net_v.fillna(m.net) - m.net, 0.0), 0.0)
                o = bw.copy()
                o["net"] = bw.net.to_numpy() + gain
                pc = bw.copy()
                pc["net"] = _pair_consistent(m, dec)
                d = m[dec]
                stake = d.stake_amount
                rr = {"base": f[p](bw), "oracle_per_trade": f[p](o), "oracle": f[p](pc), "variant_itself": f[p](w),
                      "decision_trades": int(m.exit_reason.isin(reasons).sum()), "matched": int(dec.sum()),
                      "alt_better_share": round(float((d.net_v > d.net).mean()), 3) if len(d) else None,
                      "mean_gain_bp_per_decision": round(float(1e4 * (gain[dec.to_numpy()] / stake).mean()), 1) if len(d) else None}
                for key, ok in (("bound_pts", "oracle"), ("bound_per_trade_pts", "oracle_per_trade")):
                    if p == "wf":
                        rr[key] = {e: round(rr[ok][e] - rr["base"][e], 2) for e in rr["base"]}
                    elif p == "y22":
                        rr[key] = round(rr[ok]["y2022"] - rr["base"]["y2022"], 2)
                    else:
                        rr[key] = round(rr[ok]["total_pct"] - rr["base"]["total_pct"], 2)
                row[p] = rr
            pr["seeds"][str(s)] = row
        mean = {e: round(float(np.mean([pr["seeds"][str(s)]["wf"]["bound_pts"][e] for s in mx.SEEDS])), 2)
                for e in ("early", "late")}
        pr["seed_mean_bound_pts"] = mean
        pr["seed_mean_bound_per_trade_pts"] = {e: round(float(np.mean([pr["seeds"][str(s)]["wf"]["bound_per_trade_pts"][e]
                                                                      for s in mx.SEEDS])), 2) for e in ("early", "late")}
        pr["spec_worthy"] = bool(all(x >= BAR for x in mean.values()))
        print(name, v, json.dumps(mean), "SPEC-WORTHY" if pr["spec_worthy"] else "below bar")
    res["rule"] = (f"spec-worthy iff seed-mean bound >= {BAR} point/yr in both halves; bound = pair-consistent oracle "
                   "(amendment 1); bound_per_trade_pts = the pre-registered per-trade figure, reported only")
    (OUT / "bound.json").write_text(json.dumps(res, indent=1, default=str) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit({"build": build, "keys": keys, "smoke": smoke, "check": check, "bound": bound}[sys.argv[1]]())
