"""104 stronger volatility tilt, m = 2p (research/vol_tilt/preregistration.json; NNNC/_vol_tilt.py). Built on 096's vs.py.

    PYTHONPATH=.:evaluation:NNNC:utils ../../.venv/bin/python -m research.vol_tilt.vt build|keys|smoke|seq|check|verdict
"""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from research.exit_bound import xb
from research.kraken_mx import mx
from research.vol_sizer import vs

HERE = Path(__file__).resolve().parent
OUT, ERAS = HERE / "out", vs.ERAS
PL = [f"VTP{k}" for k in range(10)]
SMOKE = "kn_mxvtsmoke"
_class0, _pct0 = vs._class, vs.percentile


def _class(name: str, parent: str, attrs: dict) -> None:
    _class0(name, parent, attrs)
    f = mx.NNNC / f"{name}.py"
    f.write_text(f.read_text().replace("_vol_size", "_vol_tilt").replace("VolSizeMixin", "VolTiltMixin")
                 .replace("096 volatility stake-up", "104 volatility tilt").replace("research/vol_sizer/vs.py", "research/vol_tilt/vt.py"))


# 096's builder and checks, pointed at this study's arms
vs.ARMS, vs.PL, vs.SMOKE, vs._class = {"VT": {"VS_ON": True}}, {n: {"VS_ON": True, "VS_PL": k} for k, n in enumerate(PL)}, SMOKE, _class
vs.percentile = lambda pool, v: 2 * _pct0(pool, v) - 0.5        # vs._inspect expects m = 0.5 + this, so m = 2p
for _v in ("VT", *PL):
    _g = vs._var(_v)
    mx.mk.BOOKS.update({_g["BOOK"][p].format(s=s): (_g["RID"][p](s), s) for p in vs._periods(_v) for s in vs._seeds(_v)})
mx.mk.BOOKS["MXVTsmoke"] = (SMOKE, 1)


def build() -> int:
    vs.build()
    q = copy.deepcopy(mx.GC._plan(vs._var("VT")["RID"]["wf"](1)))
    q.update(run_id=SMOKE, note="104 smoke (f14 seed 1, mechanics only; P&L not read)")
    q["folds"] = [dict(f, arm_tag=f"{SMOKE}_{f['fold_id']}") for f in q["folds"] if f["fold_id"] == "f14"]
    mx.GC._write(SMOKE, q)
    return 0


def smoke() -> int:
    t, ref = mx.M1.trades("MXVTsmoke"), mx.M1.trades("MX1m_s1")
    with vs.use("VT"):
        ev = mx._events("MXVT1m_s1")
    r = vs._inspect("VT", "wf", 1, t[t.fold_id == "f14"], ref[ref.fold_id == "f14"], ev, vs._vref(), ["f14"])
    print(json.dumps(r))
    (OUT / "smoke.json").write_text(json.dumps(r, indent=1) + "\n")
    return 0 if r["ok"] else 1


def seq() -> int:
    """the arm's percentiles per fold in entry order (seed 1), for the placebos"""
    t = mx.M1.trades("MXVT1m_s1")
    j = vs._joined(t, vs._log("VT", "wf", 1), t).sort_values(["open_date", "pair"])
    (HERE / "arm_seq.json").write_text(json.dumps({f: [[a.isoformat(), b, c / 2] for a, b, c in zip(g.open_date, g.pair, g.m)]
                                                   for f, g in j.groupby("fold_id")}) + "\n")
    print({f: len(g) for f, g in j.groupby("fold_id")})
    return 0


def _size(v: str) -> dict:
    t = mx.M1.trades(f"MX{v}1m_s1")
    j = vs._joined(t, vs._log(v, "wf", 1), t)
    return {e: (float(j.m[j.era == e].mean()), float(j.stake_amount[j.era == e].sum())) for e in ERAS}


def check() -> int:
    out, ok_all, vr = {"books": {}}, True, vs._vref()
    for v in ("VT", *PL):
        with vs.use(v):
            for p in vs._periods(v):
                for s in vs._seeds(v):
                    b = mx.BOOK[p].format(s=s)
                    t = mx.M1.trades(b)
                    r = vs._inspect(v, p, s, t, mx.M1.trades(mx.REF[p].format(s=s)), mx._events(b), vr)
                    r["folds_bad_log"] = mx._log_bad(b, p, mx._key_for(p, s))
                    r["zero_trade_folds"] = sorted(set(mx._folds(p)) - set(t.fold_id.unique()))
                    r["pass"] = bool(r.pop("ok") and not r["folds_bad_log"] and not r["zero_trade_folds"])
                    ok_all &= r["pass"]
                    out["books"][b] = r
                    print(b, json.dumps(r))
    a, pl = _size("VT"), [_size(v) for v in PL]
    out["placebo_match"] = {e: {n: round(float(np.mean([x[e][i] for x in pl])) / a[e][i], 4) for i, n in enumerate(("mean_m", "total_stake"))} for e in ERAS}
    ok_all &= all(0.9 <= x <= 1.1 for r in out["placebo_match"].values() for x in r.values())
    out["pass"] = bool(ok_all)
    print("placebo / arm", out["placebo_match"], "\ninstrument", "PASS" if ok_all else "FAIL")
    (OUT / "instrument.json").write_text(json.dumps(out, indent=1) + "\n")
    return 0 if ok_all else 1


def verdict() -> int:
    if not json.loads((OUT / "instrument.json").read_text())["pass"]:
        print("REFUSED: instrument failed -- INCONCLUSIVE, no P&L read")
        return 1
    from research.book_history import bh
    from research.cash_hurdle.cash import add_floor
    from research.cost_entry import ce
    from research.venue_kraken.tiers import BT_FEE, YEARS

    def net(v, p, s):
        with vs.use(v):
            return xb._net(mx.BOOK[p].format(s=s)).reset_index(drop=True)

    b = bh.bars()
    M, F, vmax = {k: bh.fit(bh.long(b, k).dropna()) for k in ("buy", "sell")}, ce.feats({p: ce.raw(p) for p in bh.PAIRS}), float(b.V.max())

    def measured(t, cap):
        t = t.copy()
        t["gross"] = t.profit_abs / t.stake + 2 * BT_FEE
        en, ex = ce.at(F, t, "open_date"), ce.at(F, t, "close_date")
        t["V"], t["qv24"], t["xV"], t["xqv24"] = en.V.clip(upper=cap), en.qv24, ex.V.clip(upper=cap), ex.qv24
        return ce.measured(t, np.ones(len(t)), M)

    rd = {"wf": mx._pct, "y22": mx._y22, "f15": mx._f15}
    res, N = {"basis": "086 readout, fixed 10k wallet, 1-minute detail; f00-f14 %/yr per half", "seeds": {}}, {"VT": "VT", "MXVS": "VS", "MX": None}
    ok = {k: True for k in ("1_gain", "2_equal_stake", "4_2022_risk", "5_measured_cost")}
    x11 = []
    for s in mx.SEEDS:
        W = {n: net(v, "wf", s) for n, v in N.items()}
        r = {n: {"wf": rd["wf"](W[n])} | {p: rd[p](net(v, p, s)) for p in ("y22", "f15")} for n, v in N.items()}
        for n in N:
            r[n]["late_measured_cost"], r[n]["late_measured_cost_V_capped"] = measured(W[n], np.inf), measured(W[n], vmax)
            r[n]["peak_stake"], r[n]["trades"] = vs._peak(W[n]), len(W[n])
        a, c = W["VT"], W["MXVS"]
        tot = lambda t, e: float(t.stake_amount[t.era == e].sum())
        r["stake_ratio"] = {e: round(tot(a, e) / tot(c, e), 3) for e in ERAS}
        r["gain"] = {e: round(r["VT"]["wf"][e] - r["MXVS"]["wf"][e], 2) for e in ERAS}
        r["gain_equal_stake"] = {e: round(r["VT"]["wf"][e] * min(1.0, 1 / r["stake_ratio"][e]) - r["MXVS"]["wf"][e], 2) for e in ERAS}
        k = ["pair", "open_date"]
        d = a.set_index(k).net.sub(c.set_index(k).net, fill_value=0.0)
        late = d.index.get_level_values("open_date") >= pd.Timestamp("2024-12-21", tz="UTC")
        u = 100 / mx.GC.WALLET
        r["gain_by_pair"], r["gain_without_best_5"] = {}, {}
        for e, m in (("early", ~late), ("late", late)):
            x = d[m] * u / YEARS[e]
            r["gain_by_pair"][e] = {q: round(float(y), 2) for q, y in x.groupby(level="pair").sum().sort_values(ascending=False).items()}
            r["gain_without_best_5"][e] = round(float(x.sum() - x.nlargest(5).sum()), 2)
        g = a.groupby("fold_id").net.sum().sub(c.groupby("fold_id").net.sum(), fill_value=0.0) * u
        r["gain_by_fold"] = {f: round(float(y) / YEARS["early" if int(f[1:]) <= 7 else "late"], 2) for f, y in g.items()}
        x11.append(sum(y for f, y in r["gain_by_fold"].items() if int(f[1:]) >= 8 and f != "f11"))
        ok["1_gain"] &= min(r["gain"].values()) > 0
        ok["2_equal_stake"] &= min(r["gain_equal_stake"].values()) > 0
        ok["4_2022_risk"] &= r["VT"]["y22"]["risk_met"]
        ok["5_measured_cost"] &= r["VT"]["late_measured_cost"] > r["MXVS"]["late_measured_cost"]
        res["seeds"][f"s{s}"] = r
    pl = [mx._pct(net(v, "wf", 1)) for v in PL]
    res["placebos_s1"] = {e: sorted(x[e] for x in pl) for e in ERAS}
    beats = res["beats_placebos"] = {e: int(sum(res["seeds"]["s1"]["VT"]["wf"][e] > x[e] for x in pl)) for e in ERAS}
    ok["3_placebos"] = min(beats.values()) >= 8
    res["late_gain_without_f11"] = round(float(np.mean(x11)), 2)
    ok["6_without_f11"] = res["late_gain_without_f11"] > 0
    mean = lambda f: round(float(np.mean([f(res["seeds"][f"s{s}"]) for s in mx.SEEDS])), 2)
    res["seed_mean"] = {n: {e: mean(lambda r: r[n]["wf"][e]) for e in ERAS} | {k: mean(lambda r: r[n][k]) for k in ("late_measured_cost", "late_measured_cost_V_capped")} for n in N}
    res["rules"] = {k: bool(v) for k, v in sorted(ok.items())}
    kept = all(ok.values())
    res["tier"] = "KEPT_STRONG" if kept and min(beats.values()) == 10 else "KEPT" if kept else "DROPPED"
    res["cash_floor"] = {n: add_floor({e: res["seed_mean"][n][e] for e in ERAS}) for n in N}
    (OUT / "verdict.json").write_text(json.dumps(res, indent=1, default=str) + "\n")
    print(res["tier"], res["rules"], "\nseed mean", json.dumps(res["seed_mean"]), "\nplacebos beaten", beats, res["placebos_s1"], "late gain without f11", res["late_gain_without_f11"])
    for s, r in res["seeds"].items():
        print(s, {k: r[k] for k in ("gain", "gain_equal_stake", "stake_ratio", "gain_without_best_5", "gain_by_fold", "gain_by_pair")}, *(f"\n   {n} {json.dumps(r[n])}" for n in N))
    return 0


if __name__ == "__main__":
    raise SystemExit({"build": build, "keys": vs.keys, "smoke": smoke, "seq": seq, "check": check, "verdict": verdict}[sys.argv[1]]())
