"""096 volatility stake-up on HE2+S25+MX (research/vol_sizer/preregistration.json; NNNC/_vol_size.py).

    PYTHONPATH=.:evaluation:NNNC ../../.venv/bin/python -m research.vol_sizer.vs pools|build|keys|smoke|seq|check|verdict|freeze_f16
"""
from __future__ import annotations

import contextlib
import copy
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from research.exit_bound import xb
from research.kraken_mx import mx

HERE = Path(__file__).resolve().parent
OUT, SIDECAR = HERE / "out", HERE / "sidecar"
sys.path.insert(0, str(mx.NNNC))
from _vol_size import percentile  # noqa: E402

ARMS = {"VS": {"VS_ON": True}}
PL = {f"VSP{k}": {"VS_ON": True, "VS_PL": k} for k in range(10)}
G, MX0 = xb.G, xb.MX0
SMOKE = "kn_mxvssmoke"
ERAS = ("early", "late")


def _seeds(v):
    return (1,) if v in PL else mx.SEEDS


def _periods(v):
    return ("wf",) if v in PL else ("wf", "y22", "f15")


def _var(v: str) -> dict:
    lo = v.lower()
    return {"CLS": {p: f"{c}{v}" for p, c in MX0["CLS"].items()}, "PARENT": dict(MX0["CLS"]),
            "RID": {"wf": lambda s: f"kn_he2s25mx{lo}_1m{'' if s == 1 else '_2'}",
                    "y22": lambda s: f"y22m_he2s25mx{lo}_{s}", "f15": lambda s: f"f15m_he2s25mx{lo}_{s}"},
            "BOOK": {"wf": f"MX{v}1m_s{{s}}", "y22": f"MX{v}y22m_s{{s}}", "f15": f"MX{v}_f15m_s{{s}}"},
            "REF": dict(MX0["BOOK"]), "OUT": OUT / v}


for _v in (*ARMS, *PL):
    _g = _var(_v)
    mx.mk.BOOKS.update({_g["BOOK"][p].format(s=s): (_g["RID"][p](s), s) for p in _periods(_v) for s in _seeds(_v)})
mx.mk.BOOKS["MXVSsmoke"] = (SMOKE, 1)


@contextlib.contextmanager
def use(v):
    g = MX0 if v is None else _var(v)
    old = {k: getattr(mx, k) for k in G}
    for k in G:
        setattr(mx, k, g[k])
    try:
        yield g
    finally:
        for k, val in old.items():
            setattr(mx, k, val)


def pools() -> int:
    """frozen V pools per period, seed and fold from 095's table (entry bars only; no outcome is read)"""
    from research.anomaly_sizer import sizer as Z

    d, st = Z.get(), Z._plan_starts()
    out: dict = {}
    for p in ("y22", "wf", "f15"):
        for s in (1, 2):
            for f in sorted(d[d.period == p].fold.unique()):
                x = d[(d.seed == s) & d.scored & (d.open_date < st[f]) & (d.fold != f)].V
                if len(x) >= Z.MINPOOL:
                    out.setdefault(p, {}).setdefault(str(s), {})[f.lstrip("y")] = sorted(float(v) for v in x)
    (HERE / "pools.json").write_text(json.dumps(out) + "\n")
    print({p: {f: len(x) for f, x in out[p]["1"].items()} for p in out})
    return 0


def freeze_f16() -> int:
    """the f16 pool: V of every MX entry of the same seed opened before f16 (2022, f00-f14, f15); entry bars only"""
    from research.anomaly_sizer import sizer as Z

    d = Z.get()
    d = d[d.scored & (d.open_date < pd.Timestamp("2026-12-07", tz="UTC"))]
    # the same recipe must give back 096's own f15 pool
    old, st = json.loads((HERE / "pools.json").read_text())["f15"], Z._plan_starts()["f15"]
    for s in (1, 2):
        x = d[(d.seed == s) & (d.open_date < st) & (d.fold != "f15")].V
        assert sorted(float(v) for v in x) == old[str(s)]["f15"], f"f15 pool not reproduced, seed {s}"
    out = {str(s): {"f16": sorted(float(v) for v in d[d.seed == s].V)} for s in (1, 2)}
    (HERE / "pools_f16.json").write_text(json.dumps({"f16": out}) + "\n")
    for s in (1, 2):
        g = d[d.seed == s]
        print(s, len(g), g.groupby("period").size().to_dict(), "nan", int(g.V.isna().sum()), "last entry", g.open_date.max())
    return 0


def _class(name: str, parent: str, attrs: dict) -> None:
    body = "".join(f"    {k} = {v!r}\n" for k, v in attrs.items())
    (mx.NNNC / f"{name}.py").write_text(
        "# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301\n# type: ignore\n"
        f'"""{name}: 096 volatility stake-up {attrs} on {parent} (research/vol_sizer/vs.py; GENERATED)."""\n'
        "import sys\nfrom pathlib import Path\n\nsys.path.append(str(Path(__file__).parent))\n\n"
        f"from _vol_size import VolSizeMixin  # noqa: E402\nfrom {parent} import {parent}  # noqa: E402\n\n\n"
        f"class {name}(VolSizeMixin, {parent}):\n{body}"
        f"    MODEL_KEY_IGNORED = VolSizeMixin.MODEL_KEY_IGNORED + {parent}.MODEL_KEY_IGNORED\n"
        f"    MODEL_KEY_METHODS_IGNORED = VolSizeMixin.MODEL_KEY_METHODS_IGNORED + {parent}.MODEL_KEY_METHODS_IGNORED\n")
    d = json.loads((mx.NNNC / f"{parent}.json").read_text())
    d["strategy_name"] = name
    (mx.NNNC / f"{name}.json").write_text(json.dumps(d, indent=4) + "\n")


def build() -> int:
    for v, attrs in {**ARMS, **PL}.items():
        g = _var(v)
        for p in _periods(v):
            _class(g["CLS"][p], g["PARENT"][p], attrs)
        for s in _seeds(v):
            for p, M in (("wf", mx.GC), ("y22", mx.Y)):
                if p not in _periods(v):
                    continue
                src, r = MX0["RID"][p](s), g["RID"][p](s)
                q = copy.deepcopy(M._plan(src))
                q.update(run_id=r, base_strategy=g["CLS"][p], derived_from=src, note=f"096 volatility stake-up {v} on {src}")
                for f in q["folds"]:
                    f.update(strategy_class=f"{g['CLS'][p]}_{f['fold_id']}", arm_tag=f"{r}_{f['fold_id']}", status="planned")
                    if p == "y22":
                        f["model_dir"] = f"user_data/strategies/saved_data/{g['CLS'][p]}_{f['fold_id']}"
                if p == "y22":
                    for k in ("validated", "validation_errors", "stress_test_note"):
                        q.pop(k, None)
                M._write(r, q)
            if "f15" in _periods(v):
                src = MX0["RID"]["f15"](s)
                mx.F._derive(g["RID"]["f15"](s), src, g["CLS"]["f15"], mx.CFG["f15"], f"096 volatility stake-up {v} on {src}",
                             mx.F._plan(src)["thresholds"]["f15"])
    q = copy.deepcopy(mx.GC._plan(_var("VS")["RID"]["wf"](1)))
    q.update(run_id=SMOKE, note="096 smoke (f14 seed 1, mechanics only; P&L not read)")
    q["folds"] = [dict(f, arm_tag=f"{SMOKE}_{f['fold_id']}") for f in q["folds"] if f["fold_id"] == "f14"]
    mx.GC._write(SMOKE, q)
    print("built")
    return 0


def keys() -> int:
    tr = json.loads((mx.Y.OUT / "keys.json").read_text())["train_keys"]
    bad = []
    for v in (*ARMS, *PL):
        g = _var(v)
        for s in _seeds(v):
            bad += [(v, "wf", s, f) for f in mx.GC.ALL if mx.GT._key(g["RID"]["wf"](s), f, s) != mx.GC._expected_key("g03", s, f)]
            if v in ARMS:
                bad += [(v, "y22", s, f) for f in mx.Y.Q if mx.GT._key(g["RID"]["y22"](s), f, s) != tr[str(s)]]
                if mx.F._key(g["RID"]["f15"](s), s) != mx.F.expected_key(f"g03_s{s}"):
                    bad.append((v, "f15", s))
    print("model keys differing from MX's:", bad or "none")
    return 1 if bad else 0


def _log(v: str, p: str, s: int, folds=None) -> pd.DataFrame:
    rows = []
    for f in folds or mx._folds(p):
        fp = SIDECAR / (f"{_var(v)['CLS'][p]}_{f}" + ("" if s == 1 else "_s2") + ".jsonl")
        if fp.is_file():
            rows += [json.loads(x) for x in fp.read_text().splitlines() if x.strip()]
    d = pd.DataFrame(rows, columns=["pair", "time", "fold", "v", "m", "out", "max_stake"])
    d["open_date"] = pd.to_datetime(d.time, utc=True)
    return d.drop_duplicates(["pair", "open_date"], keep="last")


def _joined(t: pd.DataFrame, d: pd.DataFrame, ref: pd.DataFrame) -> pd.DataFrame:
    """trades of the run with their logged decision and MX's stake for the same entry (NaN if MX has none)"""
    k = ["pair", "open_date"]
    r = ref[k + ["stake_amount"]].rename(columns={"stake_amount": "stake_mx"})
    return t.merge(d[k + ["v", "m", "out", "max_stake"]], on=k, how="left").merge(r, on=k, how="left")


def _vref() -> pd.DataFrame:
    from research.anomaly_sizer import sizer as Z

    return Z.get()[["seed", "period", "pair", "open_date", "V"]]


def _inspect(v: str, p: str, s: int, t: pd.DataFrame, ref: pd.DataFrame, ev: dict, vr: pd.DataFrame, folds=None) -> dict:
    j = _joined(t, _log(v, p, s, folds), ref)
    sh = j[j.stake_mx.notna()]
    x = j.merge(vr[(vr.seed == s) & (vr.period == p)], on=["pair", "open_date"])
    r = {"trades": int(len(t)), "no_decision": int(j.m.isna().sum()), "mx_entries_kept": round(len(sh) / max(1, len(ref)), 4),
         "v_agree": round(float(np.isclose(x.v, x.V, rtol=1e-6, atol=0).mean()), 4),
         "tilt_rho": round(float((sh.stake_amount / sh.stake_mx).corr(sh.m, method="spearman")), 3),
         "wallet_cut": int((j.out > j.max_stake).sum()), "stake_total": round(float(t.stake_amount.sum())),
         "stake_total_mx": round(float(ref.stake_amount.sum())), **mx._mech(t, ev)}
    if v in ARMS:
        P = json.loads((HERE / "pools.json").read_text())[p][str(s)]
        want = [0.5 + percentile(P[f], a) if f in P else 1.0 for f, a in zip(j.fold_id, j.v)]
        r["m_agree"] = round(float(np.isclose(j.m, want, atol=1e-9).mean()), 4)
    r["ok"] = bool(len(t) and r["no_decision"] == 0 and r["mx_entries_kept"] >= 0.85 and r["v_agree"] >= 0.99
                   and r.get("m_agree", 1) == 1 and (p != "wf" or v in PL or r["tilt_rho"] >= 0.5)
                   and not (r["custom_no_post"] or r["custom_unaccounted"] or r["fills_at_or_before_post"] or r["fills_off_post_price"]))
    return r


def smoke() -> int:
    t, ref = mx.M1.trades("MXVSsmoke"), mx.M1.trades("MX1m_s1")
    with use("VS"):
        ev = mx._events("MXVS1m_s1")
    r = _inspect("VS", "wf", 1, t[t.fold_id == "f14"], ref[ref.fold_id == "f14"], ev, _vref(), ["f14"])
    print(json.dumps(r))
    (OUT / "smoke.json").write_text(json.dumps(r, indent=1) + "\n")
    return 0 if r["ok"] else 1


def seq() -> int:
    """the arm's multipliers per fold in entry order (seed 1), for the placebos"""
    t = mx.M1.trades("MXVS1m_s1")
    j = _joined(t, _log("VS", "wf", 1), t).sort_values(["open_date", "pair"])
    (HERE / "arm_seq.json").write_text(json.dumps({f: [[a.isoformat(), b, c] for a, b, c in zip(g.open_date, g.pair, g.m)]
                                                   for f, g in j.groupby("fold_id")}) + "\n")
    print({f: len(g) for f, g in j.groupby("fold_id")})
    return 0


def _mean_m(v: str) -> dict:
    t = mx.M1.trades(f"MX{v}1m_s1")
    j = _joined(t, _log(v, "wf", 1), t)
    return {e: float((j.m * j.stake_amount)[j.era == e].sum() / j.stake_amount[j.era == e].sum()) for e in ERAS}


def check() -> int:
    out, ok_all, vr = {"books": {}}, True, _vref()
    for v in (*ARMS, *PL):
        with use(v):
            for p in _periods(v):
                for s in _seeds(v):
                    b = mx.BOOK[p].format(s=s)
                    t = mx.M1.trades(b)
                    r = _inspect(v, p, s, t, mx.M1.trades(mx.REF[p].format(s=s)), mx._events(b), vr)
                    r["folds_bad_log"] = mx._log_bad(b, p, mx._key_for(p, s))
                    r["zero_trade_folds"] = sorted(set(mx._folds(p)) - set(t.fold_id.unique()))
                    r["pass"] = bool(r.pop("ok") and not r["folds_bad_log"] and not r["zero_trade_folds"])
                    ok_all &= r["pass"]
                    out["books"][b] = r
                    print(b, json.dumps(r))
    a, pm = _mean_m("VS"), [_mean_m(v) for v in PL]
    out["placebo_match"] = {e: {"arm": round(a[e], 4), "placebo_mean": round(float(np.mean([x[e] for x in pm])), 4)} for e in ERAS}
    ok_all &= all(0.9 <= x["placebo_mean"] / x["arm"] <= 1.1 for x in out["placebo_match"].values())
    out["pass"] = bool(ok_all)
    print("placebo match", out["placebo_match"], "\ninstrument", "PASS" if ok_all else "FAIL")
    (OUT / "instrument.json").write_text(json.dumps(out, indent=1) + "\n")
    return 0 if ok_all else 1


def _peak(w: pd.DataFrame) -> float:
    e = pd.DataFrame({"t": pd.concat([w.close_date, w.open_date]), "o": [0] * len(w) + [1] * len(w),
                      "d": np.r_[-w.stake_amount, w.stake_amount]})
    return round(float(e.sort_values(["t", "o"]).d.cumsum().max()))


def verdict() -> int:
    if not json.loads((OUT / "instrument.json").read_text())["pass"]:
        print("REFUSED: instrument failed -- INCONCLUSIVE, no P&L read")
        return 1
    from research.cash_hurdle.cash import add_floor
    from research.venue_kraken.tiers import YEARS

    def net(v, p, s):
        with use(v):
            return xb._net(mx.BOOK[p].format(s=s))

    rd = {"wf": mx._pct, "y22": mx._y22, "f15": mx._f15}
    res, ok = {"basis": "086 readout, fixed 10k wallet, 1-minute detail; f00-f14 %/yr per half", "seeds": {}}, True
    for s in mx.SEEDS:
        a, b = net("VS", "wf", s), net(None, "wf", s)
        r = {"VS": {p: rd[p](net("VS", p, s)) for p in rd}, "MX": {p: rd[p](net(None, p, s)) for p in rd}}
        k = {e: min(1.0, float(b.stake_amount[b.era == e].sum() / a.stake_amount[a.era == e].sum())) for e in ERAS}
        r["gain"] = {e: round(r["VS"]["wf"][e] - r["MX"]["wf"][e], 2) for e in ERAS}
        r["gain_equal_stake"] = {e: round(r["VS"]["wf"][e] * k[e] - r["MX"]["wf"][e], 2) for e in ERAS}
        r["stake_ratio"] = {e: round(float(a.stake_amount[a.era == e].sum() / b.stake_amount[b.era == e].sum()), 3) for e in ERAS}
        r["peak_stake"] = {"VS": _peak(a), "MX": _peak(b)}
        u = 100 / mx.GC.WALLET
        d = a.set_index(["pair", "open_date"]).net.sub(b.set_index(["pair", "open_date"]).net, fill_value=0.0)
        era = d.index.get_level_values("open_date").to_series(index=d.index) >= pd.Timestamp("2024-12-21", tz="UTC")
        r["gain_by_pair"], r["gain_without_best_5"] = {}, {}
        for e in ERAS:
            x = d[era if e == "late" else ~era] * u / YEARS[e]
            r["gain_by_pair"][e] = {q: round(float(y), 2) for q, y in x.groupby(level="pair").sum().sort_values(ascending=False).items()}
            r["gain_without_best_5"][e] = round(float(x.sum() - x.nlargest(5).sum()), 2)
        ok &= all(r[g][e] > 0 for g in ("gain", "gain_equal_stake") for e in ERAS) and r["VS"]["y22"]["risk_met"]
        res["seeds"][f"s{s}"] = r
    pl = [mx._pct(net(v, "wf", 1)) for v in PL]
    res["placebos_s1"] = {e: sorted(x[e] for x in pl) for e in ERAS}
    beats = res["beats_placebos"] = {e: int(sum(res["seeds"]["s1"]["VS"]["wf"][e] > x[e] for x in pl)) for e in ERAS}
    res["seed_mean"] = {b: {e: round(float(np.mean([res["seeds"][f"s{s}"][b]["wf"][e] for s in mx.SEEDS])), 2) for e in ERAS} for b in ("VS", "MX")}
    kept = ok and min(beats.values()) >= 8
    res["tier"] = "KEPT_STRONG" if kept and min(beats.values()) == 10 else "KEPT" if kept else "DROPPED"
    res["cash_floor"] = {b: add_floor(res["seed_mean"][b]) for b in ("VS", "MX")}
    (OUT / "verdict.json").write_text(json.dumps(res, indent=1, default=str) + "\n")
    print(res["tier"], "seed mean", res["seed_mean"], "placebos beaten", beats)
    for s, r in res["seeds"].items():
        print(s, {k: r[k] for k in ("gain", "gain_equal_stake", "stake_ratio", "peak_stake", "gain_without_best_5")},
              "2022", r["VS"]["y22"]["y2022"], "vs", r["MX"]["y22"]["y2022"], "f15", r["VS"]["f15"], "vs", r["MX"]["f15"])
    return 0


if __name__ == "__main__":
    raise SystemExit({"pools": pools, "build": build, "keys": keys, "smoke": smoke, "seq": seq, "check": check,
                      "verdict": verdict, "freeze_f16": freeze_f16}[sys.argv[1]]())
