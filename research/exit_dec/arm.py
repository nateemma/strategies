"""090 phase B arm (research/exit_dec/preregistration_arm.json): the screen's frozen per-fold models deciding hold vs
exit inside the 1-minute backtest of HE2+S25+MX (NNNC/_exit_dec.py), against MX and random-hold placebos.

  arms      TPD (take-profit), TMD (time exits), TTD (both); f00-f14 and f15, seeds 1 and 2
  placebos  TPDP0-9, TMDP0-9: random holds at the arm's per-fold hold share; f00-f14 seed 1
  2022      not run: no model can be fitted before 2022 (forward-only), so every 2022 arm equals MX

    PYTHONPATH=.:evaluation:NNNC ../../.venv/bin/python -m research.exit_dec.arm build|keys|smoke|share|check|verdict
"""
from __future__ import annotations

import contextlib
import copy
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from research.exit_bound import xb
from research.exit_dec import dec
from research.kraken_mx import mx

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
SIDECAR = HERE / "sidecar"
ARMS = {"TPD": {"XD_TP": True}, "TMD": {"XD_TIME": True}, "TTD": {"XD_TP": True, "XD_TIME": True}}
PL = {f"{a}P{k}": {**ARMS[a], "XD_PL_SEED": k} for a in ("TPD", "TMD") for k in range(10)}
POINTS_OF = {"TPD": ("TP",), "TMD": ("TIME",), "TTD": ("TP", "TIME")}
G = xb.G
MX0 = xb.MX0
PERIODS = ("wf", "f15")


def _base(v: str) -> str:
    return v[:3]


def _seeds(v: str) -> tuple:
    return (1,) if v in PL else mx.SEEDS


def _periods(v: str) -> tuple:
    return ("wf",) if v in PL else PERIODS


def _var(v: str) -> dict:
    lo = v.lower()
    return {"CLS": {p: f"{MX0['CLS'][p]}{v}" for p in PERIODS}, "PARENT": {p: MX0["CLS"][p] for p in PERIODS},
            "RID": {"wf": lambda s, lo=lo: f"kn_he2s25mx{lo}_1m{'' if s == 1 else '_2'}",
                    "f15": lambda s, lo=lo: f"f15m_he2s25mx{lo}_{s}"},
            "BOOK": {"wf": f"MX{v}1m_s{{s}}", "f15": f"MX{v}_f15m_s{{s}}"},
            "REF": {p: MX0["BOOK"][p] for p in PERIODS}, "OUT": OUT / v}


for _v in [*ARMS, *PL]:
    _g = _var(_v)
    mx.mk.BOOKS.update({_g["BOOK"][p].format(s=s): (_g["RID"][p](s), s) for p in _periods(_v) for s in _seeds(_v)})
mx.mk.BOOKS["MXTTDsmoke"] = ("kn_mxttdsmoke", 1)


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


def _class(name: str, parent: str, attrs: dict) -> None:
    body = "".join(f"    {k} = {v!r}\n" for k, v in attrs.items())
    (mx.NNNC / f"{name}.py").write_text(
        "# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301\n# type: ignore\n"
        f'"""{name}: 090 exit-decision arm {attrs} on {parent} (research/exit_dec/arm.py; GENERATED)."""\n'
        "import sys\nfrom pathlib import Path\n\nsys.path.append(str(Path(__file__).parent))\n\n"
        f"from _exit_dec import ExitDecMixin  # noqa: E402\nfrom {parent} import {parent}  # noqa: E402\n\n\n"
        f"class {name}(ExitDecMixin, {parent}):\n{body}"
        f"    MODEL_KEY_IGNORED = ExitDecMixin.MODEL_KEY_IGNORED + {parent}.MODEL_KEY_IGNORED\n"
        f"    MODEL_KEY_METHODS_IGNORED = ExitDecMixin.MODEL_KEY_METHODS_IGNORED + {parent}.MODEL_KEY_METHODS_IGNORED\n")
    d = json.loads((mx.NNNC / f"{parent}.json").read_text())
    d["strategy_name"] = name
    (mx.NNNC / f"{name}.json").write_text(json.dumps(d, indent=4) + "\n")


def build() -> int:
    for v, attrs in {**ARMS, **PL}.items():
        g = _var(v)
        for p in _periods(v):
            _class(g["CLS"][p], g["PARENT"][p], attrs)
        for s in _seeds(v):
            src = MX0["RID"]["wf"](s)
            q, r = copy.deepcopy(mx.GC._plan(src)), g["RID"]["wf"](s)
            q.update(run_id=r, base_strategy=g["CLS"]["wf"], derived_from=src,
                     note=f"090 exit-decision arm {v} {attrs} on HE2 + S25 + MX f00-f14 at 1-minute detail, seed {s}")
            for f in q["folds"]:
                f.update(strategy_class=f"{g['CLS']['wf']}_{f['fold_id']}", arm_tag=f"{r}_{f['fold_id']}", status="planned")
            mx.GC._write(r, q)
            if "f15" in _periods(v):
                src = MX0["RID"]["f15"](s)
                mx.F._derive(g["RID"]["f15"](s), src, g["CLS"]["f15"], mx.CFG["f15"],
                             f"090 exit-decision arm {v} {attrs} on HE2 + S25 + MX on f15 at 1-minute detail, seed {s}",
                             mx.F._plan(src)["thresholds"]["f15"])
    q = copy.deepcopy(mx.GC._plan(_var("TTD")["RID"]["wf"](1)))
    q.update(run_id="kn_mxttdsmoke", note="090 arm smoke (TTD mechanics only, f14 seed 1; P&L not read)")
    q["folds"] = [dict(f, arm_tag=f"kn_mxttdsmoke_{f['fold_id']}") for f in q["folds"] if f["fold_id"] == "f14"]
    mx.GC._write("kn_mxttdsmoke", q)
    print("built")
    return 0


def keys() -> int:
    bad = []
    for v in [*ARMS, *PL]:
        g = _var(v)
        for s in _seeds(v):
            bad += [(v, "wf", s, f) for f in mx.GC.ALL if mx.GT._key(g["RID"]["wf"](s), f, s) != mx.GC._expected_key("g03", s, f)]
            if "f15" in _periods(v) and mx.F._key(g["RID"]["f15"](s), s) != mx.F.expected_key(f"g03_s{s}"):
                bad.append((v, "f15", s))
    print("model keys differing from MX's:", bad or "none")
    return 1 if bad else 0


# ---- decisions logged by the mixin --------------------------------------------------------------------------------
def _decisions(v: str, p: str, s: int) -> pd.DataFrame:
    g = _var(v)
    folds = mx.GC.ALL if p == "wf" else ("f15",)
    rows = []
    for f in folds:
        fp = SIDECAR / (f"{g['CLS'][p]}_{f}" + ("" if s == 1 else "_s2") + ".jsonl")
        if fp.is_file():
            rows += [json.loads(x) for x in fp.read_text().splitlines() if x.strip()]
    d = pd.DataFrame(rows)
    if len(d):
        d["open_date"] = pd.to_datetime(d.open, utc=True)
        d["time"] = pd.to_datetime(d.time, utc=True)
    return d


def _smoke_decisions() -> pd.DataFrame:
    fp = SIDECAR / f"{_var('TTD')['CLS']['wf']}_f14.jsonl"
    d = pd.DataFrame([json.loads(x) for x in fp.read_text().splitlines() if x.strip()])
    d["open_date"] = pd.to_datetime(d.open, utc=True)
    d["time"] = pd.to_datetime(d.time, utc=True)
    return d


def _agreement(dd: pd.DataFrame, p: str, s: int) -> dict:
    """arm decisions on base decision trades (same pair, open, reason, decision minute) vs the frozen model applied
    offline to the screen's facts; and the logged facts vs the screen's facts"""
    lab = dec._data()
    out = {}
    for point in ("TP", "TIME"):
        x = dd[(dd.point == point) & (dd.get("model") != "none")] if "model" in dd else dd[dd.point == point]
        if not len(x):
            continue
        ref = lab[(lab.point == point) & (lab.seed == s) & (lab.period == p)]
        j = x.merge(ref, left_on=["pair", "open_date", "fold"], right_on=["pair", "open_date", "fold_id"], suffixes=("", "_s"))
        j = j[(j.reason == j.reason_s) & (j.time == j.t)]
        held = []
        fact_ok = []
        for r in j.itertuples():
            m = json.loads((dec.ARM_MODELS / f"{point}_{r.fold}.json").read_text())
            xs = np.array([[getattr(r, c + "_s") if hasattr(r, c + "_s") else getattr(r, c) for c in dec.FEATS]])
            held.append(bool(dec.hold_from(m, xs)[0]) == bool(r.hold))
            lf = r.facts if isinstance(r.facts, dict) else {}
            lv = {c: (0.0 if lf.get(c) is None or lf[c] != lf[c] else lf[c]) for c in dec.FEATS}   # screen: NaN -> 0
            fact_ok.append(bool(lf) and all(np.isclose(lv[c], getattr(r, c), rtol=0, atol=1e-9) for c in dec.FEATS))
        out[point] = {"arm_decisions": int(len(x)), "matched_to_screen": int(len(j)),
                      "hold_agree": round(float(np.mean(held)), 4) if held else None,
                      "facts_agree": round(float(np.mean(fact_ok)), 4) if fact_ok else None,
                      "hold_share": round(float(x.hold.mean()), 4)}
    return out


def smoke() -> int:
    """TTD on f14 seed 1: mechanics only (decisions logged, agreement with the screen, MX mechanics); P&L not read"""
    t = mx.M1.trades("MXTTDsmoke")
    with use("TTD"):
        ev = mx._events("MXTTD1m_s1")
    d = _smoke_decisions()
    r = {"trades": int(len(t)), "decisions": d.point.value_counts().to_dict(), **mx._mech(t, ev),
         "agreement": _agreement(d.assign(fold="f14"), "wf", 1),
         "exit_reasons": t.exit_reason.value_counts().to_dict()}
    print(json.dumps(r, default=str))
    (OUT / "arm_smoke.json").write_text(json.dumps(r, indent=1, default=str) + "\n")
    a = r["agreement"]
    return 0 if all(v["hold_agree"] is not None and v["hold_agree"] >= 0.99 and v["facts_agree"] >= 0.99
                    for v in a.values()) else 1


def share() -> int:
    """per point and fold: the arm's hold share (seed 1, TPD for TP, TMD for TIME) -> out/arm_share.json (placebos)"""
    out = {}
    for v, point in (("TPD", "TP"), ("TMD", "TIME")):
        d = _decisions(v, "wf", 1)
        d = d[d.point == point]
        out[point] = {f: round(float(g.hold.mean()), 6) for f, g in d.groupby("fold")}
        for f in mx.GC.ALL:
            out[point].setdefault(f, 0.0)
    (OUT / "arm_share.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out))
    return 0


def check() -> int:
    out, ok_all = {"books": {}}, True
    base = {(p, s): mx.M1.trades(MX0["BOOK"][p].format(s=s)) for p in PERIODS for s in mx.SEEDS}
    for v in [*ARMS, *PL]:
        with use(v):
            for p in _periods(v):
                for s in _seeds(v):
                    b = mx.BOOK[p].format(s=s)
                    t, ev, ref = mx.M1.trades(b), mx._events(b), base[(p, s)]
                    dd = _decisions(v, p, s)
                    r = {"trades": int(len(t)), "folds_bad_log": mx._log_bad(b, p, mx._key_for(p, s)), **mx._mech(t, ev),
                         "entry_overlap_adj": xb._overlap_adj(ref, t),
                         "decisions": dd.point.value_counts().to_dict() if len(dd) else {}}
                    if p == "wf":
                        r["zero_trade_folds"] = sorted(set(mx.GC.ALL) - set(t.fold_id.unique()))
                    pts = POINTS_OF[_base(v)]
                    r["switch_ok"] = bool(len(dd)) and all((dd.point == q).any() for q in pts)
                    if v in ARMS:
                        r["agreement"] = _agreement(dd, p, s)
                        r["acting"] = {q: a["hold_share"] for q, a in r["agreement"].items()}
                        agree_ok = all(a["hold_agree"] is not None and a["hold_agree"] >= 0.99 and a["facts_agree"] >= 0.99
                                       for a in r["agreement"].values())
                        act_ok = all(0.01 <= x <= 0.99 for x in r["acting"].values()) if p == "wf" else True
                    else:
                        agree_ok = act_ok = True
                    ok = (r["trades"] > 0 and not r["folds_bad_log"] and not r.get("zero_trade_folds") and r["switch_ok"]
                          and agree_ok and act_ok and r["entry_overlap_adj"] >= 0.85
                          and not (r["custom_no_post"] or r["custom_unaccounted"] or r["fills_at_or_before_post"]
                                   or r["fills_off_post_price"]))
                    r["pass"] = bool(ok)
                    ok_all &= ok
                    out["books"][b] = r
                    print(b, json.dumps({k: r[k] for k in ("trades", "pass", "entry_overlap_adj", "decisions",
                                                           "folds_bad_log") if k in r}),
                          json.dumps(r.get("agreement", "")))
    # placebo share match (per half, seed 1): placebo hold share within 0.5-1.5 x the arm's
    sm = {}
    for a, point in (("TPD", "TP"), ("TMD", "TIME")):
        ad = _decisions(a, "wf", 1)
        for e, fs in (("early", mx.GC.ALL[:8]), ("late", mx.GC.ALL[8:])):
            ah = ad[(ad.point == point) & ad.fold.isin(fs)].hold.mean()
            ph = [_decisions(f"{a}P{k}", "wf", 1).pipe(lambda x: x[(x.point == point) & x.fold.isin(fs)].hold.mean())
                  for k in range(10)]
            sm[f"{a}_{e}"] = {"arm": round(float(ah), 4), "placebo_mean": round(float(np.mean(ph)), 4),
                              "ok": bool(0.5 * ah <= np.mean(ph) <= 1.5 * ah)}
            ok_all &= sm[f"{a}_{e}"]["ok"]
    out["share_match"] = sm
    out["model_hashes_ok"] = all(hashlib.sha256((dec.ARM_MODELS / n).read_bytes()).hexdigest() == h
                                 for n, h in json.loads((dec.ARM_MODELS / "hashes.json").read_text()).items())
    ok_all &= out["model_hashes_ok"]
    out["pass"] = bool(ok_all)
    print("share match", json.dumps(sm))
    print("instrument", "PASS" if ok_all else "FAIL")
    (OUT / "arm_instrument.json").write_text(json.dumps(out, indent=1, default=str) + "\n")
    return 0 if ok_all else 1


def verdict() -> int:
    if not json.loads((OUT / "arm_instrument.json").read_text())["pass"]:
        print("REFUSED: instrument failed -- no P&L read")
        return 1
    rd = {"wf": mx._pct, "f15": mx._f15}

    def book(v: str | None, p: str, s: int) -> dict:
        with use(v):
            return rd[p](xb._net(mx.BOOK[p].format(s=s)))

    res = {"basis": "086 readout: Kraken net (tiered fees, maker entries, MX maker exits), fixed 10k wallet, 1-minute "
                    "detail; f00-f14 %/yr per half, f15 % over the fold; 2022 = MX's (no arm model exists before 2023)",
           "MX": {f"s{s}": {p: book(None, p, s) for p in PERIODS} for s in mx.SEEDS}, "arms": {}}
    mxm = {e: float(np.mean([res["MX"][f"s{s}"]["wf"][e] for s in mx.SEEDS])) for e in ("early", "late")}
    for a in ARMS:
        r = {f"s{s}": {p: book(a, p, s) for p in PERIODS} for s in mx.SEEDS}
        mean = {e: round(float(np.mean([r[f"s{s}"]["wf"][e] for s in mx.SEEDS])), 2) for e in ("early", "late")}
        r["seed_mean"] = mean
        r["gain_vs_MX"] = {e: round(mean[e] - mxm[e], 2) for e in mean}
        r["beats_MX"] = {e: bool(mean[e] > mxm[e] and all(r[f"s{s}"]["wf"][e] > res["MX"][f"s{s}"]["wf"][e]
                                                            for s in mx.SEEDS)) for e in mean}
        if a in ("TPD", "TMD"):
            pl = [book(f"{a}P{k}", "wf", 1) for k in range(10)]
            r["placebos_s1"] = {e: sorted(x[e] for x in pl) for e in ("early", "late")}
            r["beats_placebos"] = {e: int(sum(r["s1"]["wf"][e] > x[e] for x in pl)) for e in ("early", "late")}
            kept = all(r["beats_MX"].values()) and max(r["beats_placebos"].values()) >= 6
            strong = kept and min(r["beats_placebos"].values()) == 10
            r["tier"] = "KEPT_STRONG" if strong else ("KEPT" if kept else "DROPPED")
        res["arms"][a] = r
    t = res["arms"]["TTD"]
    singles_kept = all(res["arms"][a]["tier"] != "DROPPED" for a in ("TPD", "TMD"))
    beats_singles = all(t["seed_mean"][e] > res["arms"][a]["seed_mean"][e] for a in ("TPD", "TMD") for e in ("early", "late"))
    t["tier"] = ("KEPT" if singles_kept and all(t["beats_MX"].values()) and beats_singles
                 else "REPORTED (needs both singles kept)" if not singles_kept else "DROPPED")
    (OUT / "arm_verdict.json").write_text(json.dumps(res, indent=1, default=str) + "\n")
    print("MX seed mean", {e: round(x, 2) for e, x in mxm.items()})
    for a, r in res["arms"].items():
        print(a, r["tier"], "mean", r["seed_mean"], "vs MX", r["gain_vs_MX"], "placebos", r.get("beats_placebos"),
              "f15", {s: r[s]["f15"] for s in ("s1", "s2")})
    return 0


if __name__ == "__main__":
    raise SystemExit({"build": build, "keys": keys, "smoke": smoke, "share": share, "check": check,
                      "verdict": verdict}[sys.argv[1]]())
