"""Kraken g03 agree-stake downgrade arms (research/kraken_dg/preregistration.json): cap (1 h), market (median pair
24 h <= -8 %), both; each vs g03 at the same seed, 10 share-matched random-downgrade placebos per arm and seed.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.kraken_dg.dg plans
    ... keys            # refuse unless every arm / placebo fold class resolves to g03's model key at its seed
    ... share A S       # arm A's realised downgrade share per fold (seed S) -> NNNC/NNNC_CS_ARO_KN_G03_DG<A>_PL_SHARE.py
    ... check           # instrument; no P&L read
    ... verdict
"""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
STRAT = HERE.parents[1]
sys.path[:0] = [str(STRAT), str(STRAT / "evaluation"), str(STRAT / "NNNC")]

from research.venue_kraken import g03_confirm as GC  # noqa: E402
from research.venue_kraken import g03_tree as GT  # noqa: E402

NNNC = GC.NNNC
ALL, EARLY = GC.ALL, GC.EARLY
PL = GC.PL
OUT = HERE / "out"
SIDECAR = HERE / "sidecar"
KDATA = STRAT.parents[1] / GC.KRK_DIR
ARMS = {"C": "cap", "M": "market", "B": "both"}
SRC = {1: "kn_cs_aro_g03", 2: "kn_cs_aro_g03r2"}        # g03's run plans (thresholds per seed); seed 2 runs --seed 2
CAP_H, MKT_H, MKT_TH, MIN_PAIRS = 1, 24, -0.08, 6


def rid(a: str, seed: int, pl: str | None = None) -> str:
    return f"kn_dg{a.lower()}{'' if pl is None else '_' + pl.lower()}{'' if seed == 1 else '_2'}"


def cls(a: str, pl: str | None = None) -> str:
    return f"NNNC_CS_ARO_KN_G03_DG{a}" + ("" if pl is None else f"_{pl}")


BOOKS = {"g03_s1": ("kn_cs_aro_g03", 1), "g03_s2": ("kn_cs_aro_g03r2", 2),
         **{f"{a}_s{s}": (rid(a, s), s) for a in ARMS for s in (1, 2)},
         **{f"{a}{k}_s{s}": (rid(a, s, k), s) for a in ARMS for k in PL for s in (1, 2)}}


def trades(book: str) -> pd.DataFrame:
    GC.BOOKS.update(BOOKS)
    t = GC.trades(book)
    rid_, seed = BOOKS[book]
    t["cls"] = [f"{c}{'' if seed == 1 else '_s2'}" for c in
                (f"{GC._plan(rid_)['base_strategy']}_{f}" for f in t.fold_id)]
    return t


def _src(code: str) -> None:
    (NNNC / f"{code[0]}.py").write_text("# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301\n# type: ignore\n"
                                         f'"""{code[1]} (research/kraken_dg/dg.py; GENERATED)."""\n'
                                         "import sys\nfrom pathlib import Path\n\nsys.path.append(str(Path(__file__).parent))\n\n"
                                         + code[2])
    d = json.loads((NNNC / "NNNC_CS_ARO_KN_G03.json").read_text())
    d["strategy_name"] = code[0]
    (NNNC / f"{code[0]}.json").write_text(json.dumps(d, indent=4) + "\n")


def _derive(r: str, src_id: str, c: str, note: str) -> None:
    p = copy.deepcopy(GC._plan(src_id))
    p.update(run_id=r, base_strategy=c, derived_from=src_id, note=f"kraken_dg: {note}")
    for f in p["folds"]:
        f.update(strategy_class=f"{c}_{f['fold_id']}", arm_tag=f"{r}_{f['fold_id']}", status="planned")
    GC._write(r, p)


def plans() -> int:
    """3 arm classes, 3 placebo bases + 30 placebo classes (each with the g03 params json), and the plans: arm and
    placebo plans per seed, copied from g03's plan of that seed (its agree thresholds), seed 2 run with --seed 2."""
    for a, rule in ARMS.items():
        _src((cls(a), f"Kraken g03 downgrade arm '{rule}'",
              "from _dg_sizer import DowngradeMixin  # noqa: E402\n"
              "from NNNC_CS_ARO_KN_G03 import NNNC_CS_ARO_KN_G03  # noqa: E402\n\n\n"
              f"class {cls(a)}(DowngradeMixin, NNNC_CS_ARO_KN_G03):\n    DG_RULE = {rule!r}\n"))
        _src((cls(a, "PL"), f"placebo base for arm '{rule}': random downgrade at the arm's realised share",
              "from _dg_sizer import DowngradeMixin  # noqa: E402\n"
              "from NNNC_CS_ARO_KN_G03 import NNNC_CS_ARO_KN_G03  # noqa: E402\n\n\n"
              f"class {cls(a, 'PL')}(DowngradeMixin, NNNC_CS_ARO_KN_G03):\n    DG_RULE = 'placebo'\n"
              f"    DG_SHARE_MODULE = '{cls(a, 'PL')}_SHARE'\n"))
        for k in PL:
            _src((cls(a, k), f"placebo seed {int(k[2:])} for arm '{rule}'",
                  f"from {cls(a, 'PL')} import {cls(a, 'PL')}  # noqa: E402\n\n\n"
                  f"class {cls(a, k)}({cls(a, 'PL')}):\n    DG_SEED = {int(k[2:])}\n"))
        for s in (1, 2):
            _derive(rid(a, s), SRC[s], cls(a), f"arm {rule}, seed {s}")
            for k in PL:
                _derive(rid(a, s, k), SRC[s], cls(a, k), f"placebo {k} for arm {rule}, seed {s}")
    print("classes and plans written")
    return 0


def keys() -> int:
    bad = []
    for s in (1, 2):
        rids = [rid(a, s) for a in ARMS] + [rid(a, s, k) for a in ARMS for k in PL]
        for fid in ALL:
            want = GC._expected_key("g03", s, fid)
            for r in rids:
                got = GT._key(r, fid, s)
                if got != want:
                    bad.append((r, s, fid, got, want))
    print("model keys differing from g03's:", bad or "none")
    miss = [f for f in ALL for s in (1, 2) if not (STRAT / "saved_data" / "models" / GC._expected_key("g03", s, f)).is_dir()]
    print("g03 models missing:", miss or "none")
    return 1 if bad or miss else 0


def sidecar(t: pd.DataFrame) -> pd.DataFrame:
    """the agree decisions logged by each fold class, joined to the book's trades (agree trades only)"""
    rows = []
    for c in t.cls.unique():
        f = SIDECAR / f"{c}.jsonl"
        if f.is_file():
            rows += [dict(json.loads(x), cls=c) for x in f.read_text().splitlines() if x.strip()]
    d = pd.DataFrame(rows, columns=["pair", "time", "rule", "downgraded", "cap", "market_ret", "cls"])
    a = t[t.agree].copy()
    a["time"] = pd.to_datetime(a.open_date, utc=True)
    if len(d):
        d["time"] = pd.to_datetime(d.time, utc=True)
        d = d.drop_duplicates(["cls", "pair", "time"], keep="last")
    return a.merge(d, on=["cls", "pair", "time"], how="left")


def share(a: str, seed: int) -> int:
    j = sidecar(trades(f"{a}_s{seed}"))
    if j.downgraded.isna().any():
        raise SystemExit(f"REFUSED: {int(j.downgraded.isna().sum())} agree trades without a logged decision")
    s = {f: round(float(g.downgraded.astype(bool).mean()), 4) for f, g in j.groupby("fold_id")}
    s.update({f: 0.0 for f in ALL if f not in s})
    p = NNNC / f"{cls(a, 'PL')}_SHARE.py"
    cur: dict = {}
    if p.is_file():
        ns: dict = {}
        exec(p.read_text(), ns)
        cur = ns["DG_SHARE_REALISED"]
    cur[seed] = s
    from pprint import pformat

    p.write_text(f'"""Realised downgrade share of {cls(a)} agree trades per fold, by model seed '
                 '(research/kraken_dg/dg.py share; GENERATED)."""\n'
                 f"DG_SHARE_REALISED = {pformat(cur)}\n")
    print(a, seed, s)
    return 0


def _log_ok(book: str) -> list:
    r, seed = BOOKS[book]
    bad = []
    for f in GC._tags(r, seed)["folds"]:
        log = Path(f"/tmp/wf_arm_{f['arm_tag']}.log")
        txt = log.read_text(errors="ignore") if log.exists() else ""
        if (f"Using data directory: {GC.KRK_DIR}" not in txt
                or f"saved_data/models/{GC._expected_key('g03', seed, f['fold_id'])}/" not in txt):
            bad.append(f["fold_id"])
    return bad


def _market_table() -> pd.Series:
    """median whitelist-pair return over MKT_H hours, at every 15m bar (data files; recomputes the arm's measure)"""
    cfg = "\n".join(x for x in (STRAT / "config" / "config_wf_krk.json").read_text().splitlines() if not x.lstrip().startswith("//"))
    pairs = [p.split("/")[0] for p in json.loads(cfg)["exchange"]["pair_whitelist"]]
    px = pd.DataFrame({p: pd.read_feather(KDATA / f"{p}_USDT-15m.feather").assign(
        date=lambda d: pd.to_datetime(d.date, utc=True)).set_index("date").close for p in pairs}).sort_index()
    back = px.reindex(px.index - pd.Timedelta(hours=MKT_H), method="ffill")
    back.index = px.index
    return (px / back - 1).median(axis=1, skipna=True).where(((px / back - 1).notna().sum(axis=1)) >= MIN_PAIRS)


def _rule_check(a: str, j: pd.DataFrame, mkt: pd.Series) -> dict:
    """the arm did what it claims, from its own trades: cap = a full agree trade within CAP_H before; market =
    recomputed median return at the signal bar <= MKT_TH; stakes: downgraded agree ~ disagree stake, full ~ 2x."""
    out = {}
    dg = j.downgraded.astype(bool)
    if a in ("C", "B"):
        bad = 0
        full = j[~dg]
        for _, x in j.iterrows():
            fl = full[full.fold_id == x.fold_id]
            recent = bool(((fl.time <= x.time) & (fl.pair != x.pair) & (fl.time > x.time - pd.Timedelta(hours=CAP_H))).any())
            claimed = bool(x.cap) if a == "B" else bool(x.downgraded)
            bad += recent != claimed
        out["cap_mismatches"] = bad
    if a in ("M", "B"):
        sig = j.time - pd.Timedelta(minutes=15)
        rec = mkt.reindex(sig).to_numpy()
        logged = j.market_ret.astype(float).to_numpy()
        both = np.isfinite(rec) & np.isfinite(logged)
        out["market_max_abs_diff"] = float(np.max(np.abs(rec[both] - logged[both]))) if both.any() else None
        out["market_missing_share"] = round(float(1 - both.mean()), 4)
    return out


def check() -> int:
    out = {"books": {}}
    cache = {b: trades(b) for b in BOOKS}
    key = lambda t: set(zip(t.pair, t.open_date.astype(str)))
    mkt = _market_table()
    for b, t in cache.items():
        r = {"trades": int(len(t)), "zero_trade_folds": sorted(set(ALL) - set(t.fold_id.unique()))}
        if not b.startswith("g03"):
            r["folds_bad_log"] = _log_ok(b)
            ref = cache[f"g03_{b[-2:]}"]
            r["entry_overlap_vs_g03"] = {e: round(len(key(t[t.era == e]) & key(ref[ref.era == e]))
                                                  / max(1, len(key(ref[ref.era == e]))), 4) for e in ("early", "late")}
            j = sidecar(t)
            r["agree_without_decision"] = int(j.downgraded.isna().sum())
            dg = j.downgraded.fillna(False).astype(bool)
            r["downgrade_share"] = {e: round(float(dg[(j.era == e).to_numpy()].mean()), 4) for e in ("early", "late")}
            dis = t[~t.agree].stake_amount.median()
            r["stake_ratio_downgraded_vs_disagree"] = round(float(j[dg].stake_amount.median() / dis), 3) if dg.any() else None
            r["stake_ratio_full_vs_disagree"] = round(float(j[~dg].stake_amount.median() / dis), 3)
            a = b[0]
            if b[1:3] == "_s":
                r.update(_rule_check(a, j, mkt))
            r["pass"] = bool(not r["zero_trade_folds"] and not r["folds_bad_log"] and r["agree_without_decision"] == 0
                             and all(v >= 0.9 for v in r["entry_overlap_vs_g03"].values())
                             and (r["stake_ratio_downgraded_vs_disagree"] is None or 0.8 <= r["stake_ratio_downgraded_vs_disagree"] <= 1.25)
                             and r.get("cap_mismatches", 0) == 0
                             and (r.get("market_max_abs_diff") is None or r["market_max_abs_diff"] <= 1e-6)
                             and r.get("market_missing_share", 0) <= 0.01)
        else:
            r["pass"] = not r["zero_trade_folds"]
        out["books"][b] = r
        print(b, json.dumps(r))
    sm = {}
    for a in ARMS:
        for s in (1, 2):
            arm = out["books"][f"{a}_s{s}"]["downgrade_share"]
            for e in ("early", "late"):
                pm = float(np.mean([out["books"][f"{a}{k}_s{s}"]["downgrade_share"][e] for k in PL]))
                sm[f"{a}_s{s}_{e}"] = {"arm": arm[e], "placebo_mean": round(pm, 4),
                                       "ratio": round(pm / arm[e], 3) if arm[e] else None}
    out["share_match"] = sm
    arms_ok = all(0.05 <= out["books"][f"{a}_s{s}"]["downgrade_share"][e] <= 0.8 for a in ARMS for s in (1, 2) for e in ("early", "late"))
    out["pass"] = bool(all(b["pass"] for b in out["books"].values()) and arms_ok
                       and all(v["ratio"] is not None and 0.5 <= v["ratio"] <= 1.5 for v in sm.values()))
    print("share match", json.dumps(sm), "\narm shares in 0.05-0.8:", arms_ok, "\ninstrument", "PASS" if out["pass"] else "FAIL")
    OUT.mkdir(exist_ok=True)
    (OUT / "instrument.json").write_text(json.dumps(out, indent=1) + "\n")
    return 0 if out["pass"] else 1


def verdict() -> int:
    ins = json.loads((OUT / "instrument.json").read_text())
    if not ins["pass"]:
        print("REFUSED: instrument failed -- INCONCLUSIVE, no P&L read")
        return 1
    r = {b: GC.pct(trades(b)) for b in BOOKS}
    H = ("early", "late")
    tk = lambda b, e: r[b][f"{e}_taker"]
    doc = {"arms": {}, "basis": "taker %/yr, fixed wallet 10000 USD, Kraken fee tiers; early f00-f07 / late f08-f14",
           "books_pct_per_year": r}
    for a, rule in ARMS.items():
        comps = ["g03"] + (["C", "M"] if a == "B" else [])
        beats = {s: {c: all(tk(f"{a}_s{s}", e) > tk(f"{c}_s{s}", e) for e in H) for c in comps} for s in (1, 2)}
        ranks = {}
        for s in (1, 2):
            for e in H:
                x = tk(f"{a}_s{s}", e)
                pls = sorted(tk(f"{a}{k}_s{s}", e) for k in PL)
                ranks[f"s{s}_{e}"] = {"beats": int(sum(x > p for p in pls)), "arm": x, "placebos_sorted": pls}
        comp = all(all(v.values()) for v in beats.values())
        plc = all(max(ranks[f"s{s}_{e}"]["beats"] for e in H) >= 6 for s in (1, 2))
        strong = all(v["beats"] == 10 for v in ranks.values())
        tier = "KEPT_STRONG" if comp and plc and strong else "KEPT" if comp and plc else "DROPPED"
        doc["arms"][rule] = {
            "tier": tier, "beats_comparators_both_halves": beats, "placebo_rule_both_seeds": plc, "placebo_ranks": ranks,
            "gain_vs_g03_taker": {f"s{s}": {e: round(tk(f"{a}_s{s}", e) - tk(f"g03_s{s}", e), 2) for e in H} for s in (1, 2)},
            "seed_mean_taker": {e: round((tk(f"{a}_s1", e) + tk(f"{a}_s2", e)) / 2, 2) for e in H},
            "seed_mean_maker": {e: round((r[f"{a}_s1"][f"{e}_maker"] + r[f"{a}_s2"][f"{e}_maker"]) / 2, 2) for e in H},
            "worthwhile_gt10_both_halves_taker": {f"s{s}": all(tk(f"{a}_s{s}", e) > 10 for e in H) for s in (1, 2)}}
    doc["g03_seed_mean_taker"] = {e: round((tk("g03_s1", e) + tk("g03_s2", e)) / 2, 2) for e in H}
    (OUT / "verdict.json").write_text(json.dumps(doc, indent=1) + "\n")
    print(json.dumps({k: v for k, v in doc.items() if k != "books_pct_per_year"}, indent=1))
    return 0


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "share":
        raise SystemExit(share(sys.argv[2], int(sys.argv[3])))
    raise SystemExit({"plans": plans, "keys": keys, "check": check, "verdict": verdict}[cmd]())
