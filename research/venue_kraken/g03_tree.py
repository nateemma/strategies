"""073 g03 + Kraken tree combined sizer (preregistration_g03_tree.json): g03's book sized by the mean of g03's p_buy
percentile and the Kraken-native tree's percentile, vs g03 alone and the tree alone, 10 random placebos per seed.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.venue_kraken.g03_tree plans
    ... knots S fNN     # ONE fold per process: knots + thresholds on the Kraken validation tail (model seed S)
    ... apply           # thresholds -> the arm / tree-only plans
    ... keys            # refuse unless every arm / comparator / placebo class resolves to g03's model key (both seeds)
    ... share S         # the arm's realised agree share per fold -> NNNC/NNNC_CS_ARO_KN_G03T_PL_SHARE.py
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

FOLDS = GC.FOLDS
NNNC = GC.NNNC
ALL, EARLY = GC.ALL, GC.EARLY
DATA = STRAT.parents[1] / "user_data" / "data"
OUT = HERE / "g03_tree"
PL = GC.PL
# g03 plans whose fold classes give the model at each seed (seed 2: the _s2 classes made by the seed-2 training run)
G03_PLAN = {1: "kn_cs_aro_g03", 2: "kn_cs_aro_g03r2pick"}
ARM = {1: "kn_g03t", 2: "kn_g03t2"}                # arm run plans (kn_g03t2 is run with --seed 2)
TREE_ONLY = "kn_g03to"
# books -> (plan run id, seed)
BOOKS = {"arm_s1": (ARM[1], 1), "arm_s2": (ARM[2], 2), "tree_only": (TREE_ONLY, 1),
         "g03_s1": ("kn_cs_aro_g03", 1), "g03_s2": ("kn_cs_aro_g03r2", 2),
         **{f"pl{k[2:]}_s{s}": (f"kn_g03t_pl{k[2:]}", s) for k in PL for s in (1, 2)}}


def trades(book: str) -> pd.DataFrame:
    GC.BOOKS.update(BOOKS)                                    # g03_confirm.trades reads its BOOKS table
    return GC.trades(book)


def _derive(rid: str, src_id: str, cls: str, note: str) -> dict:
    p = copy.deepcopy(GC._plan(src_id))
    p.update(run_id=rid, base_strategy=cls, derived_from=src_id, note=f"073 g03 + tree: {note}")
    p.pop("threshold_picks", None)
    for f in p["folds"]:
        f.update(strategy_class=f"{cls}_{f['fold_id']}", arm_tag=f"{rid}_{f['fold_id']}", status="planned")
    GC._write(rid, p)
    return p


def plans() -> int:
    """arm plans (seed 1 from g03's plan, seed 2 from g03's seed-2 run plan), the tree-only plan, 10 placebo plans;
    placebo classes generated. Thresholds come later (apply)."""
    _derive(ARM[1], "kn_cs_aro_g03", "NNNC_CS_ARO_KN_G03T", "combined sizer, seed 1; thresholds from knots")
    _derive(ARM[2], "kn_cs_aro_g03r2", "NNNC_CS_ARO_KN_G03T", "combined sizer, seed 2 (run with --seed 2); thresholds from knots")
    _derive(TREE_ONLY, "kn_cs_aro_g03", "NNNC_CS_ARO_KN_G03TO", "tree-only comparator; thresholds from knots")
    for k in PL:
        cls = f"NNNC_CS_ARO_KN_G03T_{k}"
        (NNNC / f"{cls}.py").write_text(
            "# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301\n# type: ignore\n"
            f'"""073 g03 + tree placebo seed {int(k[2:])} (research/venue_kraken/g03_tree.py; GENERATED)."""\n'
            "import sys\nfrom pathlib import Path\n\nsys.path.append(str(Path(__file__).parent))\n\n"
            "from NNNC_CS_ARO_KN_G03T_PL import NNNC_CS_ARO_KN_G03T_PL  # noqa: E402\n\n\n"
            f"class {cls}(NNNC_CS_ARO_KN_G03T_PL):\n    AGREE_SEED = {int(k[2:])}\n")
        for c in (cls,):
            d = json.loads((NNNC / "NNNC_CS_ARO_KN_G03.json").read_text())
            d["strategy_name"] = c
            (NNNC / f"{c}.json").write_text(json.dumps(d, indent=4) + "\n")
        _derive(f"kn_g03t_pl{k[2:]}", "kn_cs_aro_g03", cls, "placebo matched to the arm's share; seed 2 via --seed 2")
    for c in ("NNNC_CS_ARO_KN_G03T", "NNNC_CS_ARO_KN_G03TO"):
        d = json.loads((NNNC / "NNNC_CS_ARO_KN_G03.json").read_text())
        d["strategy_name"] = c
        (NNNC / f"{c}.json").write_text(json.dumps(d, indent=4) + "\n")
    print("plans written")
    return 0


def _tree_lookup(fid: str) -> pd.Series:
    t = pd.read_parquet(DATA / "kraken_tree" / f"HGB_{fid}.parquet")
    t["date"] = pd.to_datetime(t["date"], utc=True)
    return t.set_index(["pair", "date"])["p_buy"].sort_index()


def knots(seed: int, fid: str) -> int:
    """g03's p_buy (this seed's model) and the tree's p_buy at the fold's Kraken validation-tail run starts -> the
    percentile knots, the arm's threshold (share 0.5) and, seed 1, the tree-only threshold (share 0.5)."""
    from _mix_sizer import pct
    from research.venue_kraken.retune import KRK, _kraken_context
    from research.width_relative import pick as WP

    _kraken_context()
    frames, _ = WP._frames(GC._plan(G03_PLAN[seed]), fid, None)
    pair, s = next(iter(frames.items()))                       # data check: Kraken candles
    k = pd.read_feather(KRK / f"{pair.replace('/', '_')}-15m.feather")
    k["date"] = pd.to_datetime(k["date"], utc=True)
    d = pd.to_datetime(s["date"].iloc[-1], utc=True)
    if not np.isclose(float(k.loc[k.date == d, "close"].iloc[0]), float(s["close"].iloc[-1]), rtol=1e-9):
        raise RuntimeError(f"{fid}: frames are not Kraken candles")
    tl = _tree_lookup(fid)
    a, c = [], []
    for pair, s in frames.items():
        rs = WP.run_starts(s["enter_long"].fillna(0).to_numpy() == 1)
        a.append(s["%predict_prob_buy"].to_numpy(float)[rs])
        ser = tl.loc[pair] if pair in tl.index.get_level_values(0) else pd.Series(dtype=float)
        c.append(pd.to_datetime(s["date"], utc=True).map(ser).to_numpy(float)[rs])
    a, c = np.concatenate(a), np.concatenate(c)
    kn = {"model": np.sort(a[np.isfinite(a)]).tolist(), "cmp": np.sort(c[np.isfinite(c)]).tolist()}
    kd = DATA / f"kraken_g03tree_s{seed}"
    kd.mkdir(parents=True, exist_ok=True)
    (kd / f"MIX_{fid}.json").write_text(json.dumps(kn))
    mix = np.nan_to_num(0.5 * (pct(a, kn["model"]) + pct(c, kn["cmp"])), nan=0.0)
    t, ach = WP.threshold_for_share(mix, 0.5)
    meta = {"fold": fid, "seed": seed, "run_starts": int(len(a)), "model_missing": int((~np.isfinite(a)).sum()),
            "tree_missing": int((~np.isfinite(c)).sum()), "arm": {"threshold": t, "achieved": round(ach, 4)},
            "rank_corr_model_tree": round(float(pd.Series(a).corr(pd.Series(c), method="spearman")), 4)}
    if seed == 1:
        tt, tach = WP.threshold_for_share(np.nan_to_num(c, nan=0.0), 0.5)
        meta["tree_only"] = {"threshold": tt, "achieved": round(tach, 4)}
    OUT.mkdir(exist_ok=True)
    (OUT / f"knots_s{seed}_{fid}.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(json.dumps(meta))
    return 0 if len(a) else 1


def apply() -> int:
    for rid, seed, key in ((ARM[1], 1, "arm"), (ARM[2], 2, "arm"), (TREE_ONLY, 1, "tree_only")):
        p = GC._plan(rid)
        m = {f: json.loads((OUT / f"knots_s{seed}_{f}.json").read_text())[key] for f in ALL}
        p["thresholds"] = {f: v["threshold"] for f, v in m.items()}
        p["threshold_picks"] = m
        GC._write(rid, p)
        print(rid, p["thresholds"])
    return 0


def _key(rid: str, fid: str, seed: int) -> str:
    """the model key the plan's fold class resolves to at `seed` (seed 2: the _s2 class, generated as run_folds does)"""
    import run_folds as rf
    from research.control_sizer.pick import _snapshot
    from research.model_check.adapters.nnnc import NNNCAdapter

    p = GC._plan(rid)
    f = next(x for x in p["folds"] if x["fold_id"] == fid)
    if seed != 1:
        f = dict(f, strategy_class=f"{f['strategy_class']}_s{seed}", model_dir=f"{f['model_dir']}_s{seed}")
    if not (NNNC / f"{f['strategy_class']}.py").is_file():
        rf.generate_fold(f, p["base_strategy"], p["family"], _snapshot(p), seed=seed)
    return NNNCAdapter().model_key(p, f)


def keys() -> int:
    bad = []
    for seed in (1, 2):
        rids = [ARM[seed]] + [f"kn_g03t_pl{k[2:]}" for k in PL] + ([TREE_ONLY] if seed == 1 else [])
        for fid in ALL:
            want = GC._expected_key("g03", seed, fid)
            for rid in rids:
                got = _key(rid, fid, seed if rid != ARM[2] else 2)
                if got != want:
                    bad.append((rid, seed, fid, got, want))
    print("model keys differing from g03's:", bad or "none")
    miss = [f for f in ALL for s in (1, 2) if not (STRAT / "saved_data" / "models" / GC._expected_key("g03", s, f)).is_dir()]
    print("g03 models missing:", miss or "none")
    return 1 if bad or miss else 0


def share(seed: int) -> int:
    t = trades(f"arm_s{seed}")
    s = {f: round(float(g.agree.mean()), 4) for f, g in t.groupby("fold_id")}
    p = NNNC / "NNNC_CS_ARO_KN_G03T_PL_SHARE.py"
    cur = {}
    if p.is_file():
        ns: dict = {}
        exec(p.read_text(), ns)
        cur = ns["AGREE_SHARE_REALISED"]
    cur[seed] = s
    from pprint import pformat

    p.write_text('"""Realised agree share of NNNC_CS_ARO_KN_G03T (g03 + tree) trades per fold, by model seed '
                 '(research/venue_kraken/g03_tree.py share; GENERATED)."""\n'
                 f"AGREE_SHARE_REALISED = {pformat(cur)}\n")
    print(seed, s)
    return 0


def _log_ok(book: str) -> list:
    rid, seed = BOOKS[book]
    bad = []
    for f in GC._tags(rid, seed)["folds"]:
        log = Path(f"/tmp/wf_arm_{f['arm_tag']}.log")
        txt = log.read_text(errors="ignore") if log.exists() else ""
        if (f"Using data directory: {GC.KRK_DIR}" not in txt
                or f"saved_data/models/{GC._expected_key('g03', seed, f['fold_id'])}/" not in txt):
            bad.append(f["fold_id"])
    return bad


def check() -> int:
    out = {"books": {}}
    cache = {b: trades(b) for b in BOOKS}
    key = lambda t: set(zip(t.pair, t.open_date.astype(str)))
    tree = {f: _tree_lookup(f) for f in ALL}
    for b, t in cache.items():
        r = {"trades": int(len(t)), "zero_trade_folds": sorted(set(ALL) - set(t.fold_id.unique())),
             "folds_bad_log": [] if b.startswith("g03") else _log_ok(b)}
        if not b.startswith("g03"):
            ref = cache["g03_s2" if b.endswith("s2") else "g03_s1"]
            r["entry_overlap_vs_g03"] = {e: round(len(key(t[t.era == e]) & key(ref[ref.era == e]))
                                                  / max(1, len(key(ref[ref.era == e]))), 4) for e in ("early", "late")}
            r["agree_share"] = {e: round(float(t[t.era == e].agree.mean()), 4) for e in ("early", "late")}
        if b in ("arm_s1", "arm_s2", "tree_only"):               # the tree score exists at the signal bar
            sig = pd.to_datetime(t.open_date, utc=True) - pd.Timedelta(minutes=15)
            have = [(p, d) in tree[f].index for p, d, f in zip(t.pair, sig, t.fold_id)]
            r["tree_score_missing_share"] = round(1 - float(np.mean(have)), 4)
        r["pass"] = bool(not r["zero_trade_folds"] and not r["folds_bad_log"]
                         and all(v >= 0.9 for v in r.get("entry_overlap_vs_g03", {}).values())
                         and all(0.3 <= v <= 0.7 for v in r.get("agree_share", {}).values() if b in ("arm_s1", "arm_s2", "tree_only"))
                         and r.get("tree_score_missing_share", 0) <= 0.01)
        out["books"][b] = r
        print(b, json.dumps(r))
    sm = {}
    for s in ("s1", "s2"):
        arm = cache[f"arm_{s}"]
        for e in ("early", "late"):
            a = float(arm[arm.era == e].agree.mean())
            pm = float(np.mean([cache[f"pl{k[2:]}_{s}"].pipe(lambda x: x[x.era == e]).agree.mean() for k in PL]))
            sm[f"{s}_{e}"] = {"arm_agree": round(a, 4), "placebo_mean_agree": round(pm, 4), "ratio": round(pm / a, 3)}
    out["share_match"] = sm
    kn = {f"s{s}_{f}": json.loads((OUT / f"knots_s{s}_{f}.json").read_text()) for s in (1, 2) for f in ALL}
    out["picks_achieved"] = {k: [v["arm"]["achieved"]] + ([v["tree_only"]["achieved"]] if "tree_only" in v else [])
                             for k, v in kn.items()}
    picks_ok = all(0.45 <= x <= 0.55 for v in out["picks_achieved"].values() for x in v)
    out["pass"] = bool(all(b["pass"] for b in out["books"].values()) and picks_ok
                       and all(0.5 <= v["ratio"] <= 1.5 for v in sm.values()))
    print("share match", json.dumps(sm), "\npicks ok", picks_ok, "\ninstrument", "PASS" if out["pass"] else "FAIL")
    (OUT / "instrument.json").write_text(json.dumps(out, indent=1) + "\n")
    return 0 if out["pass"] else 1


def verdict() -> int:
    ins = json.loads((OUT / "instrument.json").read_text())
    if not ins["pass"]:
        print("REFUSED: instrument failed -- INCONCLUSIVE, no P&L read")
        return 1
    r = {b: GC.pct(trades(b)) for b in BOOKS}
    halves = ("early", "late")
    tk = lambda b, e: r[b][f"{e}_taker"]
    beats = {s: {"vs_g03": all(tk(f"arm_{s}", e) > tk(f"g03_{s}", e) for e in halves),
                 "vs_tree_only": all(tk(f"arm_{s}", e) > tk("tree_only", e) for e in halves)} for s in ("s1", "s2")}
    ranks = {}
    for s in ("s1", "s2"):
        for e in halves:
            arm = tk(f"arm_{s}", e)
            pls = sorted(tk(f"pl{k[2:]}_{s}", e) for k in PL)
            ranks[f"{s}_{e}"] = {"beats": int(sum(arm > x for x in pls)), "of": len(pls), "arm": arm, "placebos_sorted": pls}
    comp = all(v["vs_g03"] and v["vs_tree_only"] for v in beats.values())
    plc = all(max(ranks[f"{s}_{e}"]["beats"] for e in halves) >= 6 for s in ("s1", "s2"))
    strong = all(v["beats"] == 10 for v in ranks.values())
    tier = "KEPT_STRONG" if comp and plc and strong else "KEPT" if comp and plc else "DROPPED"
    doc = {"tier": tier, "beats_comparators_both_halves": beats, "placebo_rule_both_seeds": plc,
           "gain_vs_g03_taker": {s: {e: round(tk(f"arm_{s}", e) - tk(f"g03_{s}", e), 2) for e in halves} for s in ("s1", "s2")},
           "gain_vs_tree_only_taker": {s: {e: round(tk(f"arm_{s}", e) - tk("tree_only", e), 2) for e in halves} for s in ("s1", "s2")},
           "seed_mean_taker": {g: {e: round((tk(f"{g}_s1", e) + tk(f"{g}_s2", e)) / 2, 2) for e in halves} for g in ("arm", "g03")},
           "placebo_ranks": ranks, "books_pct_per_year": r,
           "worthwhile_gt10_both_halves_taker": {b: all(tk(b, e) > 10 for e in halves) for b in ("arm_s1", "arm_s2")},
           "basis": "fixed wallet 10000 USD, Kraken fee tiers (tiers.with_tiers), early f00-f07 / late f08-f14"}
    (OUT / "verdict.json").write_text(json.dumps(doc, indent=1) + "\n")
    print(json.dumps({k: v for k, v in doc.items() if k != "books_pct_per_year"}, indent=1))
    return 0


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "knots":
        raise SystemExit(knots(int(sys.argv[2]), sys.argv[3]))
    if cmd == "share":
        raise SystemExit(share(int(sys.argv[2])))
    raise SystemExit({"plans": plans, "apply": apply, "keys": keys, "check": check, "verdict": verdict}[cmd]())
