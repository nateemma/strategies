"""Kraken crash-entry guard study (research/kraken_crash/preregistration.json): arms on g03, f00-f14, seeds 1+2.

  A1  no new entry while >= 5 of the 10 traded pairs are down >= 5 % over the last 4 hours (16 bars), at the signal
      bar or any of the 7 bars before it (2-hour cool-off)
  A2  the same, when BTC is down >= 3 % over the last 4 hours
  B   the 24-hour stop grace's backstop -0.27 -> -0.15 (the framework default level); no entries removed
  A1/A2 placebos (10 per seed each): whole signal runs removed at random at the arm's realised removed-trade share

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.kraken_crash.crash flags|plans|keys|share S|check|verdict
"""
from __future__ import annotations

import copy
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
STRAT = HERE.parents[1]
sys.path[:0] = [str(STRAT), str(STRAT / "evaluation"), str(STRAT / "NNNC")]

from research.kraken_maker import mk  # noqa: E402

GC, GT = mk.GC, mk.GT
ALL, EARLY, LATE, H, PL = GC.ALL, GC.EARLY, GC.LATE, mk.H, mk.PL
NNNC = GC.NNNC
KRK = STRAT.parent / "data" / "kraken_priced"
TRADED = ("ZEC", "XRP", "SOL", "LINK", "NEAR", "AAVE", "AVAX", "LTC", "BCH", "DOT")
LOOKBACK, COOL = 16, 8                    # 4 h return; flagged at the bar or any of the 7 before (2 h)
DEFS = {"A1": dict(kind="breadth", drop=-0.05, min_pairs=5), "A2": dict(kind="btc", drop=-0.03)}
GRACE_B = -0.15
SIDECAR = HERE / "sidecar"
OUT = HERE / "out"
SRC = mk.SRC                              # g03 plans per seed
CLS = {"A1": "NNNC_CS_ARO_KN_G03_CGA1", "A2": "NNNC_CS_ARO_KN_G03_CGA2", "B": "NNNC_CS_ARO_KN_G03_CGB"}


def rid(a: str, seed: int, pl: str | None = None) -> str:
    return f"kn_cg{a.lower()}{'' if pl is None else '_' + pl.lower()}{'' if seed == 1 else '_2'}"


def pcls(a: str, pl: str) -> str:
    return f"NNNC_CS_ARO_KN_G03_CG{a}_{pl}"


BOOKS = {**{f"{a}_s{s}": (rid(a, s), s) for a in CLS for s in (1, 2)},
         **{f"{a}{k}_s{s}": (rid(a, s, k), s) for a in ("A1", "A2") for k in PL for s in (1, 2)}}
mk.BOOKS.update(BOOKS)                    # mk.trades / net / pct read books from mk.BOOKS (g03_s1 / g03_s2 there already)


# ---- flags (computed from closes at or before each bar: no lookahead) --------------------------------------------
def _close(sym: str) -> pd.Series:
    d = pd.read_feather(KRK / f"{sym}_USDT-15m.feather")
    return d.set_index(pd.to_datetime(d["date"], utc=True))["close"]


def flag_series(defn: dict) -> pd.Series:
    if defn["kind"] == "breadth":
        r = pd.concat({s: _close(s).pct_change(LOOKBACK) for s in TRADED}, axis=1)
        raw = (r <= defn["drop"]).sum(axis=1) >= defn["min_pairs"]
    else:
        raw = _close("BTC").pct_change(LOOKBACK) <= defn["drop"]
    return raw.astype(int).rolling(COOL, min_periods=1).max().astype(bool)     # past COOL bars only


def flags() -> int:
    for k, defn in DEFS.items():
        f = flag_series(defn)
        f = f[(f.index >= "2022-01-01")]
        on = [t.strftime("%Y-%m-%dT%H:%M") for t in f[f].index]
        doc = {"definition": k, **defn, "lookback_bars": LOOKBACK, "cooloff_bars": COOL, "flagged": on,
               "share_of_bars": {y: round(float(f[f.index.year == y].mean()), 4) for y in sorted(set(f.index.year))}}
        (HERE / f"flags_{k}.json").write_text(json.dumps(doc) + "\n")
        print(k, "flagged bars", len(on), doc["share_of_bars"])
    return 0


# ---- classes, plans, keys --------------------------------------------------------------------------------------
def _grace_snapshot(src_plan: dict) -> tuple[str, str]:
    p = json.loads((STRAT.parents[1] / src_plan["params_snapshot"]).read_text())
    p["params"]["sell"]["stoploss_grace_level"] = GRACE_B
    dst = STRAT / "evaluation" / "folds" / "params_kn_cg_grace15.json"
    blob = (json.dumps(p, indent=1) + "\n").encode()
    dst.write_bytes(blob)
    return str(dst.relative_to(STRAT.parents[1])), hashlib.sha256(blob).hexdigest()[:16]


def _derive(r: str, src_id: str, c: str, note: str, grace: bool) -> None:
    p = copy.deepcopy(GC._plan(src_id))
    p.update(run_id=r, base_strategy=c, derived_from=src_id, note=f"kraken_crash: {note}")
    if grace:
        p["params_snapshot"], p["params_sha"] = _grace_snapshot(p)
    for f in p["folds"]:
        f.update(strategy_class=f"{c}_{f['fold_id']}", arm_tag=f"{r}_{f['fold_id']}", status="planned")
    GC._write(r, p)


def plans() -> int:
    mix = "from _crash_guard import CrashGuardMixin  # noqa: E402\nfrom NNNC_CS_ARO_KN_G03 import NNNC_CS_ARO_KN_G03  # noqa: E402\n\n\n"
    for a in ("A1", "A2"):
        mk._src(CLS[a], f"Kraken g03 crash-entry guard {a}", mix + f"class {CLS[a]}(CrashGuardMixin, NNNC_CS_ARO_KN_G03):\n    CG_DEF = '{a}'\n")
        for k in PL:
            mk._src(pcls(a, k), f"{a} placebo seed {int(k[2:])}",
                    mix + f"class {pcls(a, k)}(CrashGuardMixin, NNNC_CS_ARO_KN_G03):\n    CG_PL_DEF = '{a}'\n    CG_PL_SEED = {int(k[2:])}\n")
    mk._src(CLS["B"], "Kraken g03, grace backstop -0.15 (params snapshot)",
            "from NNNC_CS_ARO_KN_G03 import NNNC_CS_ARO_KN_G03  # noqa: E402\n\n\n"
            f"class {CLS['B']}(NNNC_CS_ARO_KN_G03):\n    pass\n")
    for s in (1, 2):
        for a in CLS:
            _derive(rid(a, s), SRC[s], CLS[a], f"arm {a}, seed {s}", a == "B")
        for a in ("A1", "A2"):
            for k in PL:
                _derive(rid(a, s, k), SRC[s], pcls(a, k), f"{a} placebo {k}, seed {s}", False)
    # placebo share module: written by `share`; a stub so classes import before the arms have run
    p = NNNC / "NNNC_CS_ARO_KN_G03_CG_SHARE.py"
    if not p.is_file():
        p.write_text('"""Realised removed-trade share of the crash-guard arms per model seed and fold (research/kraken_crash/crash.py share; GENERATED)."""\nCG_SHARE_REALISED = {}\n')
    print("classes and plans written")
    return 0


def keys() -> int:
    bad = []
    for s in (1, 2):
        for b, (r, bs) in BOOKS.items():
            if bs != s:
                continue
            want = {f: GC._expected_key("g03", s, f) for f in ALL}
            bad += [(r, s, f) for f in ALL if GT._key(r, f, s) != want[f]]
    print("model keys differing from g03's:", bad or "none")
    return 1 if bad else 0


# ---- sidecar, share ---------------------------------------------------------------------------------------------
def _fold_cls(book: str, fid: str) -> str:
    r, s = BOOKS[book]
    return f"{GC._plan(r)['base_strategy']}_{fid}" + ("" if s == 1 else "_s2")


def sidecar(book: str) -> pd.DataFrame:
    rows = []
    for fid in ALL:
        f = SIDECAR / f"{_fold_cls(book, fid)}.jsonl"
        if f.is_file():
            rows += [dict(json.loads(x), fold_id=fid) for x in f.read_text().splitlines() if x.strip()]
    return pd.DataFrame(rows)


def share(seed: int) -> int:
    """the arm's realised removed-trade share per fold: max(0, 1 - arm trades / g03 trades) (same seed)"""
    p = NNNC / "NNNC_CS_ARO_KN_G03_CG_SHARE.py"
    ns: dict = {}
    exec(p.read_text(), ns)
    cur = ns["CG_SHARE_REALISED"]
    ref = mk.trades(f"g03_s{seed}").fold_id.value_counts()
    for a in ("A1", "A2"):
        n = mk.trades(f"{a}_s{seed}").fold_id.value_counts()
        cur.setdefault(a, {})[seed] = {f: round(max(0.0, 1 - n.get(f, 0) / ref[f]), 4) for f in ALL}
        print(a, "removed-trade share seed", seed, cur[a][seed])
    from pprint import pformat

    p.write_text('"""Realised removed-trade share of the crash-guard arms per model seed and fold (research/kraken_crash/crash.py share; '
                 f'GENERATED)."""\nCG_SHARE_REALISED = {pformat(cur)}\n')
    return 0


# ---- instrument ------------------------------------------------------------------------------------------------
def check() -> int:
    out = {"books": {}}
    cache = {b: mk.trades(b) for b in ("g03_s1", "g03_s2", *BOOKS)}
    key = lambda t: set(zip(t.pair, t.open_date.astype(str)))
    fl = {a: set(json.loads((HERE / f"flags_{a}.json").read_text())["flagged"]) for a in ("A1", "A2")}
    for b in BOOKS:
        t = cache[b]
        a, s = b.split("_")[0], b[-2:]
        ref = cache[f"g03_{s}"]
        r = {"trades": int(len(t)), "zero_trade_folds": sorted(set(ALL) - set(t.fold_id.unique())),
             "folds_bad_log": mk._log_ok(b) if b in mk.BOOKS else [],
             "entry_overlap_vs_g03": {e: round(len(key(t[t.era == e]) & key(ref[ref.era == e])) / max(1, len(key(ref[ref.era == e]))), 4) for e in H}}
        ok = not (r["zero_trade_folds"] or r["folds_bad_log"])
        sig = (t.open_date.dt.floor("15min") - pd.Timedelta(minutes=15)).dt.strftime("%Y-%m-%dT%H:%M")
        if a in ("A1", "A2"):
            d = sidecar(b)
            r["removed_signal_bars"] = int(d.removed_bars.sum()) if len(d) else 0
            r["runs_touched"] = int(d.runs_touched.sum()) if len(d) else 0
            r["removed_trade_share"] = {e: round(max(0.0, 1 - (t.era == e).sum() / (ref.era == e).sum()), 4) for e in H}
            r["traded_at_flagged_signal"] = int(sig.isin(fl[a]).sum())
            rsig = (ref.open_date.dt.floor("15min") - pd.Timedelta(minutes=15)).dt.strftime("%Y-%m-%dT%H:%M")
            unfl = ref[~rsig.isin(fl[a]).to_numpy()]                    # amendment 1: unflagged g03 entries are kept
            r["unflagged_g03_kept"] = {e: round(len(key(unfl[unfl.era == e]) & key(t[t.era == e])) / max(1, len(key(unfl[unfl.era == e]))), 4) for e in H}
            ok &= r["removed_signal_bars"] > 0 and r["traded_at_flagged_signal"] == 0 and min(r["unflagged_g03_kept"].values()) >= 0.95
        elif a == "B":
            sl = t[(t.exit_reason == "stop_loss") & ((t.close_date - t.open_date) < pd.Timedelta(hours=24))]
            ret = (sl.close_rate / sl.open_rate - 1)
            r["grace_stop_outs"] = int(len(sl))
            r["grace_stop_below_level"] = int((ret < GRACE_B - 0.01).sum())        # gaps through the level are reported
            r["grace_stop_returns"] = [round(float(x), 4) for x in ret.sort_values().head(10)]
            ok &= len(sl) > 0 and min(r["entry_overlap_vs_g03"].values()) >= 0.85
        else:                                                                       # placebos
            d = sidecar(b)
            r["runs_removed"] = int(d.runs_removed.sum()) if len(d) else 0
            r["removed_trade_share"] = {e: round(max(0.0, 1 - (t.era == e).sum() / (ref.era == e).sum()), 4) for e in H}
            ok &= r["runs_removed"] > 0 and min(r["entry_overlap_vs_g03"].values()) >= 0.3
        r["pass"] = bool(ok)
        out["books"][b] = r
        print(b, json.dumps(r))
    sm = {}
    for a in ("A1", "A2"):
        for s in (1, 2):
            for e in H:
                arm = out["books"][f"{a}_s{s}"]["removed_trade_share"][e]
                pm = float(np.mean([out["books"][f"{a}{k}_s{s}"]["removed_trade_share"][e] for k in PL]))
                sm[f"{a}_s{s}_{e}"] = {"arm": arm, "placebo_mean": round(pm, 4), "ratio": round(pm / arm, 3) if arm else None}
    out["share_match"] = sm
    ratios_ok = all((v["arm"] < 0.02) or (v["ratio"] is not None and 0.5 <= v["ratio"] <= 1.5) for v in sm.values())
    out["pass"] = bool(all(b["pass"] for b in out["books"].values()) and ratios_ok)
    print("share match", json.dumps(sm), "\ninstrument", "PASS" if out["pass"] else "FAIL")
    OUT.mkdir(exist_ok=True)
    (OUT / "instrument.json").write_text(json.dumps(out, indent=1) + "\n")
    return 0 if out["pass"] else 1


# ---- verdict ---------------------------------------------------------------------------------------------------
def verdict() -> int:
    ins = json.loads((OUT / "instrument.json").read_text())
    if not ins["pass"]:
        print("REFUSED: instrument failed -- INCONCLUSIVE, no P&L read")
        return 1
    from research.cash_hurdle.cash import add_floor

    r = {b: mk.pct(b, mk.trades(b)) for b in ("g03_s1", "g03_s2", *BOOKS)}
    v = lambda b, e: r[b][e]
    doc = {"basis": "%/yr at a fixed 10,000 USD wallet, Kraken fee tiers by the book's volume, all taker (+2 bp per leg); "
                    "15-minute candles; early f00-f07 / late f08-f14", "books_pct_per_year": r, "arms": {}}
    basis = "Kraken fee tiers (taker), 15-minute candles, 10,000 USD wallet"
    for a in CLS:
        beats = {s: all(v(f"{a}_s{s}", e) > v(f"g03_s{s}", e) for e in H) for s in (1, 2)}
        d = {"beats_g03_both_halves": beats,
             "gain_vs_g03": {f"s{s}": {e: round(v(f"{a}_s{s}", e) - v(f"g03_s{s}", e), 2) for e in H} for s in (1, 2)},
             "seed_mean": {e: round((v(f"{a}_s1", e) + v(f"{a}_s2", e)) / 2, 2) for e in H}}
        d["cash_floor"] = {**{f"s{s}": add_floor({e: v(f"{a}_s{s}", e) for e in H}, basis=basis) for s in (1, 2)},
                           "seed_mean": add_floor(d["seed_mean"], basis=basis)}
        comp = all(beats.values())
        if a in ("A1", "A2"):
            ranks = {}
            for s in (1, 2):
                for e in H:
                    x = v(f"{a}_s{s}", e)
                    pls = sorted(v(f"{a}{k}_s{s}", e) for k in PL)
                    ranks[f"s{s}_{e}"] = {"beats": int(sum(x > p for p in pls)), "arm": x, "placebos_sorted": pls}
            plc = all(max(ranks[f"s{s}_{e}"]["beats"] for e in H) >= 6 for s in (1, 2))
            strong = all(x["beats"] == 10 for x in ranks.values())
            d.update(placebo_ranks=ranks, placebo_rule_both_seeds=plc,
                     tier="KEPT_STRONG" if comp and plc and strong else "KEPT" if comp and plc else "DROPPED")
        else:
            d["tier"] = "KEPT" if comp else "DROPPED"
        doc["arms"][a] = d
    doc["g03_seed_mean"] = {e: round((v("g03_s1", e) + v("g03_s2", e)) / 2, 2) for e in H}
    doc["A_vs_B_seed_mean"] = {a: {e: round(doc["arms"][a]["seed_mean"][e] - doc["arms"]["B"]["seed_mean"][e], 2) for e in H} for a in ("A1", "A2")}
    (OUT / "verdict.json").write_text(json.dumps(doc, indent=1) + "\n")
    print(json.dumps({k: x for k, x in doc.items() if k != "books_pct_per_year"}, indent=1))
    return 0


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "share":
        raise SystemExit(share(int(sys.argv[2])))
    raise SystemExit({"flags": flags, "plans": plans, "keys": keys, "check": check, "verdict": verdict}[cmd]())
