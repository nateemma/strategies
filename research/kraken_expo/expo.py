"""080 Kraken crash-exposure limits (research/kraken_expo/preregistration.json): arms on g03, f00-f14, seeds 1+2.

  S  an entry at an A1-flagged signal bar (079's breadth flag) gets half the book's stake
  K  at an A1-flagged signal bar, no new entry while >= 3 trades entered at flagged bars are still open
  placebos (10 per arm and seed): S halves random entries at the arm's realised scaled share of trades; K removes
  random A1-flagged signal runs (their flagged bars) at the share that matches the arm's removed-trade share

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.kraken_expo.expo plans|keys|share S|check|verdict
"""
from __future__ import annotations

import copy
import importlib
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
ALL, H, PL = GC.ALL, mk.H, mk.PL
NNNC = GC.NNNC
SRC = mk.SRC
SIDECAR = HERE / "sidecar"
OUT = HERE / "out"
FLAGS = STRAT / "research" / "kraken_crash" / "flags_A1.json"
CLS = {"S": "NNNC_CS_ARO_KN_G03_CES", "K": "NNNC_CS_ARO_KN_G03_CEK"}
SCALE, K = 0.5, 3
SHARE_MOD = "NNNC_CS_ARO_KN_G03_CE_SHARE"


def rid(a: str, seed: int, pl: str | None = None) -> str:
    return f"kn_ce{a.lower()}{'' if pl is None else '_' + pl.lower()}{'' if seed == 1 else '_2'}"


def pcls(a: str, pl: str) -> str:
    return f"{CLS[a]}_{pl}"


BOOKS = {**{f"{a}_s{s}": (rid(a, s), s) for a in CLS for s in (1, 2)},
         **{f"{a}{k}_s{s}": (rid(a, s, k), s) for a in CLS for k in PL for s in (1, 2)}}
mk.BOOKS.update(BOOKS)


def _flags() -> set:
    return set(json.loads(FLAGS.read_text())["flagged"])


def _sig(t: pd.DataFrame) -> pd.Series:
    return (t.open_date.dt.floor("15min") - pd.Timedelta(minutes=15)).dt.strftime("%Y-%m-%dT%H:%M")


def _key(t: pd.DataFrame) -> set:
    return set(zip(t.pair, t.open_date.astype(str)))


# ---- classes, plans, keys --------------------------------------------------------------------------------------
def _derive(r: str, src_id: str, c: str, note: str) -> None:
    p = copy.deepcopy(GC._plan(src_id))
    p.update(run_id=r, base_strategy=c, derived_from=src_id, note=f"kraken_expo: {note}")
    for f in p["folds"]:
        f.update(strategy_class=f"{c}_{f['fold_id']}", arm_tag=f"{r}_{f['fold_id']}", status="planned")
    GC._write(r, p)


def plans() -> int:
    mix = "from _crash_expo import CrashExposureMixin  # noqa: E402\nfrom NNNC_CS_ARO_KN_G03 import NNNC_CS_ARO_KN_G03  # noqa: E402\n\n\n"
    what = {"S": f"half stake ({SCALE}) at A1-flagged signal bars", "K": f"cap of {K} open crash-entered trades"}
    for a in CLS:
        mk._src(CLS[a], f"Kraken g03 crash exposure {a}: {what[a]}",
                mix + f"class {CLS[a]}(CrashExposureMixin, NNNC_CS_ARO_KN_G03):\n    CE_MODE = '{a}'\n    CE_SCALE = {SCALE}\n    CE_K = {K}\n")
        for k in PL:
            mk._src(pcls(a, k), f"{a} placebo seed {int(k[2:])}",
                    mix + f"class {pcls(a, k)}(CrashExposureMixin, NNNC_CS_ARO_KN_G03):\n    CE_MODE = '{a}'\n    CE_SCALE = {SCALE}\n    CE_PL_SEED = {int(k[2:])}\n")
    for s in (1, 2):
        for a in CLS:
            _derive(rid(a, s), SRC[s], CLS[a], f"arm {a}, seed {s}")
            for k in PL:
                _derive(rid(a, s, k), SRC[s], pcls(a, k), f"{a} placebo {k}, seed {s}")
    p = NNNC / f"{SHARE_MOD}.py"
    if not p.is_file():
        p.write_text('"""Placebo shares of the crash-exposure arms per model seed and fold (research/kraken_expo/expo.py share; GENERATED)."""\nCE_SHARE_REALISED = {}\n')
    print("classes and plans written")
    return 0


def keys() -> int:
    bad = []
    for b, (r, s) in BOOKS.items():
        bad += [(r, s, f) for f in ALL if GT._key(r, f, s) != GC._expected_key("g03", s, f)]
    print("model keys differing from g03's:", bad or "none")
    return 1 if bad else 0


# ---- sidecar, share ---------------------------------------------------------------------------------------------
def sidecar(book: str) -> pd.DataFrame:
    r, s = BOOKS[book]
    rows = []
    for fid in ALL:
        f = SIDECAR / (f"{GC._plan(r)['base_strategy']}_{fid}" + ("" if s == 1 else "_s2") + ".jsonl")
        if f.is_file():
            rows += [dict(json.loads(x), fold_id=fid) for x in f.read_text().splitlines() if x.strip()]
    return pd.DataFrame(rows)


def _scaled(book: str, t: pd.DataFrame) -> pd.Series:
    """per trade: was its stake scaled (last stake decision for that pair and entry time)"""
    d = sidecar(book)
    d = d[d.event == "stake"].drop_duplicates(["pair", "time"], keep="last")
    m = {(p, x): sc for p, x, sc in zip(d.pair, d.time, d.scaled)}
    return pd.Series([bool(m.get((p, o.isoformat()), False)) for p, o in zip(t.pair, t.open_date)], index=t.index)


def share(seed: int) -> int:
    """S: the arm's scaled share of trades per fold. K: q = removed-trade share of K / that of 079's A1 (the same
    flagged runs removed in full), capped at 1 -- the probability that a flagged run is removed."""
    p = NNNC / f"{SHARE_MOD}.py"
    ns: dict = {}
    exec(p.read_text(), ns)
    cur = ns["CE_SHARE_REALISED"]
    t = mk.trades(f"S_s{seed}")
    sc = _scaled(f"S_s{seed}", t)
    cur.setdefault("S", {})[seed] = {f: round(float(sc[t.fold_id == f].mean()), 4) if (t.fold_id == f).any() else 0.0 for f in ALL}
    a1 = importlib.import_module("NNNC_CS_ARO_KN_G03_CG_SHARE").CG_SHARE_REALISED["A1"][seed]
    ref = mk.trades(f"g03_s{seed}").fold_id.value_counts()
    n = mk.trades(f"K_s{seed}").fold_id.value_counts()
    sk = {f: max(0.0, 1 - n.get(f, 0) / ref[f]) for f in ALL}
    cur.setdefault("K", {})[seed] = {f: round(min(1.0, sk[f] / a1[f]), 4) if a1[f] > 0 else 0.0 for f in ALL}
    print("seed", seed, "S scaled share", cur["S"][seed], "\n  K run-removal q", cur["K"][seed])
    from pprint import pformat

    p.write_text('"""Placebo shares of the crash-exposure arms per model seed and fold (research/kraken_expo/expo.py share; '
                 f'GENERATED)."""\nCE_SHARE_REALISED = {pformat(cur)}\n')
    return 0


# ---- instrument ------------------------------------------------------------------------------------------------
def _open_crash_at_entries(t: pd.DataFrame, fl: set) -> np.ndarray:
    """for each trade entered at a flagged signal: how many trades entered at flagged signals were open at its entry"""
    t = t.assign(f=_sig(t).isin(fl).to_numpy())
    c = t[t.f]
    return np.array([int(((c.open_date < o) & (c.close_date > o)).sum()) for o in c.open_date])


def check() -> int:
    fl = _flags()
    out = {"books": {}}
    cache = {b: mk.trades(b) for b in ("g03_s1", "g03_s2", *BOOKS)}
    for b in BOOKS:
        t = cache[b]
        a, s = b[0], b[-2:]
        ref = cache[f"g03_{s}"]
        r = {"trades": int(len(t)), "zero_trade_folds": sorted(set(ALL) - set(t.fold_id.unique())),
             "folds_bad_log": mk._log_ok(b),
             "entry_overlap_vs_g03": {e: round(len(_key(t[t.era == e]) & _key(ref[ref.era == e])) / max(1, len(_key(ref[ref.era == e]))), 4) for e in H}}
        ok = not (r["zero_trade_folds"] or r["folds_bad_log"])
        tf = _sig(t).isin(fl).to_numpy()
        if a == "S":
            sc = _scaled(b, t)
            r["scaled_share"] = {e: round(float(sc[t.era == e].mean()), 4) for e in H}
            r["max_stake_flagged"] = round(float(t.stake_amount[tf].max()), 2) if tf.any() else None
            r["max_stake_unflagged"] = round(float(t.stake_amount[~tf].max()), 2)
            if b == f"S_{s}":
                r["scaled_not_flagged"] = int((sc.to_numpy() & ~tf).sum())
                r["flagged_not_scaled"] = int((~sc.to_numpy() & tf).sum())
                ok &= (r["scaled_not_flagged"] == 0 and r["flagged_not_scaled"] == 0 and sc.any()
                       and r["max_stake_flagged"] <= 1200 * SCALE + 0.5 and min(r["entry_overlap_vs_g03"].values()) >= 0.9)
            else:
                ok &= bool(sc.any()) and min(r["entry_overlap_vs_g03"].values()) >= 0.9
        else:
            r["removed_trade_share"] = {e: round(max(0.0, 1 - (t.era == e).sum() / (ref.era == e).sum()), 4) for e in H}
            d = sidecar(b)
            if b == f"K_{s}":
                oc = _open_crash_at_entries(t, fl)
                r["cap_blocks"] = int((d.event == "cap").sum()) if len(d) else 0
                r["entries_over_cap"] = int((oc >= K).sum())
                unfl = ref[~_sig(ref).isin(fl).to_numpy()]
                r["unflagged_g03_kept"] = {e: round(len(_key(unfl[unfl.era == e]) & _key(t[t.era == e])) / max(1, len(_key(unfl[unfl.era == e]))), 4) for e in H}
                ok &= r["cap_blocks"] > 0 and r["entries_over_cap"] == 0 and min(r["unflagged_g03_kept"].values()) >= 0.95
            else:
                r["runs_removed"] = int(d.runs_removed.sum()) if len(d) else 0
                ok &= r["runs_removed"] > 0
        r["pass"] = bool(ok)
        out["books"][b] = r
        print(b, json.dumps(r))
    sm = {}
    for a, m in (("S", "scaled_share"), ("K", "removed_trade_share")):
        for s in (1, 2):
            for e in H:
                arm = out["books"][f"{a}_s{s}"][m][e]
                pm = float(np.mean([out["books"][f"{a}{k}_s{s}"][m][e] for k in PL]))
                sm[f"{a}_s{s}_{e}"] = {"arm": arm, "placebo_mean": round(pm, 4), "ratio": round(pm / arm, 3) if arm else None}
    out["share_match"] = sm
    ratios_ok = all((v["arm"] < 0.02) or (v["ratio"] is not None and 0.5 <= v["ratio"] <= 1.5) for v in sm.values())
    out["pass"] = bool(all(b["pass"] for b in out["books"].values()) and ratios_ok)
    print("share match", json.dumps(sm), "\ninstrument", "PASS" if out["pass"] else "FAIL")
    OUT.mkdir(exist_ok=True)
    (OUT / "instrument.json").write_text(json.dumps(out, indent=1) + "\n")
    return 0 if out["pass"] else 1


# ---- verdict ---------------------------------------------------------------------------------------------------
def _stops(t: pd.DataFrame) -> dict:
    sl = t[(t.exit_reason == "stop_loss") & ((t.close_date - t.open_date) < pd.Timedelta(hours=24))
           & (t.close_rate / t.open_rate - 1 < -0.2)]
    return {e: {"n": int((sl.era == e).sum()), "usd": round(float(sl.profit_abs[sl.era == e].sum()), 0)} for e in H}


def verdict() -> int:
    ins = json.loads((OUT / "instrument.json").read_text())
    if not ins["pass"]:
        print("REFUSED: instrument failed -- INCONCLUSIVE, no P&L read")
        return 1
    from research.cash_hurdle.cash import add_floor

    tr = {b: mk.trades(b) for b in ("g03_s1", "g03_s2", *BOOKS)}
    r = {b: mk.pct(b, tr[b]) for b in tr}
    v = lambda b, e: r[b][e]
    doc = {"basis": "%/yr at a fixed 10,000 USD wallet, Kraken fee tiers by the book's volume, all taker (+2 bp per leg); "
                    "15-minute candles; early f00-f07 / late f08-f14", "books_pct_per_year": r, "arms": {},
           "backstop_stop_outs": {b: _stops(tr[b]) for b in ("g03_s1", "g03_s2", "S_s1", "S_s2", "K_s1", "K_s2")}}
    basis = "Kraken fee tiers (taker), 15-minute candles, 10,000 USD wallet"
    for a in CLS:
        beats = {s: all(v(f"{a}_s{s}", e) > v(f"g03_s{s}", e) for e in H) for s in (1, 2)}
        d = {"beats_g03_both_halves": beats,
             "gain_vs_g03": {f"s{s}": {e: round(v(f"{a}_s{s}", e) - v(f"g03_s{s}", e), 2) for e in H} for s in (1, 2)},
             "seed_mean": {e: round((v(f"{a}_s1", e) + v(f"{a}_s2", e)) / 2, 2) for e in H}}
        d["cash_floor"] = {**{f"s{s}": add_floor({e: v(f"{a}_s{s}", e) for e in H}, basis=basis) for s in (1, 2)},
                           "seed_mean": add_floor(d["seed_mean"], basis=basis)}
        ranks = {}
        for s in (1, 2):
            for e in H:
                x = v(f"{a}_s{s}", e)
                pls = sorted(v(f"{a}{k}_s{s}", e) for k in PL)
                ranks[f"s{s}_{e}"] = {"beats": int(sum(x > p for p in pls)), "arm": x, "placebos_sorted": pls}
        comp = all(beats.values())
        plc = all(max(ranks[f"s{s}_{e}"]["beats"] for e in H) >= 6 for s in (1, 2))
        strong = all(x["beats"] == 10 for x in ranks.values())
        d.update(placebo_ranks=ranks, placebo_rule_both_seeds=plc,
                 tier="KEPT_STRONG" if comp and plc and strong else "KEPT" if comp and plc else "DROPPED")
        doc["arms"][a] = d
    doc["g03_seed_mean"] = {e: round((v("g03_s1", e) + v("g03_s2", e)) / 2, 2) for e in H}
    (OUT / "verdict.json").write_text(json.dumps(doc, indent=1) + "\n")
    print(json.dumps({k: x for k, x in doc.items() if k != "books_pct_per_year"}, indent=1))
    return 0


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "share":
        raise SystemExit(share(int(sys.argv[2])))
    raise SystemExit({"plans": plans, "keys": keys, "check": check, "verdict": verdict}[cmd]())
