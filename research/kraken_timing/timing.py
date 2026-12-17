"""081 Kraken crash-entry timing (research/kraken_timing/preregistration.json): arms on g03, f00-f14, seeds 1+2.

  D   entry-signal bars in the first hour of an A1 crash episode are removed (a delay: a signal still on enters later)
  E   trades whose signal bar is in the first 2 hours of an episode get the -0.15 grace backstop instead of -0.27
  DE  both
  placebos (10 per arm and seed, D and E): D removes the first hour of random signal runs, E gives random trades the
  -0.15 backstop, each at the share of g03's trades the arm touches (per fold and seed, from g03's trade timings)

    PYTHONPATH=.:evaluation:NNNC ../../.venv/bin/python -m research.kraken_timing.timing plans|keys|check|verdict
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

from research.kraken_maker import mk  # noqa: E402
from _crash_timing import episode_age_h  # noqa: E402

GC, GT = mk.GC, mk.GT
ALL, H, PL = GC.ALL, mk.H, mk.PL
NNNC = GC.NNNC
SRC = mk.SRC
SIDECAR = HERE / "sidecar"
OUT = HERE / "out"
DELAY_H, EARLY_H, LEVEL = 1.0, 2.0, -0.15
CLS = {"D": "NNNC_CS_ARO_KN_G03_CTD", "E": "NNNC_CS_ARO_KN_G03_CTE", "DE": "NNNC_CS_ARO_KN_G03_CTDE"}
ATTR = {"D": f"CT_DELAY_H = {DELAY_H}\n", "E": f"CT_EARLY_H = {EARLY_H}\n    CT_LEVEL = {LEVEL}\n",
        "DE": f"CT_DELAY_H = {DELAY_H}\n    CT_EARLY_H = {EARLY_H}\n    CT_LEVEL = {LEVEL}\n"}
PLA = ("D", "E")  # arms with placebos
SHARE_MOD = "NNNC_CS_ARO_KN_G03_CT_SHARE"


def rid(a: str, seed: int, pl: str | None = None) -> str:
    return f"kn_ct{a.lower()}{'' if pl is None else '_' + pl.lower()}{'' if seed == 1 else '_2'}"


def pcls(a: str, pl: str) -> str:
    return f"{CLS[a]}_{pl}"


BOOKS = {**{f"{a}_s{s}": (rid(a, s), s) for a in CLS for s in (1, 2)},
         **{f"{a}{k}_s{s}": (rid(a, s, k), s) for a in PLA for k in PL for s in (1, 2)}}
mk.BOOKS.update(BOOKS)


def _sig(t: pd.DataFrame) -> pd.Series:
    return t.open_date.dt.floor("15min") - pd.Timedelta(minutes=15)


def _age(t: pd.DataFrame) -> np.ndarray:
    return episode_age_h(_sig(t))


def _key(t: pd.DataFrame) -> set:
    return set(zip(t.pair, t.open_date.astype(str)))


# ---- classes, plans, keys, shares -------------------------------------------------------------------------------
def _derive(r: str, src_id: str, c: str, note: str) -> None:
    p = copy.deepcopy(GC._plan(src_id))
    p.update(run_id=r, base_strategy=c, derived_from=src_id, note=f"kraken_timing: {note}")
    for f in p["folds"]:
        f.update(strategy_class=f"{c}_{f['fold_id']}", arm_tag=f"{r}_{f['fold_id']}", status="planned")
    GC._write(r, p)


def plans() -> int:
    """classes, plans, and the placebo shares q (from g03's trade timings only: no P&L)"""
    mix = "from _crash_timing import CrashTimingMixin  # noqa: E402\nfrom NNNC_CS_ARO_KN_G03 import NNNC_CS_ARO_KN_G03  # noqa: E402\n\n\n"
    what = {"D": f"delay {DELAY_H:g} h at crash start", "E": f"backstop {LEVEL} for entries in the first {EARLY_H:g} h of a crash",
            "DE": "delay + early-crash backstop"}
    for a in CLS:
        mk._src(CLS[a], f"Kraken g03 crash timing {a}: {what[a]}",
                mix + f"class {CLS[a]}(CrashTimingMixin, NNNC_CS_ARO_KN_G03):\n    {ATTR[a]}")
    for a in PLA:
        for k in PL:
            mk._src(pcls(a, k), f"{a} placebo seed {int(k[2:])}",
                    mix + f"class {pcls(a, k)}(CrashTimingMixin, NNNC_CS_ARO_KN_G03):\n    CT_PL = '{a}'\n    CT_PL_SEED = {int(k[2:])}\n"
                    + (f"    CT_DELAY_H = {DELAY_H}\n" if a == "D" else f"    CT_LEVEL = {LEVEL}\n"))
    for s in (1, 2):
        for a in CLS:
            _derive(rid(a, s), SRC[s], CLS[a], f"arm {a}, seed {s}")
        for a in PLA:
            for k in PL:
                _derive(rid(a, s, k), SRC[s], pcls(a, k), f"{a} placebo {k}, seed {s}")
    sh = {}
    for s in (1, 2):
        t = mk.trades(f"g03_s{s}")
        age = _age(t)
        for a, w in (("D", DELAY_H), ("E", EARLY_H)):
            sel = pd.Series(age < w, index=t.index)
            sh.setdefault(a, {})[s] = {f: round(float(sel[t.fold_id == f].mean()), 4) if (t.fold_id == f).any() else 0.0 for f in ALL}
    from pprint import pformat

    (NNNC / f"{SHARE_MOD}.py").write_text(
        '"""Placebo shares q of the crash-timing arms: share of g03\'s trades per model seed and fold whose signal bar is in the '
        f'arm\'s window (D first {DELAY_H:g} h, E first {EARLY_H:g} h of an A1 episode) (research/kraken_timing/timing.py plans; '
        f'GENERATED)."""\nCT_SHARE = {pformat(sh)}\n')
    print("classes, plans and shares written:", json.dumps(sh))
    return 0


def keys() -> int:
    bad = []
    for b, (r, s) in BOOKS.items():
        bad += [(r, s, f) for f in ALL if GT._key(r, f, s) != GC._expected_key("g03", s, f)]
    print("model keys differing from g03's:", bad or "none")
    return 1 if bad else 0


# ---- sidecar ----------------------------------------------------------------------------------------------------
def sidecar(book: str) -> pd.DataFrame:
    r, s = BOOKS[book]
    rows = []
    for fid in ALL:
        f = SIDECAR / (f"{GC._plan(r)['base_strategy']}_{fid}" + ("" if s == 1 else "_s2") + ".jsonl")
        if f.is_file():
            rows += [dict(json.loads(x), fold_id=fid) for x in f.read_text().splitlines() if x.strip()]
    return pd.DataFrame(rows)


def _tight(book: str, t: pd.DataFrame) -> pd.Series:
    d = sidecar(book)
    k = set() if not len(d) or "open" not in d else {(p, o) for p, o in zip(d.pair[d.event == "tight"], d.open[d.event == "tight"])}
    return pd.Series([(p, o.isoformat()) in k for p, o in zip(t.pair, t.open_date)], index=t.index)


def _removed(book: str) -> set:
    d = sidecar(book)
    d = d[d.event.isin(["delay", "placebo_D"])] if len(d) else d
    out = set()
    for p, rm in zip(d.pair, d.removed) if len(d) else ():
        out |= {(p, x) for x in rm}
    return out


def _touched_share(t: pd.DataFrame, removed: set) -> pd.Series:
    """per g03 trade: was its signal bar removed"""
    sig = _sig(t).dt.strftime("%Y-%m-%dT%H:%M")
    return pd.Series([(p, x) in removed for p, x in zip(t.pair, sig)], index=t.index)


# ---- instrument ------------------------------------------------------------------------------------------------
def _pair_busy(ref: pd.DataFrame, t: pd.DataFrame) -> pd.Series:
    """per ref trade: the book already holds an open trade on that pair (same fold) when it would enter"""
    by = {k: g for k, g in t.groupby(["fold_id", "pair"])}
    return pd.Series([bool(((g := by.get((f, p))) is not None) and ((g.open_date < o) & (g.close_date > o)).any())
                      for f, p, o in zip(ref.fold_id, ref.pair, ref.open_date)], index=ref.index)


def check() -> int:
    out = {"books": {}}
    cache = {b: mk.trades(b) for b in ("g03_s1", "g03_s2", *BOOKS)}
    for b in BOOKS:
        t = cache[b]
        a = b.split("_")[0].rstrip("0123456789").removesuffix("PL")
        s = b[-2:]
        arm = b == f"{a}_{s}"
        ref = cache[f"g03_{s}"]
        r = {"trades": int(len(t)), "zero_trade_folds": sorted(set(ALL) - set(t.fold_id.unique())),
             "folds_bad_log": mk._log_ok(b),
             "entry_overlap_vs_g03": {e: round(len(_key(t[t.era == e]) & _key(ref[ref.era == e])) / max(1, len(_key(ref[ref.era == e]))), 4) for e in H}}
        ok = not (r["zero_trade_folds"] or r["folds_bad_log"])
        age = _age(t)
        if "D" in a:
            if arm:
                r["entries_in_delay_window"] = int((age < DELAY_H).sum())
                ra = _age(ref)
                out_w = ref[~(ra < DELAY_H)]
                busy = _pair_busy(out_w, t)  # amendment_1: the arm holds that pair (one trade per pair)
                r["displaced_pair_busy"] = {e: int((busy & (out_w.era == e)).sum()) for e in H}
                kw = out_w[~busy]
                r["g03_outside_window_kept"] = {e: round(len(_key(kw[kw.era == e]) & _key(t[t.era == e])) / max(1, len(_key(kw[kw.era == e]))), 4) for e in H}
                tw = pd.Series(ra < DELAY_H, index=ref.index)
                ok &= r["entries_in_delay_window"] == 0
                if a == "D":
                    ok &= min(r["g03_outside_window_kept"].values()) >= 0.95
            else:
                tw = _touched_share(ref, _removed(b))
                ok &= bool(tw.any())
            r["g03_touched_share"] = {e: round(float(tw[ref.era == e].mean()), 4) for e in H}
        if "E" in a:
            tg = _tight(b, t)
            r["tight_share"] = {e: round(float(tg[t.era == e].mean()), 4) for e in H}
            sl = t[(t.exit_reason == "stop_loss") & ((t.close_date - t.open_date) < pd.Timedelta(hours=24))]
            r["grace_stops_tight"] = int(tg[sl.index].sum())
            if arm:
                w = age < EARLY_H
                r["tight_not_in_window"] = int((tg.to_numpy() & ~w).sum())
                r["window_not_tight"] = int((~tg.to_numpy() & w).sum())
                ok &= r["tight_not_in_window"] == 0 and r["window_not_tight"] == 0 and bool(tg.any()) and r["grace_stops_tight"] > 0
            else:
                ok &= bool(tg.any())
            ok &= min(r["entry_overlap_vs_g03"].values()) >= (0.85 if a == "E" else 0.5)
        r["pass"] = bool(ok)
        out["books"][b] = r
        print(b, json.dumps(r))
    sm = {}
    for a, m in (("D", "g03_touched_share"), ("E", "tight_share")):
        for s in (1, 2):
            for e in H:
                x = out["books"][f"{a}_s{s}"][m][e]
                pm = float(np.mean([out["books"][f"{a}{k}_s{s}"][m][e] for k in PL]))
                sm[f"{a}_s{s}_{e}"] = {"arm": x, "placebo_mean": round(pm, 4), "ratio": round(pm / x, 3) if x else None}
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
           & (t.close_rate / t.open_rate - 1 < -0.12)]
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
           "grace_stop_outs_worse_than_12pct": {b: _stops(tr[b]) for b in ("g03_s1", "g03_s2", *[f"{a}_s{s}" for a in CLS for s in (1, 2)])}}
    basis = "Kraken fee tiers (taker), 15-minute candles, 10,000 USD wallet"
    for a in CLS:
        beats = {s: all(v(f"{a}_s{s}", e) > v(f"g03_s{s}", e) for e in H) for s in (1, 2)}
        d = {"beats_g03_both_halves": beats,
             "gain_vs_g03": {f"s{s}": {e: round(v(f"{a}_s{s}", e) - v(f"g03_s{s}", e), 2) for e in H} for s in (1, 2)},
             "seed_mean": {e: round((v(f"{a}_s1", e) + v(f"{a}_s2", e)) / 2, 2) for e in H}}
        d["cash_floor"] = {**{f"s{s}": add_floor({e: v(f"{a}_s{s}", e) for e in H}, basis=basis) for s in (1, 2)},
                           "seed_mean": add_floor(d["seed_mean"], basis=basis)}
        comp = all(beats.values())
        if a in PLA:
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
            parts = {p: {s: all(v(f"DE_s{s}", e) > v(f"{p}_s{s}", e) for e in H) for s in (1, 2)} for p in PLA}
            eligible = all(doc["arms"][p]["tier"] != "DROPPED" for p in PLA)
            d.update(beats_parts_both_halves=parts, parts_kept=eligible,
                     tier="KEPT" if eligible and comp and all(all(x.values()) for x in parts.values()) else "DROPPED")
        doc["arms"][a] = d
    doc["g03_seed_mean"] = {e: round((v("g03_s1", e) + v("g03_s2", e)) / 2, 2) for e in H}
    (OUT / "verdict.json").write_text(json.dumps(doc, indent=1) + "\n")
    print(json.dumps({k: x for k, x in doc.items() if k != "books_pct_per_year"}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit({"plans": plans, "keys": keys, "check": check, "verdict": verdict}[sys.argv[1]]())
