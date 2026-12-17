"""082 Kraken crash-entry hold (research/kraken_hold/preregistration.json): arm on g03, f00-f14, seeds 1+2.

  H   a crash entry (signal bar A1-flagged) keeps the -27 % grace backstop after the 24-hour grace window instead of
      the -5 % cut; it leaves through the book's own exits (unclog_1d at break-even, take-profit, ROI, 10-day max hold)
  placebos (10 per seed): the same hold on random trades, at the share of g03's trades that are crash entries (per fold)

    PYTHONPATH=.:evaluation:NNNC ../../.venv/bin/python -m research.kraken_hold.hold plans|keys|check|verdict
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
CLS = "NNNC_CS_ARO_KN_G03_CH"
SHARE_MOD = "NNNC_CS_ARO_KN_G03_CH_SHARE"
OVERLAP_MIN = 0.7


def rid(seed: int, pl: str | None = None) -> str:
    return f"kn_ch{'' if pl is None else '_' + pl.lower()}{'' if seed == 1 else '_2'}"


BOOKS = {**{f"H_s{s}": (rid(s), s) for s in (1, 2)}, **{f"H{k}_s{s}": (rid(s, k), s) for k in PL for s in (1, 2)}}
mk.BOOKS.update(BOOKS)


def _crash(t: pd.DataFrame) -> pd.Series:
    sig = t.open_date.dt.floor("15min") - pd.Timedelta(minutes=15)
    return pd.Series(np.isfinite(episode_age_h(sig)), index=t.index)


def _key(t: pd.DataFrame) -> set:
    return set(zip(t.pair, t.open_date.astype(str)))


def _derive(r: str, src_id: str, c: str, note: str) -> None:
    p = copy.deepcopy(GC._plan(src_id))
    p.update(run_id=r, base_strategy=c, derived_from=src_id, note=f"kraken_hold: {note}")
    for f in p["folds"]:
        f.update(strategy_class=f"{c}_{f['fold_id']}", arm_tag=f"{r}_{f['fold_id']}", status="planned")
    GC._write(r, p)


def plans() -> int:
    """classes, plans, and the placebo shares q (from g03's trade timings only: no P&L)"""
    mix = "from _crash_hold import CrashHoldMixin  # noqa: E402\nfrom NNNC_CS_ARO_KN_G03 import NNNC_CS_ARO_KN_G03  # noqa: E402\n\n\n"
    mk._src(CLS, "Kraken g03 crash-entry hold H: crash entries keep the -27 % backstop after the grace window",
            mix + f"class {CLS}(CrashHoldMixin, NNNC_CS_ARO_KN_G03):\n    CH_ON = True\n")
    for k in PL:
        mk._src(f"{CLS}_{k}", f"H placebo seed {int(k[2:])}",
                mix + f"class {CLS}_{k}(CrashHoldMixin, NNNC_CS_ARO_KN_G03):\n    CH_PL_SEED = {int(k[2:])}\n")
    for s in (1, 2):
        _derive(rid(s), SRC[s], CLS, f"arm H, seed {s}")
        for k in PL:
            _derive(rid(s, k), SRC[s], f"{CLS}_{k}", f"H placebo {k}, seed {s}")
    sh = {}
    for s in (1, 2):
        t = mk.trades(f"g03_s{s}")
        c = _crash(t)
        sh[s] = {f: round(float(c[t.fold_id == f].mean()), 4) if (t.fold_id == f).any() else 0.0 for f in ALL}
    from pprint import pformat

    (NNNC / f"{SHARE_MOD}.py").write_text(
        '"""Placebo shares q of the crash-hold arm: share of g03\'s trades per model seed and fold that are crash entries '
        '(signal bar A1-flagged) (research/kraken_hold/hold.py plans; GENERATED)."""\n'
        f"CH_SHARE = {pformat(sh)}\n")
    print("classes, plans and shares written:", json.dumps(sh))
    return 0


def keys() -> int:
    bad = []
    for b, (r, s) in BOOKS.items():
        bad += [(r, s, f) for f in ALL if GT._key(r, f, s) != GC._expected_key("g03", s, f)]
    print("model keys differing from g03's:", bad or "none")
    return 1 if bad else 0


# ---- sidecar ----------------------------------------------------------------------------------------------------
def _held(book: str, t: pd.DataFrame) -> pd.Series:
    r, s = BOOKS[book]
    k = set()
    for fid in ALL:
        f = SIDECAR / (f"{GC._plan(r)['base_strategy']}_{fid}" + ("" if s == 1 else "_s2") + ".jsonl")
        if f.is_file():
            k |= {(d["pair"], d["open"]) for d in map(json.loads, filter(str.strip, f.read_text().splitlines()))
                  if d.get("event") == "hold"}
    return pd.Series([(p, o.isoformat()) in k for p, o in zip(t.pair, t.open_date)], index=t.index)


# ---- instrument -------------------------------------------------------------------------------------------------
def check() -> int:
    out = {"books": {}}
    cache = {b: mk.trades(b) for b in ("g03_s1", "g03_s2", *BOOKS)}
    for b in BOOKS:
        t, s = cache[b], b[-2:]
        ref = cache[f"g03_{s}"]
        arm = b.startswith("H_")
        held = _held(b, t)
        cut = (t.exit_reason == "trailing_stop_loss") & held
        r = {"trades": int(len(t)), "zero_trade_folds": sorted(set(ALL) - set(t.fold_id.unique())),
             "folds_bad_log": mk._log_ok(b),
             "entry_overlap_vs_g03": {e: round(len(_key(t[t.era == e]) & _key(ref[ref.era == e])) / max(1, len(_key(ref[ref.era == e]))), 4) for e in H},
             "held_share": {e: round(float(held[t.era == e].mean()), 4) for e in H},
             "held_cut_after_grace": int(cut.sum())}
        ok = not (r["zero_trade_folds"] or r["folds_bad_log"]) and bool(held.any()) and r["held_cut_after_grace"] == 0
        ok &= min(r["entry_overlap_vs_g03"].values()) >= OVERLAP_MIN
        if arm:
            c = _crash(t)
            r["held_not_crash"] = int((held & ~c).sum())
            r["crash_not_held"] = int((c & ~held).sum())
            # liveness: a held trade that g03 cut after the grace window leaves another way in the arm
            g_cut = ref[ref.exit_reason == "trailing_stop_loss"]
            same = t[held].merge(g_cut[["pair", "open_date"]], on=["pair", "open_date"])
            r["g03_cut_now_other_exit"] = int((same.exit_reason != "trailing_stop_loss").sum())
            ok &= r["held_not_crash"] == 0 and r["crash_not_held"] == 0 and r["g03_cut_now_other_exit"] > 0
        r["pass"] = bool(ok)
        out["books"][b] = r
        print(b, json.dumps(r))
    sm = {}
    for s in (1, 2):
        for e in H:
            x = out["books"][f"H_s{s}"]["held_share"][e]
            pm = float(np.mean([out["books"][f"H{k}_s{s}"]["held_share"][e] for k in PL]))
            sm[f"s{s}_{e}"] = {"arm": x, "placebo_mean": round(pm, 4), "ratio": round(pm / x, 3) if x else None}
    out["share_match"] = sm
    ratios_ok = all(v["ratio"] is not None and 0.5 <= v["ratio"] <= 1.5 for v in sm.values())
    out["pass"] = bool(all(b["pass"] for b in out["books"].values()) and ratios_ok)
    print("share match", json.dumps(sm), "\ninstrument", "PASS" if out["pass"] else "FAIL")
    OUT.mkdir(exist_ok=True)
    (OUT / "instrument.json").write_text(json.dumps(out, indent=1) + "\n")
    return 0 if out["pass"] else 1


# ---- verdict ----------------------------------------------------------------------------------------------------
def _exits(t: pd.DataFrame) -> dict:
    """reported: deep stop-outs (< -12 %, any age), 10-day max-hold exits, held time"""
    ret = t.close_rate / t.open_rate - 1
    deep = (t.exit_reason == "stop_loss") & (ret < -0.12)
    hours = (t.close_date - t.open_date).dt.total_seconds() / 3600
    return {e: {"deep_stops": {"n": int((deep & (t.era == e)).sum()), "usd": round(float(t.profit_abs[deep & (t.era == e)].sum()), 0)},
                "max_hold_exits": int(((t.exit_reason == "max_hold") & (t.era == e)).sum()),
                "post_grace_cuts": int(((t.exit_reason == "trailing_stop_loss") & (t.era == e)).sum()),
                "mean_hours": round(float(hours[t.era == e].mean()), 1)} for e in H}


def verdict() -> int:
    ins = json.loads((OUT / "instrument.json").read_text())
    if not ins["pass"]:
        print("REFUSED: instrument failed -- INCONCLUSIVE, no P&L read")
        return 1
    from research.cash_hurdle.cash import add_floor

    tr = {b: mk.trades(b) for b in ("g03_s1", "g03_s2", *BOOKS)}
    r = {b: mk.pct(b, tr[b]) for b in tr}
    v = lambda b, e: r[b][e]
    basis = "Kraken fee tiers (taker), 15-minute candles, 10,000 USD wallet"
    beats = {s: all(v(f"H_s{s}", e) > v(f"g03_s{s}", e) for e in H) for s in (1, 2)}
    d = {"beats_g03_both_halves": beats,
         "gain_vs_g03": {f"s{s}": {e: round(v(f"H_s{s}", e) - v(f"g03_s{s}", e), 2) for e in H} for s in (1, 2)},
         "seed_mean": {e: round((v("H_s1", e) + v("H_s2", e)) / 2, 2) for e in H}}
    d["cash_floor"] = {**{f"s{s}": add_floor({e: v(f"H_s{s}", e) for e in H}, basis=basis) for s in (1, 2)},
                       "seed_mean": add_floor(d["seed_mean"], basis=basis)}
    ranks = {}
    for s in (1, 2):
        for e in H:
            x = v(f"H_s{s}", e)
            pls = sorted(v(f"H{k}_s{s}", e) for k in PL)
            ranks[f"s{s}_{e}"] = {"beats": int(sum(x > p for p in pls)), "arm": x, "placebos_sorted": pls}
    plc = all(max(ranks[f"s{s}_{e}"]["beats"] for e in H) >= 6 for s in (1, 2))
    strong = all(x["beats"] == 10 for x in ranks.values())
    comp = all(beats.values())
    d.update(placebo_ranks=ranks, placebo_rule_both_seeds=plc,
             tier="KEPT_STRONG" if comp and plc and strong else "KEPT" if comp and plc else "DROPPED")
    doc = {"basis": "%/yr at a fixed 10,000 USD wallet, Kraken fee tiers by the book's volume, all taker (+2 bp per leg); "
                    "15-minute candles; early f00-f07 / late f08-f14",
           "books_pct_per_year": r, "arm": {"H": d},
           "exits": {b: _exits(tr[b]) for b in ("g03_s1", "g03_s2", "H_s1", "H_s2")},
           "g03_seed_mean": {e: round((v("g03_s1", e) + v("g03_s2", e)) / 2, 2) for e in H}}
    (OUT / "verdict.json").write_text(json.dumps(doc, indent=1) + "\n")
    print(json.dumps({k: x for k, x in doc.items() if k != "books_pct_per_year"}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit({"plans": plans, "keys": keys, "check": check, "verdict": verdict}[sys.argv[1]]())
