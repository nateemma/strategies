"""Kraken maker execution, Part 2 (research/kraken_maker/preregistration_part2.json): arms on g03, f00-f14, seeds 1+2.

  E1   post-only entry (P = min(signal close, open - 1 tick)), cancelled if the entry bar does not trade through it
  E2   E1 with a taker fallback at the next bar's open
  X    take-profit as a resting limit sell (params roi {"0": 0.022}: freqtrade's ROI fills intra-bar at the target)
  E2X  E2 + X
  E1 placebos (10 per seed): taker-price entries skipped at random at E1's realised cancel share, charged as E1 is

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.kraken_maker.mk plans|keys|share S|check|verdict
"""
from __future__ import annotations

import copy
import hashlib
import json
import sys
import zipfile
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
ARMS_DIR = STRAT / "regime" / "arms"
RESULTS = STRAT.parent / "backtest_results"
SRC = {1: "kn_cs_aro_g03", 2: "kn_cs_aro_g03r2"}
CFG = "user_data/strategies/config/config_wf_krk_mk.json"
TP = 0.022
ARMS = {"E1": dict(MK_ENTRY=True, MK_FALLBACK=False), "E2": dict(MK_ENTRY=True, MK_FALLBACK=True),
        "X": dict(), "E2X": dict(MK_ENTRY=True, MK_FALLBACK=True)}
TP_ARMS = ("X", "E2X")
ENTRY_ARMS = ("E1", "E2", "E2X")
H = ("early", "late")


def rid(a: str, seed: int, pl: str | None = None) -> str:
    return f"kn_mk{a.lower()}{'' if pl is None else '_' + pl.lower()}{'' if seed == 1 else '_2'}"


def cls(a: str, pl: str | None = None) -> str:
    return f"NNNC_CS_ARO_KN_G03_MK{a}" + ("" if pl is None else f"_{pl}")


BOOKS = {"g03_s1": ("kn_cs_aro_g03", 1), "g03_s2": ("kn_cs_aro_g03r2", 2),
         **{f"{a}_s{s}": (rid(a, s), s) for a in ARMS for s in (1, 2)},
         **{f"E1{k}_s{s}": (rid("E1", s, k), s) for k in PL for s in (1, 2)}}


def _src(name: str, doc: str, body: str) -> None:
    (NNNC / f"{name}.py").write_text("# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301\n# type: ignore\n"
                                     f'"""{doc} (research/kraken_maker/mk.py; GENERATED)."""\n'
                                     "import sys\nfrom pathlib import Path\n\nsys.path.append(str(Path(__file__).parent))\n\n"
                                     + body)
    d = json.loads((NNNC / "NNNC_CS_ARO_KN_G03.json").read_text())
    d["strategy_name"] = name
    (NNNC / f"{name}.json").write_text(json.dumps(d, indent=4) + "\n")


def _tp_snapshot(src_plan: dict) -> tuple[str, str]:
    """g03's params snapshot with roi {"0": TP}; returns (path, sha16)"""
    p = json.loads((STRAT.parents[1] / src_plan["params_snapshot"]).read_text())
    p["params"]["roi"] = {"0": TP}
    dst = STRAT / "evaluation" / "folds" / f"params_kn_mk_tp{int(TP * 1000)}.json"
    blob = (json.dumps(p, indent=1) + "\n").encode()
    dst.write_bytes(blob)
    return str(dst.relative_to(STRAT.parents[1])), hashlib.sha256(blob).hexdigest()[:16]


def _derive(r: str, src_id: str, c: str, note: str, tp: bool) -> None:
    p = copy.deepcopy(GC._plan(src_id))
    p.update(run_id=r, base_strategy=c, derived_from=src_id, config=CFG, note=f"kraken_maker part 2: {note}")
    if tp:
        p["params_snapshot"], p["params_sha"] = _tp_snapshot(p)
    for f in p["folds"]:
        f.update(strategy_class=f"{c}_{f['fold_id']}", arm_tag=f"{r}_{f['fold_id']}", status="planned")
    GC._write(r, p)


def plans() -> int:
    mix = "from _mk_exec import MakerMixin  # noqa: E402\nfrom NNNC_CS_ARO_KN_G03 import NNNC_CS_ARO_KN_G03  # noqa: E402\n\n\n"
    for a, attrs in ARMS.items():
        body = "".join(f"    {k} = {v!r}\n" for k, v in attrs.items()) or "    pass\n"
        _src(cls(a), f"Kraken g03 maker arm {a}", mix + f"class {cls(a)}(MakerMixin, NNNC_CS_ARO_KN_G03):\n" + body)
        for s in (1, 2):
            _derive(rid(a, s), SRC[s], cls(a), f"arm {a}, seed {s}", a in TP_ARMS)
    _src(cls("PL"), "E1 placebo base: skip entries at E1's realised cancel share",
         mix + f"class {cls('PL')}(MakerMixin, NNNC_CS_ARO_KN_G03):\n    MK_SHARE_MODULE = '{cls('PL')}_SHARE'\n")
    for k in PL:
        _src(cls("E1", k), f"E1 placebo seed {int(k[2:])}",
             f"from {cls('PL')} import {cls('PL')}  # noqa: E402\n\n\nclass {cls('E1', k)}({cls('PL')}):\n"
             f"    MK_PL_SEED = {int(k[2:])}\n")
        for s in (1, 2):
            _derive(rid("E1", s, k), SRC[s], cls("E1", k), f"E1 placebo {k}, seed {s}", False)
    print("classes and plans written")
    return 0


def keys() -> int:
    bad = []
    for s in (1, 2):
        rids = [rid(a, s) for a in ARMS] + [rid("E1", s, k) for k in PL]
        for fid in ALL:
            want = GC._expected_key("g03", s, fid)
            bad += [(r, s, fid) for r in rids if GT._key(r, fid, s) != want]
    print("model keys differing from g03's:", bad or "none")
    miss = [f for f in ALL for s in (1, 2) if not (STRAT / "saved_data" / "models" / GC._expected_key("g03", s, f)).is_dir()]
    print("g03 models missing:", miss or "none")
    return 1 if bad or miss else 0


def _fold_cls(book: str, fid: str) -> str:
    r, s = BOOKS[book]
    return f"{GC._plan(r)['base_strategy']}_{fid}" + ("" if s == 1 else "_s2")


def trades(book: str) -> pd.DataFrame:
    """every fold's trades from the backtest result files, with the first entry fill and the exit order"""
    r, s = BOOKS[book]
    rows = []
    for f in GC._tags(r, s)["folds"]:
        arm = json.loads(next(ARMS_DIR.glob(f"{f['arm_tag']}_F[0-9][0-9].json")).read_text())
        z = zipfile.ZipFile(RESULTS / arm["result_file"])
        tr = list(json.loads(z.read(Path(arm["result_file"]).with_suffix(".json").name))["strategy"].values())[0]["trades"]
        for t in tr:
            ent = next(o for o in t["orders"] if o.get("ft_is_entry"))
            od = pd.Timestamp(t["open_date"])
            rows.append({"fold_id": f["fold_id"], "pair": t["pair"], "open_date": od, "close_date": pd.Timestamp(t["close_date"]),
                         "profit_abs": t["profit_abs"], "stake_amount": t["stake_amount"], "exit_reason": t["exit_reason"],
                         "enter_tag": t["enter_tag"], "open_rate": t["open_rate"], "close_rate": t["close_rate"],
                         "entry_fill_ms": ent.get("order_filled_timestamp"), "cls": f"{f['strategy_class']}" + ("" if s == 1 else "_s2")})
    t = pd.DataFrame(rows)
    t["era"] = np.where(t.fold_id.isin(EARLY), "early", "late")
    t["entry_first_bar"] = t.entry_fill_ms == t.open_date.map(lambda x: int(x.timestamp() * 1000))
    return t


def sidecar(book: str) -> pd.DataFrame:
    r, s = BOOKS[book]
    rows = []
    for fid in ALL:
        c = _fold_cls(book, fid)
        f = SIDECAR / f"{c}.jsonl"
        if f.is_file():
            rows += [dict(json.loads(x), fold_id=fid) for x in f.read_text().splitlines() if x.strip()]
    d = pd.DataFrame(rows)
    if len(d):
        d["time"] = pd.to_datetime(d.time, utc=True)
    return d


def maker_flags(book: str, t: pd.DataFrame) -> pd.DataFrame:
    """entry maker: E1/E2/E2X when the post-only order filled in its own bar; E1 placebos are charged as E1 (maker);
    exit maker: ROI (resting take-profit) exits of X/E2X; everything else taker"""
    a = book.split("_")[0]
    t = t.copy()
    t["entry_maker"] = True if a.startswith("E1PL") else (t.entry_first_bar.astype(bool) if a in ENTRY_ARMS else False)
    t["exit_maker"] = (t.exit_reason == "roi") if a in TP_ARMS else False
    return t


def net(book: str, t: pd.DataFrame) -> pd.DataFrame:
    """Kraken net at the tier the book's volume reaches: maker legs pay the maker fee and no half-spread, taker legs pay
    the taker fee and 2 bp; the backtest's own 0.10 % per side is added back"""
    from research.venue_kraken.tiers import BT_FEE, SPREAD, with_tiers

    w = with_tiers(maker_flags(book, t))
    fin = np.where(w.entry_maker, w.f_maker, w.f_taker)
    fout = np.where(w.exit_maker, w.f_maker, w.f_taker)
    legs = (~w.entry_maker).astype(int) + (~w.exit_maker).astype(int)
    w["net"] = w.profit_abs - w.stake * (fin + fout - 2 * BT_FEE) - w.stake * SPREAD * legs
    return w


def pct(book: str, t: pd.DataFrame) -> dict:
    from research.venue_kraken.tiers import YEARS

    w = net(book, t)
    out = {"trades": int(len(w))}
    for e in H:
        g = w[w.era == e]
        out[e] = round(100 * float(g.net.sum()) / GC.WALLET / YEARS[e], 2)
        out[f"{e}_all_taker"] = round(100 * float(g.net_taker.sum()) / GC.WALLET / YEARS[e], 2)
    return out


def _orders(d: pd.DataFrame) -> pd.DataFrame:
    """posted entries that became orders (a post and a confirmed order for the same pair and bar)"""
    post = d[d.event == "post"].drop_duplicates(["fold_id", "pair", "time"], keep="last").drop(columns="rate", errors="ignore")
    od = d[d.event == "order"][["fold_id", "pair", "time", "rate"]].drop_duplicates(["fold_id", "pair", "time"], keep="first")
    return post.merge(od, on=["fold_id", "pair", "time"])


def share(seed: int) -> int:
    """E1's realised cancel share per fold (cancelled / posted, from its sidecar) -> NNNC_..._MKPL_SHARE.py"""
    d = sidecar(f"E1_s{seed}")
    s = {}
    for fid in ALL:
        g = d[d.fold_id == fid] if len(d) else d
        posted = len(_orders(g)) if len(g) else 0
        s[fid] = round(int((g.event == "cancel").sum()) / posted, 4) if posted else 0.0
    p = NNNC / f"{cls('PL')}_SHARE.py"
    cur: dict = {}
    if p.is_file():
        ns: dict = {}
        exec(p.read_text(), ns)
        cur = ns["MK_SHARE_REALISED"]
    cur[seed] = s
    from pprint import pformat

    p.write_text(f'"""Realised cancel share of {cls("E1")} entries per fold, by model seed (research/kraken_maker/mk.py share; '
                 'GENERATED)."""\n' f"MK_SHARE_REALISED = {pformat(cur)}\n")
    print("E1 cancel share", seed, s)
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


def _bars(pair: str) -> pd.DataFrame:
    d = pd.read_feather(STRAT.parents[1] / GC.KRK_DIR / f"{pair.replace('/', '_')}-15m.feather")
    d["date"] = pd.to_datetime(d["date"], utc=True)
    return d.set_index("date")


def _entry_check(book: str, t: pd.DataFrame, d: pd.DataFrame, bars: dict) -> dict:
    """posted price below the bar open; a first-bar fill only when the bar's low reached it (and how many at touch but
    not 1 bp through, c* = 1); every unfilled post was cancelled (E1) or filled at the next bar's open (E2)"""
    a = book.split("_")[0]
    post = _orders(d)
    k = post.merge(t, left_on=["fold_id", "pair", "time"], right_on=["fold_id", "pair", "open_date"], how="left")
    r = {"posted": int(len(post)), "post_not_below_open": int((post.price >= post.open).sum()),
         "order_rate_not_below_open": int((post.rate >= post.open * (1 - 1e-12)).sum())}   # amendment 1: the rounded order rate
    filled = k[k.open_date.notna()]
    lows = np.array([bars[p].low.get(o, np.nan) for p, o in zip(filled.pair, filled.open_date)])
    first = filled.entry_first_bar.astype(bool).to_numpy()
    px = filled.rate.to_numpy()
    r["first_bar_fill_above_low"] = int((first & ~(lows <= px * (1 + 1e-9))).sum())
    r["first_bar_fill_off_order_rate"] = int((first & (np.abs(filled.open_rate.to_numpy() / px - 1) > 1e-9)).sum())
    r["first_bar_touch_not_1bp"] = int((first & ~(lows <= px * (1 - 1e-4))).sum())
    r["first_bar_touch_not_1bp_share"] = round(r["first_bar_touch_not_1bp"] / max(1, int(first.sum())), 4)
    ev = "cancel" if a == "E1" else "fallback"
    other = d[d.event == ev]
    r[f"{ev}s"] = int(len(other))
    r["unfilled_share"] = round(len(other) / max(1, len(post)), 4)
    if a == "E1":
        r["cancelled_but_traded"] = int(len(other.merge(t, left_on=["fold_id", "pair", "time"],
                                                        right_on=["fold_id", "pair", "open_date"])))
        r["filled_trades_not_first_bar"] = int((~t.entry_first_bar).sum())
    else:
        fb = other.merge(t, left_on=["fold_id", "pair", "time"], right_on=["fold_id", "pair", "open_date"], how="left")
        r["fallback_without_trade"] = int(fb.open_date.isna().sum())     # the volume check rejected the re-priced order
        r["fallback_without_trade_share"] = round(r["fallback_without_trade"] / max(1, len(fb)), 4)
        # amendment 1: every untraded fallback must be a volume-check rejection: the entry bar's quote volume (the last
        # closed candle at the fallback) < max(MIN_QUOTE_VOLUME, QUOTE_VOLUME_HEADROOM_MULT x stake); every traded one >=
        qv = np.array([bars[p].volume.get(o, np.nan) * bars[p].close.get(o, np.nan) for p, o in zip(fb.pair, fb.time)])
        req = np.maximum(1000.0, 10.0 * fb.stake.astype(float).to_numpy())
        traded = fb.open_date.notna().to_numpy()
        r["fallback_untraded_unexplained"] = int((~traded & ~(qv < req * (1 + 1e-6))).sum())
        r["fallback_traded_below_volume"] = int((traded & (qv < req * (1 - 1e-3))).sum())
        fb = fb[fb.open_date.notna()]
        nxt = np.array([bars[p].open.get(o + pd.Timedelta(minutes=15), np.nan) for p, o in zip(fb.pair, fb.time)])
        r["fallback_rate_off_next_open"] = int((np.abs(fb.open_rate.to_numpy() / nxt - 1) > 1e-6).sum())
    return r


def check() -> int:
    out = {"books": {}}
    cache = {b: trades(b) for b in BOOKS}
    key = lambda t: set(zip(t.pair, t.open_date.astype(str)))
    pairs = sorted({p for t in cache.values() for p in t.pair.unique()})
    bars = {p: _bars(p) for p in pairs}
    for b, t in cache.items():
        a, s = b.split("_")[0], b[-2:]
        r = {"trades": int(len(t)), "zero_trade_folds": sorted(set(ALL) - set(t.fold_id.unique()))}
        ok = not r["zero_trade_folds"]
        if not b.startswith("g03"):
            r["folds_bad_log"] = _log_ok(b)
            ref = cache[f"g03_{s}"]
            r["entry_overlap_vs_g03"] = {e: round(len(key(t[t.era == e]) & key(ref[ref.era == e]))
                                                  / max(1, len(key(ref[ref.era == e]))), 4) for e in H}
            ok &= not r["folds_bad_log"]
            d = sidecar(b)
            if a in ENTRY_ARMS:
                r.update(_entry_check(b, t, d, bars))
                ok &= (r["post_not_below_open"] == 0 and r["first_bar_fill_above_low"] == 0
                       and r["first_bar_touch_not_1bp_share"] <= 0.15
                       and r.get("cancelled_but_traded", 0) == 0 and r.get("filled_trades_not_first_bar", 0) == 0
                       and r["order_rate_not_below_open"] == 0 and r["first_bar_fill_off_order_rate"] == 0
                       and r.get("fallback_untraded_unexplained", 0) == 0 and r.get("fallback_traded_below_volume", 0) == 0
                       and r.get("fallback_rate_off_next_open", 0) == 0
                       and min(r["entry_overlap_vs_g03"].values()) >= (0.5 if a == "E1" else 0.85))
            else:
                ok &= min(r["entry_overlap_vs_g03"].values()) >= (0.5 if a.startswith("E1PL") else 0.85)
            if a in TP_ARMS:
                roi = t[t.exit_reason == "roi"]
                hi = np.array([bars[p].high.loc[o:c].max() for p, o, c in zip(roi.pair, roi.open_date, roi.close_date)])
                r["roi_exits"] = int(len(roi))
                r["roi_rate_above_high"] = int((roi.close_rate.to_numpy() > hi * (1 + 1e-9)).sum())
                r["roi_touch_not_2bp_share"] = round(float((hi < roi.close_rate.to_numpy() * (1 + 2e-4)).mean()), 4) if len(roi) else 0.0
                r["roi_profit_min"] = round(float((roi.close_rate / roi.open_rate - 1).min()), 4) if len(roi) else None
                ok &= r["roi_rate_above_high"] == 0 and r["roi_touch_not_2bp_share"] <= 0.15
            if a.startswith("E1PL"):
                skips = d[d.event == "placebo"] if len(d) else d
                r["placebo_skip_share"] = {e: round(float(skips[skips.fold_id.isin(EARLY if e == "early" else GC.LATE)].skip.mean()), 4)
                                           for e in H} if len(skips) else None
        r["pass"] = bool(ok)
        out["books"][b] = r
        print(b, json.dumps(r, default=str))
    sm = {}
    for s in (1, 2):
        d = sidecar(f"E1_s{s}")
        for e in H:
            g = d[d.fold_id.isin(EARLY if e == "early" else GC.LATE)]
            arm_share = float((g.event == "cancel").sum()) / max(1, len(_orders(g)))
            pm = float(np.mean([out["books"][f"E1{k}_s{s}"]["placebo_skip_share"][e] for k in PL]))
            sm[f"s{s}_{e}"] = {"arm": round(arm_share, 4), "placebo_mean": round(pm, 4),
                               "ratio": round(pm / arm_share, 3) if arm_share else None}
    out["share_match"] = sm
    out["pass"] = bool(all(b["pass"] for b in out["books"].values())
                       and all(v["ratio"] is not None and 0.5 <= v["ratio"] <= 1.5 for v in sm.values()))
    print("share match", json.dumps(sm), "\ninstrument", "PASS" if out["pass"] else "FAIL")
    OUT.mkdir(exist_ok=True)
    (OUT / "instrument_part2.json").write_text(json.dumps(out, indent=1, default=str) + "\n")
    return 0 if out["pass"] else 1


def verdict() -> int:
    ins = json.loads((OUT / "instrument_part2.json").read_text())
    if not ins["pass"]:
        print("REFUSED: instrument failed -- INCONCLUSIVE, no P&L read")
        return 1
    r = {b: pct(b, trades(b)) for b in BOOKS}
    v = lambda b, e: r[b][e]
    doc = {"basis": "%/yr at a fixed 10,000 USD wallet, Kraken fee tiers by the book's volume; maker legs maker fee + no "
                    "half-spread, taker legs taker fee + 2 bp; g03 = all taker. early f00-f07 / late f08-f14",
           "books_pct_per_year": r, "arms": {}}
    comps = {"E1": ["g03"], "E2": ["g03"], "X": ["g03"], "E2X": ["g03", "E2", "X"]}
    for a, cs in comps.items():
        beats = {s: {c: all(v(f"{a}_s{s}", e) > v(f"{c}_s{s}", e) for e in H) for c in cs} for s in (1, 2)}
        comp = all(all(x.values()) for x in beats.values())
        d = {"beats_comparators_both_halves": beats,
             "gain_vs_g03": {f"s{s}": {e: round(v(f"{a}_s{s}", e) - v(f"g03_s{s}", e), 2) for e in H} for s in (1, 2)},
             "seed_mean": {e: round((v(f"{a}_s1", e) + v(f"{a}_s2", e)) / 2, 2) for e in H},
             "worthwhile_gt10_both_halves": {f"s{s}": all(v(f"{a}_s{s}", e) > 10 for e in H) for s in (1, 2)}}
        if a == "E1":
            ranks = {}
            for s in (1, 2):
                for e in H:
                    x = v(f"E1_s{s}", e)
                    pls = sorted(v(f"E1{k}_s{s}", e) for k in PL)
                    ranks[f"s{s}_{e}"] = {"beats": int(sum(x > p for p in pls)), "arm": x, "placebos_sorted": pls}
            plc = all(max(ranks[f"s{s}_{e}"]["beats"] for e in H) >= 6 for s in (1, 2))
            strong = all(x["beats"] == 10 for x in ranks.values())
            d.update(placebo_ranks=ranks, placebo_rule_both_seeds=plc,
                     tier="KEPT_STRONG" if comp and plc and strong else "KEPT" if comp and plc else "DROPPED")
        else:
            d["tier"] = "KEPT" if comp else "DROPPED"
        doc["arms"][a] = d
    doc["g03_seed_mean"] = {e: round((v("g03_s1", e) + v("g03_s2", e)) / 2, 2) for e in H}
    # 077 cash floor (specs/077-cash-hurdle-goals): excess over the T-bill rate of the same days >= 3 points, each half
    from research.cash_hurdle.cash import add_floor

    basis = "Kraken fee tiers, 15-minute candles, 10,000 USD wallet"
    doc["cash_floor"] = {b: add_floor({e: v(b, e) for e in H}, basis=basis)
                         for b in [f"{a}_s{s}" for a in ("g03", *comps) for s in (1, 2)]}
    doc["cash_floor"].update({f"{a}_seed_mean": add_floor(doc["arms"][a]["seed_mean"], basis=basis) for a in comps})
    (OUT / "verdict_part2.json").write_text(json.dumps(doc, indent=1) + "\n")
    print(json.dumps({k: x for k, x in doc.items() if k != "books_pct_per_year"}, indent=1))
    return 0


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "share":
        raise SystemExit(share(int(sys.argv[2])))
    raise SystemExit({"plans": plans, "keys": keys, "check": check, "verdict": verdict}[cmd]())
