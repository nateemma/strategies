"""Kraken maker, E2 1-minute check (research/kraken_maker/preregistration_m1.json): g03 and E2 re-run on f00-f14,
seeds 1+2, with freqtrade's --timeframe-detail 1m (Kraken 1-minute archive candles), so entry fills, the fallback and
every exit are simulated minute by minute inside the 15-minute bars.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.kraken_maker.m1 convert|plans|keys|check|verdict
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
ALL, EARLY, H = GC.ALL, GC.EARLY, mk.H
DATA = STRAT.parent / "data"
SRC1 = DATA / "external" / "kraken" / "ohlcvt1"
KRK = DATA / "kraken_priced"
PAIRS = ("ZEC", "XRP", "SOL", "LINK", "NEAR", "AAVE", "AVAX", "LTC", "BCH", "DOT")   # the whitelist (BTC/ETH: inputs only)
CFG = {"g03": "user_data/strategies/config/config_wf_krk_1m.json",
       "E2": "user_data/strategies/config/config_wf_krk_mk_1m.json"}
E2M = "NNNC_CS_ARO_KN_G03_MKE2M"
RID = {("g03", 1): "kn_g03_1m", ("g03", 2): "kn_g03_1m_2", ("E2", 1): "kn_mke2_1m", ("E2", 2): "kn_mke2_1m_2"}
BOOKS1 = {f"{a}_1m_s{s}": (RID[(a, s)], s) for a in ("g03", "E2") for s in (1, 2)}
mk.BOOKS.update(BOOKS1)                     # mk.trades / sidecar / net / pct read books from mk.BOOKS
OUT = mk.OUT
BAR_MS = 15 * 60 * 1000


def convert() -> int:
    """<SYM>USD_1.csv -> kraken_priced/<SYM>_USDT-1m.feather, no-trade minutes filled at the previous close with zero
    volume (as convert.py does for 15m); plus how well the 1m bars rebuild the 15m bars actually backtested"""
    man = {}
    for s in PAIRS:
        t = pd.read_csv(SRC1 / f"{s}USD_1.csv", header=None, names=["ts", "open", "high", "low", "close", "volume", "trades"])
        t["date"] = pd.to_datetime(t.ts, unit="s", utc=True)
        t = t.drop_duplicates("date").set_index("date").sort_index()
        idx = pd.date_range(t.index[0], t.index[-1], freq="1min", tz="UTC")
        n_present = len(t)
        t = t.reindex(idx)
        t["close"] = t["close"].ffill()
        for c in ("open", "high", "low"):
            t[c] = t[c].fillna(t["close"])
        t["volume"] = t["volume"].fillna(0.0)
        t = t.rename_axis("date").reset_index()[["date", "open", "high", "low", "close", "volume"]]
        p = KRK / f"{s}_USDT-1m.feather"
        t.to_feather(p)
        # agreement with the 15m file on the test span (2023-01-01 .. 2026-09-07), traded 15m bars only
        q = pd.read_feather(KRK / f"{s}_USDT-15m.feather")
        q["date"] = pd.to_datetime(q["date"], utc=True)
        q = q[(q.date >= "2023-01-01") & (q.date < "2026-09-07") & (q.volume > 0)].set_index("date")
        m = t.set_index("date").loc["2023-01-01":"2026-09-07"]
        m = m[m.volume > 0]          # traded minutes only: filled minutes (previous close) are not in Kraken's 15m bars
        r = m.resample("15min").agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
        r = r.reindex(q.index)
        agree = {c: round(float((np.abs(r[c] / q[c] - 1) <= 1e-9).mean()), 5) for c in ("open", "high", "low", "close")}
        agree["volume_rel_1pct"] = round(float((np.abs(r.volume / q.volume - 1) <= 0.01).mean()), 5)
        man[s] = {"bars": int(len(t)), "filled": int(len(t) - n_present), "first": str(t.date.min()), "last": str(t.date.max()),
                  "agree_15m_test_span": agree, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
        print(s, man[s]["bars"], man[s]["filled"], man[s]["last"][:16], agree)
    (KRK / "manifest_1m.json").write_text(json.dumps(man, indent=1) + "\n")
    return 0


def plans() -> int:
    mk._src(E2M, "Kraken g03 maker arm E2 for the 1-minute check (sidecar of its own; behaviour = E2)",
            "from NNNC_CS_ARO_KN_G03_MKE2 import NNNC_CS_ARO_KN_G03_MKE2  # noqa: E402\n\n\n"
            f"class {E2M}(NNNC_CS_ARO_KN_G03_MKE2):\n    pass\n")
    for (a, s), r in RID.items():
        src = mk.SRC[s] if a == "g03" else mk.rid("E2", s)
        p = copy.deepcopy(GC._plan(src))
        c = p["base_strategy"] if a == "g03" else E2M
        p.update(run_id=r, base_strategy=c, derived_from=src, config=CFG[a],
                 note=f"kraken_maker 1-minute check: {a}, seed {s}, timeframe_detail 1m")
        for f in p["folds"]:
            f.update(strategy_class=f"{c}_{f['fold_id']}", arm_tag=f"{r}_{f['fold_id']}", status="planned")
        GC._write(r, p)
    print("plans written:", list(RID.values()))
    return 0


def keys() -> int:
    bad = [(r, s, fid) for (a, s), r in RID.items() for fid in ALL if GT._key(r, fid, s) != GC._expected_key("g03", s, fid)]
    print("model keys differing from g03's:", bad or "none")
    return 1 if bad else 0


def trades(book: str) -> pd.DataFrame:
    """mk.trades with 'filled in its own bar' = filled before the bar closed (with 1m detail the fill time is the
    minute it filled, not the bar open; identical to mk's rule on 15m books)"""
    t = mk.trades(book)
    om = t.open_date.map(lambda x: int(x.timestamp() * 1000))
    t["entry_first_bar"] = (t.entry_fill_ms - om >= 0) & (t.entry_fill_ms - om < BAR_MS)
    t["fill_min"] = (t.entry_fill_ms - om) / 60000
    t["exit_in_entry_bar"] = (t.close_date - t.open_date) < pd.Timedelta(minutes=15)
    return t


def _bars1(pair: str) -> pd.DataFrame:
    d = pd.read_feather(KRK / f"{pair.replace('/', '_')}-1m.feather")
    d["date"] = pd.to_datetime(d["date"], utc=True)
    return d.set_index("date")


def _log_1m(book: str) -> list:
    """folds whose arm log does not show the book's 1m-detail config (freqtrade does not log the detail timeframe)"""
    r, s = mk.BOOKS[book]
    cfg = CFG[book.split("_")[0]]
    bad = []
    for f in GC._tags(r, s)["folds"]:
        log = Path(f"/tmp/wf_arm_{f['arm_tag']}.log")
        txt = log.read_text(errors="ignore") if log.exists() else ""
        if f"Using config: {cfg} ..." not in txt:
            bad.append(f["fold_id"])
    return bad


def check() -> int:
    out = {"books": {}}
    man = json.loads((KRK / "manifest_1m.json").read_text())
    out["data_1m"] = {s: {"last": v["last"], "agree": v["agree_15m_test_span"]} for s, v in man.items()}
    data_ok = all(v["last"] >= "2026-09-07" and min(v["agree_15m_test_span"][c] for c in ("high", "low")) >= 0.99
                  for v in man.values())
    out["data_1m_ok"] = bool(data_ok)
    cache = {b: trades(b) for b in BOOKS1}
    ref15 = {f"{a}_s{s}": mk.trades(f"{a}_s{s}") for a in ("g03", "E2") for s in (1, 2)}
    key = lambda t: set(zip(t.pair, t.open_date.astype(str)))
    pairs = sorted({p for t in cache.values() for p in t.pair.unique()})
    bars = {p: mk._bars(p) for p in pairs}
    bars1 = {p: _bars1(p) for p in pairs}
    for b, t in cache.items():
        a, s = b.split("_")[0], b[-2:]
        r = {"trades": int(len(t)), "zero_trade_folds": sorted(set(ALL) - set(t.fold_id.unique())),
             "folds_bad_log": mk._log_ok(b), "folds_no_1m_in_log": _log_1m(b),
             "exits_in_entry_bar": int(t.exit_in_entry_bar.sum()),
             "entries_off_15m_grid": int((t.open_date.dt.minute % 15 != 0).sum())}   # amendment 1: mid-bar entries
        ref = ref15[f"{a}_{s}"]
        r["entry_overlap_vs_15m_same_book"] = {e: round(len(key(t[t.era == e]) & key(ref[ref.era == e]))
                                                        / max(1, len(key(ref[ref.era == e]))), 4) for e in H}
        ok = not (r["zero_trade_folds"] or r["folds_bad_log"] or r["folds_no_1m_in_log"])
        ok &= min(r["entry_overlap_vs_15m_same_book"].values()) >= 0.85
        if a == "E2":
            d = mk.sidecar(b)
            e = mk._entry_check(b, t, d, bars)
            # amendment 1: with detail candles freqtrade also opens a pending signal at the minute a slot frees up, so
            # some orders start mid-bar. The 15m-bar tests (fill vs the bar's low, touch-only share) are re-done on the
            # orders that start on the 15m grid; mid-bar orders are tested against the 1m lows of their own 15-minute
            # resting window (reached_not_filled_in_bar / filled_in_bar_not_reached below cover every order).
            on = lambda x: x.dt.minute % 15 == 0
            e_on = mk._entry_check(b, t[on(t.open_date)], d[on(d.time)], bars)
            for kk in ("first_bar_fill_above_low", "first_bar_touch_not_1bp", "first_bar_touch_not_1bp_share"):
                e[f"{kk}_all_orders_reported"] = e[kk]
                e[kk] = e_on[kk]
            e["orders_off_15m_grid"] = int((~on(mk._orders(d).time)).sum())
            fb = d[d.event == "fallback"].copy()
            fb["at"] = pd.to_datetime(fb["at"], utc=True)
            # replace mk's 15m-open test: the backtester re-prices at the 1m open of the first minute of the next bar
            k = fb.merge(t, left_on=["fold_id", "pair", "time"], right_on=["fold_id", "pair", "open_date"])
            o1 = np.array([bars1[p].open.get(x + pd.Timedelta(minutes=15), np.nan) for p, x in zip(k.pair, k.time)])
            e["fallback_rate_off_next_open_1m"] = int((np.abs(k.open_rate.to_numpy() / o1 - 1) > 1e-6).sum())
            e["fallback_rate_off_next_open_15m_reported"] = e.pop("fallback_rate_off_next_open")
            e["fallback_not_at_bar_end"] = int(((fb["at"] - fb["time"]) != pd.Timedelta(minutes=15)).sum())
            # the 1m price path decides: an order fills in its bar iff a 1m low in the bar reached its rate
            od = mk._orders(d).merge(t[["fold_id", "pair", "open_date", "entry_first_bar"]], how="left",
                                     left_on=["fold_id", "pair", "time"], right_on=["fold_id", "pair", "open_date"])
            low1 = np.array([bars1[p].low.loc[x:x + pd.Timedelta(minutes=14)].min() for p, x in zip(od.pair, od.time)])
            inbar = od.entry_first_bar.fillna(False).astype(bool).to_numpy()
            reach = low1 <= od.rate.to_numpy() * (1 + 1e-9)
            e["reached_not_filled_in_bar"] = int((reach & ~inbar).sum())
            e["filled_in_bar_not_reached"] = int((inbar & ~reach).sum())
            g = d[d.event == "gapfill"] if len(d) else d
            gm = g.merge(t, left_on=["fold_id", "pair", "time"], right_on=["fold_id", "pair", "open_date"])
            e["gap_fills"] = int(len(g))
            e["gap_fill_share_of_maker_fills"] = round(len(g) / max(1, int(t.entry_first_bar.sum())), 4)
            e["gap_fill_off_order_price"] = int((np.abs(gm.open_rate / gm.price - 1) > 1e-9).sum()) + int(len(g) - len(gm))
            mf = t[t.entry_first_bar]
            e["maker_fill_minute_quartiles"] = [round(float(x), 1) for x in mf.fill_min.quantile([0.25, 0.5, 0.75])] if len(mf) else None
            e["fallback_trades_fill_not_at_15"] = int((t.open_date.isin(k.time) & ~t.entry_first_bar & (t.fill_min != 15)).sum())
            e["maker_fills_after_minute_0"] = int((mf.fill_min > 0).sum())   # > 0 only with 1m detail active
            r.update(e)
            ok &= (e["post_not_below_open"] == 0 and e["order_rate_not_below_open"] == 0
                   and e["first_bar_fill_above_low"] == 0 and e["first_bar_fill_off_order_rate"] == 0
                   and e["fallback_untraded_unexplained"] == 0 and e["fallback_traded_below_volume"] == 0
                   and e["fallback_rate_off_next_open_1m"] == 0 and e["fallback_not_at_bar_end"] == 0
                   and e["fallback_trades_fill_not_at_15"] == 0 and e["reached_not_filled_in_bar"] == 0
                   and e["filled_in_bar_not_reached"] == 0 and e["gap_fill_off_order_price"] == 0
                   and e["first_bar_touch_not_1bp_share"] <= 0.15 and e["maker_fills_after_minute_0"] > 0)
        r["pass"] = bool(ok)
        out["books"][b] = r
        print(b, json.dumps(r, default=str))
    out["pass"] = bool(data_ok and all(b["pass"] for b in out["books"].values()))
    print("data_1m_ok", data_ok, "\ninstrument", "PASS" if out["pass"] else "FAIL")
    (OUT / "instrument_m1.json").write_text(json.dumps(out, indent=1, default=str) + "\n")
    return 0 if out["pass"] else 1


def verdict() -> int:
    ins = json.loads((OUT / "instrument_m1.json").read_text())
    if not ins["pass"]:
        print("REFUSED: instrument failed -- INCONCLUSIVE, no P&L read")
        return 1
    r = {b: mk.pct(b, trades(b)) for b in BOOKS1}
    r15 = {b: mk.pct(b, mk.trades(b)) for b in ("g03_s1", "g03_s2", "E2_s1", "E2_s2")}
    v = lambda b, e: r[b][e]
    beats = {f"s{s}": all(v(f"E2_1m_s{s}", e) > v(f"g03_1m_s{s}", e) for e in H) for s in (1, 2)}
    doc = {"basis": "%/yr at a fixed 10,000 USD wallet, Kraken fee tiers by the book's volume; E2 entries filled before "
                    "their bar closed pay the maker fee and no half-spread, other legs taker fee + 2 bp; g03 all taker. "
                    "early f00-f07 / late f08-f14; all books simulated with 1m detail",
           "books_pct_per_year_1m": r, "books_pct_per_year_15m": r15,
           "E2_beats_g03_both_halves_1m": beats,
           "gain_vs_g03_1m": {f"s{s}": {e: round(v(f"E2_1m_s{s}", e) - v(f"g03_1m_s{s}", e), 2) for e in H} for s in (1, 2)},
           "gain_vs_g03_15m": {f"s{s}": {e: round(r15[f"E2_s{s}"][e] - r15[f"g03_s{s}"][e], 2) for e in H} for s in (1, 2)},
           "change_15m_to_1m": {b: {e: round(v(b, e) - r15[b.replace("_1m", "")][e], 2) for e in H} for b in BOOKS1},
           "seed_mean_1m": {b: {e: round((v(f"{b}_1m_s1", e) + v(f"{b}_1m_s2", e)) / 2, 2) for e in H} for b in ("g03", "E2")},
           "worthwhile_gt10_both_halves": {f"s{s}": all(v(f"E2_1m_s{s}", e) > 10 for e in H) for s in (1, 2)},
           "tier": "KEPT" if all(beats.values()) else "DROPPED"}
    # 077 cash floor (specs/077-cash-hurdle-goals): excess over the T-bill rate of the same days >= 3 points, each half
    from research.cash_hurdle.cash import add_floor

    basis = "Kraken fee tiers, 1-minute simulation, 10,000 USD wallet"
    cf = {b: add_floor({e: v(b, e) for e in H}, basis=basis) for b in BOOKS1}
    cf.update({f"{a}_1m_seed_mean": add_floor(doc["seed_mean_1m"][a], basis=basis) for a in ("g03", "E2")})
    doc["cash_floor"] = cf
    (OUT / "verdict_m1.json").write_text(json.dumps(doc, indent=1) + "\n")
    print(json.dumps({k: x for k, x in doc.items() if not k.startswith("books_")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit({"convert": convert, "plans": plans, "keys": keys, "check": check, "verdict": verdict}[sys.argv[1]]())
