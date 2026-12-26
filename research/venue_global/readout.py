"""085 readout: instrument check, then Binance global results, sensitivity, cost swap and cash floor.

    PYTHONPATH=.:evaluation:NNNC ../../.venv/bin/python -m research.venue_global.readout check [book ...]|results

check with book names checks those and keeps the recorded entries of the others (their run logs live in /tmp).
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
STRAT = HERE.parents[1]
ROOT = STRAT.parents[1]
# the crash flags and BEAR days of THIS venue, before any crash mixin is imported (as the runner exports them)
os.environ["FT_CRASH_FLAGS"] = str(HERE / "out" / "flags_A1_global.json")
os.environ["FT_BEAR_BTC"] = str(ROOT / "user_data" / "data" / "binance_global_priced" / "BTC_USDT-15m.feather")
sys.path[:0] = [str(STRAT), str(STRAT / "evaluation"), str(STRAT / "NNNC")]

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from research.kraken_hold import f15h  # noqa: E402,F401  (registers the Kraken f15 books)
from research.kraken_hold import hold as HO  # noqa: E402
from research.kraken_hold import opt1 as O  # noqa: E402
from research.kraken_hold import opt3  # noqa: E402,F401  (registers the Kraken S25 books)
from research.kraken_maker import m1 as M1  # noqa: E402
from research.kraken_maker import mk  # noqa: E402
from research.kraken_mx import mx  # noqa: E402
from research.vol_sizer import vs  # noqa: E402
from research.vol_tilt import vt  # noqa: E402,F401  (registers the MXVT books)
from research.venue_global import books as B  # noqa: E402

OUT = HERE / "out"
WALLET = 10000
PCT = vt._pct0                       # 096's percentile (vt replaces vs.percentile)
BT_FEE = 0.001
FEE = {"base": 0.001, "bnb": 0.00075}
SPREAD = {"base": 0.0001, "wide": 0.0003}
MAKER = {"he2s25", *B.MXB}
KTRACK = ("g03", "he2s25", *B.MXB)
VOL = {"mx": None, "mxvs": "VS", "mxvt": "VT"}         # the vs.use() variant of each maker-exit book
Q22 = ("f00", "f01", "f02", "f03")
F15_YEARS = 90 / 365.25
# Kraken runs of the Kraken-track books, for the venue rows and the cost swap: (book, period) -> book name at seed {s}
KRAKEN = {("g03", "wf"): "g03_1m_s{s}", ("g03", "y22"): "g03y22m_s{s}", ("g03", "f15"): "g03_f15m_s{s}",
          ("he2s25", "wf"): "S251m_s{s}", ("he2s25", "y22"): "S25y22m_s{s}", ("he2s25", "f15"): "HE2S25_f15m_s{s}"}
KRAKEN |= {(b, p): f"{b.upper()}{x}" for b in B.MXB for p, x in (("wf", "1m_s{s}"), ("y22", "y22m_s{s}"), ("f15", "_f15m_s{s}"))}
KRAKEN_LABEL = {"g03": "g03_1m_s1", "he2s25": "E2y22m_s1"}       # opt1.net keys taker / maker on the label

for _b in B.BOOKS:
    for _p in B.PERIODS:
        for _s in B.SEEDS:
            mk.BOOKS[f"{B.rid(_b, _p, _s)}"] = (B.rid(_b, _p, _s), _s)
            mk.BOOKS[f"src_{B.rid(_b, _p, _s)}"] = (B.BOOKS[_b][1][_p][_s], _s)


def _cls_files(r: str, s: int) -> list[str]:
    return [f["strategy_class"] + ("" if s == 1 else f"_s{s}") for f in mk.GC._tags(r, s)["folds"]]


def _hold_keys(r: str, s: int) -> set:
    k = set()
    for c in _cls_files(r, s):
        f = HO.SIDECAR / f"{c}.jsonl"
        if f.is_file():
            k |= {(d["pair"], d["open"]) for d in map(json.loads, filter(str.strip, f.read_text().splitlines())) if d.get("event") == "hold"}
    return k


def _bs_log(r: str, s: int) -> dict:
    out = {}
    for c in _cls_files(r, s):
        f = HO.SIDECAR / f"{c}_bs.jsonl"
        if f.is_file():
            for d in map(json.loads, filter(str.strip, f.read_text().splitlines())):
                out[(d["pair"], d["time"])] = d
    return out


def _log_bad(book: str, r: str, s: int) -> list:
    bad = []
    for f in mk.GC._tags(r, s)["folds"]:
        log = Path(f"/tmp/wf_arm_{f['arm_tag']}.log")
        txt = log.read_text(errors="ignore") if log.exists() else ""
        key = B.GT._key(r, f["fold_id"], s)
        # the store dir can be a symlink to an older model dir (e.g. models/<key> -> ../NNNC_ARO_f00); the loader logs the target
        real = (STRAT / "saved_data" / "models" / key).resolve()
        if (f"Using config: {B.CFG[B.BOOKS[book][0]]} ..." not in txt or f"Using data directory: {B.DATADIR} ..." not in txt
                or not (f"saved_data/models/{key}/" in txt or f"MLX model loaded: {real}/" in txt)):
            bad.append(f["fold_id"])
    return bad


def _events(r: str, s: int) -> dict:
    """086's exit log of a Binance global run: (pair, open ISO) -> events"""
    out: dict = {}
    for c in _cls_files(r, s):
        f = mx.SIDECAR / f"{c}.jsonl"
        for d in map(json.loads, filter(str.strip, f.read_text().splitlines())) if f.is_file() else ():
            out.setdefault((d["pair"], d["open"]), []).append(d)
    return out


def _vol_check(book: str, period: str, r: str, s: int, t: pd.DataFrame) -> dict:
    """every trade's multiplier against the frozen pool and the Binance bars, and that the tilt reached the stakes"""
    rows = [json.loads(x) for c in _cls_files(r, s) for x in (vs.SIDECAR / f"{c}.jsonl").read_text().splitlines() if x.strip()]
    d = pd.DataFrame(rows)
    d["open_date"] = pd.to_datetime(d.time, utc=True)
    ref = M1.trades(B.rid("mx", period, s))
    j = vs._joined(t, d.drop_duplicates(["pair", "open_date"], keep="last"), ref)
    P = json.loads((vs.HERE / "pools.json").read_text())[period][str(s)]
    k = {"mxvs": lambda p: 0.5 + p, "mxvt": lambda p: 2 * p}[book]
    want = [k(PCT(P[f], a)) if f in P else 1.0 for f, a in zip(j.fold_id, j.v)]
    v = pd.Series(np.nan, index=j.index)
    for p, g in j.groupby("pair"):
        b = pd.read_feather(ROOT / B.DATADIR / f"{p.replace('/', '_')}-15m.feather")
        V = np.log(b.close).diff().rolling(64).std().set_axis(pd.DatetimeIndex(b.date) + pd.Timedelta(minutes=15))
        v[g.index] = V.reindex(pd.DatetimeIndex(g.open_date).floor("15min")).to_numpy()     # some entries open inside a bar
    sh = j[j.stake_mx.notna()]
    out = {"no_decision": int(j.m.isna().sum()), "m_agree": round(float(np.isclose(j.m, want, atol=1e-9).mean()), 4),
           "v_agree": round(float(np.isclose(j.v, v, rtol=1e-6, atol=0).mean()), 4), "mx_entries_kept": round(len(sh) / len(ref), 4),
           "tilt_rho": round(float((sh.stake_amount / sh.stake_mx).corr(sh.m, method="spearman")), 3)}
    out["ok"] = bool(out["no_decision"] == 0 and out["m_agree"] == 1 and out["v_agree"] >= 0.99 and out["mx_entries_kept"] >= 0.85
                     and (period != "wf" or out["tilt_rho"] >= 0.5))
    return out


def _coin_step_usd(t: pd.DataFrame) -> pd.Series:
    """one coin step (the finest decimal seen in the pair's own trade amounts) at each trade's price: stakes round down to it,
    twice if the maker entry did not fill and the order was placed again"""
    coins = t.stake_amount / t.open_rate
    dec = {p: next((d for d in range(9) if np.allclose(c, c.round(d), rtol=0, atol=1e-7)), 8) for p, c in coins.groupby(t.pair)}
    return t.open_rate * t.pair.map(lambda p: 10.0 ** -dec[p]) * np.where(t.entry_first_bar.astype(bool), 1, 2)


def check(only: list) -> int:
    data = json.loads((OUT / "data.json").read_text())
    old = json.loads((OUT / "instrument.json").read_text())["books"] if set(only) != set(B.BOOKS) else {}
    out = {"data_accepted": data["accepted"], "books": {}}
    ok_all = bool(data["accepted"])
    e2ref = {s: M1.trades(f"E2_1m_s{s}").entry_first_bar.mean() for s in B.SEEDS}
    for book in B.BOOKS:
        for period in B.PERIODS:
            for s in B.SEEDS:
                r = B.rid(book, period, s)
                if book not in only:
                    out["books"][r] = old[r]
                    ok_all &= old[r]["pass"]
                    continue
                t, src = M1.trades(r), M1.trades(f"src_{r}")
                rec = {"trades": int(len(t)), "folds_bad_log": _log_bad(book, r, s)}
                if period == "wf":
                    rec["zero_trade_folds"] = sorted(set(mk.GC.ALL) - set(t.fold_id.unique()))
                m = t.merge(src[["pair", "open_date", "open_rate"]], on=["pair", "open_date"], suffixes=("", "_src"))
                rec["matched_with_source"] = int(len(m))
                rec["open_rate_differs_share"] = round(float((~np.isclose(m.open_rate, m.open_rate_src, rtol=1e-9)).mean()), 4) if len(m) else None
                ok = len(t) > 0 and not rec["folds_bad_log"] and not rec.get("zero_trade_folds") \
                    and (rec["open_rate_differs_share"] is None or rec["open_rate_differs_share"] > 0.5)
                if book in MAKER:
                    hk = _hold_keys(r, s)
                    held = pd.Series([(p, o.isoformat()) in hk for p, o in zip(t.pair, t.open_date, strict=True)], index=t.index)
                    crash = HO._crash(t)
                    lg = _bs_log(r, s)
                    rr = [lg.get((p, o.isoformat())) for p, o in zip(t.pair, t.open_date, strict=True)]
                    rec.update(crash_entries=int(crash.sum()), held=int(held.sum()), held_not_crash=int((held & ~crash).sum()),
                               crash_not_held=int((crash & ~held).sum()),
                               held_cut_after_grace=int(((t.exit_reason == "trailing_stop_loss") & held).sum()),
                               bear_entries=int(sum(bool(x and x["bear"]) for x in rr)),
                               log_scale_mismatch=int(sum(1 for x in lg.values() if abs(
                                   x["out"] - (max(round(x["in"] * 0.25, 2), x["min"]) if x["bear"] else x["in"])) > 0.011)),
                               trades_unmatched_or_stake_mismatch=int(sum(1 for x, st, lot in zip(rr, t.stake_amount, _coin_step_usd(t), strict=True)
                                                                          if x is None or abs(st - x["out"]) > max(0.02 * x["out"], lot) + 0.01)),
                               maker_fill_ratio_vs_E2_1m=round(float(t.entry_first_bar.mean() / e2ref[s]), 3))
                    ok &= not (rec["held_not_crash"] or rec["crash_not_held"] or rec["held_cut_after_grace"]
                               or rec["log_scale_mismatch"] or rec["trades_unmatched_or_stake_mismatch"])
                    ok &= 0.5 <= rec["maker_fill_ratio_vs_E2_1m"] <= 1.5
                if book in B.MXB:
                    q = mx._mech(t, _events(r, s))
                    ok &= not (q["custom_no_post"] or q["custom_unaccounted"] or q["fills_at_or_before_post"] or q["fills_off_post_price"])
                    ok &= q["maker_share_of_custom"] > 0.3
                    rec.update(q)
                if VOL.get(book):
                    q = _vol_check(book, period, r, s, t)
                    ok &= q.pop("ok")
                    rec.update(q)
                rec["pass"] = bool(ok)
                ok_all &= ok
                out["books"][r] = rec
                print(r, json.dumps(rec), flush=True)
    out["pass"] = bool(ok_all)
    print("instrument", "PASS" if ok_all else "FAIL")
    (OUT / "instrument.json").write_text(json.dumps(out, indent=1) + "\n")
    return 0 if ok_all else 1


# ---- metrics --------------------------------------------------------------------------------------------------------
def gross(t: pd.DataFrame) -> pd.Series:
    """before any trading cost: the backtest's own fee (BT_FEE per side, already in profit_abs) added back"""
    return t.profit_abs + t.stake_amount.astype(float) * 2 * BT_FEE


def net_global(t: pd.DataFrame, maker: bool, fee: float = FEE["base"], spread: float = SPREAD["base"]) -> pd.Series:
    """Binance global: fee on both legs (maker = taker at the base tier), spread on taker legs; maker in-bar entries
    and filled maker exit posts pay no spread"""
    st = t.stake_amount.astype(float)
    em = t.entry_first_bar.astype(bool) & maker
    xm = t.exit_maker.astype(bool) if "exit_maker" in t else pd.Series(False, index=t.index)
    legs = (~em).astype(int) + (~xm).astype(int)
    return t.profit_abs - st * (2 * fee - 2 * BT_FEE) - st * spread * legs


def net_kraken(t: pd.DataFrame, book: str) -> pd.Series:
    return mx.net(t, t.exit_maker).net if book in B.MXB else O.net(KRAKEN_LABEL[book], t).net


def _global(book: str, r: str, s: int) -> pd.DataFrame:
    t = M1.trades(r)
    return t.assign(exit_maker=mx._xm(t, _events(r, s))) if book in B.MXB else t


def _kraken(book: str, period: str, s: int) -> pd.DataFrame:
    b = KRAKEN[(book, period)].format(s=s)
    t = M1.trades(b)
    if book not in B.MXB:
        return t
    with vs.use(VOL[book]):
        return t.assign(exit_maker=mx._xm(t, mx._events(b)))


def _metrics(t: pd.DataFrame, n: pd.Series, period: str) -> dict:
    from research.venue_kraken.tiers import YEARS

    if period == "wf":
        return {**{e: round(100 * float(n[t.era == e].sum()) / WALLET / YEARS[e], 2) for e in ("early", "late")},
                "trades_early": int((t.era == "early").sum()), "trades_late": int((t.era == "late").sum())}
    if period == "y22":
        q = {f: 100 * float(n[t.fold_id == f].sum()) / WALLET for f in Q22}
        o = t.close_date.argsort().to_numpy()
        eq = np.concatenate([[WALLET], WALLET + np.cumsum(n.to_numpy()[o])])
        dd = float(-100 * (eq / np.maximum.accumulate(eq) - 1).min())
        return {"y2022": round(sum(q.values()), 2), "dd2022": round(dd, 2), "risk_met": bool(sum(q.values()) >= -15 and dd <= 25),
                "trades_2022": int(len(t))}
    return {"f15_total": round(100 * float(n.sum()) / WALLET, 2), "trades_f15": int(len(t))}


def results() -> int:
    if not json.loads((OUT / "instrument.json").read_text())["pass"]:
        print("REFUSED: instrument failed -- no P&L read")
        return 1
    from research.cash_hurdle.cash import add_floor, cash_pct

    res = {"basis": {"global": "Binance global prices, 1-minute detail, base fee 0.10 % both legs, 1 bp spread on taker legs "
                               "(maker in-bar entries and filled maker exit posts none), fixed 10,000 USD wallet; %/yr in the halves, totals for 2022 and f15",
                     "kraken": "Kraken prices, 1-minute detail, Kraken fee tiers by the book's volume, 2 bp spread on taker legs",
                     "binance.us": "binance.us prices (recorded runs, 15-minute), backtest fee 0.10 %/side, no spread: before live US costs"},
           "cash": {"y2022": round(cash_pct("2022-01-01", "2023-01-01"), 2), "f15": round(cash_pct("2026-09-07", "2026-12-07"), 2)},
           "books": {}}
    for book in B.BOOKS:
        maker = book in MAKER
        rows = {}
        for s in B.SEEDS:
            g = {}
            for period in B.PERIODS:
                r = B.rid(book, period, s)
                t, src = _global(book, r, s), M1.trades(f"src_{r}")
                gl = {k: _metrics(t, n, period) for k, n in (
                    ("net", net_global(t, maker)), ("gross", gross(t)), ("bnb", net_global(t, maker, fee=FEE["bnb"])),
                    ("spread3", net_global(t, maker, spread=SPREAD["wide"])))}
                row = {"global": gl}
                if book in KTRACK:
                    k = _kraken(book, period, s)
                    row["kraken"] = {"net": _metrics(k, net_kraken(k, book), period), "gross": _metrics(k, gross(k), period),
                                     "at_global_costs": _metrics(k, net_global(k, maker), period)}
                    row["global_at_kraken_costs"] = _metrics(t, net_kraken(t, book), period)
                else:
                    row["binance_us"] = {"net": _metrics(src, src.profit_abs, period)}
                g[period] = row
            rows[s] = g
        res["books"][book] = rows
    # seed means, cash floor, cost swap decomposition
    def mean(book, path):
        vals = []
        for s in B.SEEDS:
            x = res["books"][book][s]
            for p in path:
                x = x[p]
            vals.append(x)
        return round(float(np.mean(vals)), 2)

    summary = {}
    for book in B.BOOKS:
        venues = {"global": ("global", "net")} | ({"kraken": ("kraken", "net")} if book in KTRACK else {"binance.us": ("binance_us", "net")})
        sb = {}
        for v, (a, b) in venues.items():
            m = {"early": mean(book, ["wf", a, b, "early"]), "late": mean(book, ["wf", a, b, "late"]),
                 "y2022": mean(book, ["y22", a, b, "y2022"]), "dd2022": mean(book, ["y22", a, b, "dd2022"]),
                 "f15_total": mean(book, ["f15", a, b, "f15_total"])}
            m["risk_met_both_seeds"] = all(res["books"][book][s]["y22"][a][b]["risk_met"] for s in B.SEEDS)
            m["cash_floor"] = add_floor({"early": m["early"], "late": m["late"]}, basis=res["basis"]["global" if v == "global" else
                                        ("kraken" if v == "kraken" else "binance.us")])
            m["trades"] = {k: int(np.mean([res["books"][book][s][p][a][b][k] for s in B.SEEDS])) for p, k in
                           (("wf", "trades_early"), ("wf", "trades_late"), ("y22", "trades_2022"), ("f15", "trades_f15"))}
            if v == "global":
                m["gross"] = {"early": mean(book, ["wf", "global", "gross", "early"]), "late": mean(book, ["wf", "global", "gross", "late"]),
                              "y2022": mean(book, ["y22", "global", "gross", "y2022"]), "f15_total": mean(book, ["f15", "global", "gross", "f15_total"])}
                m["bnb"] = {"early": mean(book, ["wf", "global", "bnb", "early"]), "late": mean(book, ["wf", "global", "bnb", "late"])}
                m["spread3"] = {"early": mean(book, ["wf", "global", "spread3", "early"]), "late": mean(book, ["wf", "global", "spread3", "late"])}
            if book == "all3k" and v == "binance.us":   # no recorded all3k 2022 run on binance.us: its source is cs_aro's
                m.update(y2022=None, dd2022=None, risk_met_both_seeds=None, note_2022="not run on binance.us (source run is cs_aro's)")
                m["trades"]["trades_2022"] = None
            sb[v] = m
        if book in KTRACK:
            sw = {}
            for p, key in (("wf", "early"), ("wf", "late"), ("y22", "y2022"), ("f15", "f15_total")):
                kk = mean(book, [p, "kraken", "net", key])
                kg = mean(book, [p, "kraken", "at_global_costs", key])
                gg = mean(book, [p, "global", "net", key])
                gk = mean(book, [p, "global_at_kraken_costs", key])
                sw[key] = {"kraken_at_kraken_costs": kk, "kraken_at_global_costs": kg, "global_at_global_costs": gg,
                           "global_at_kraken_costs": gk, "gap": round(kk - gg, 2), "price_part": round(kg - gg, 2),
                           "cost_part": round(kk - kg, 2)}
                assert abs(sw[key]["price_part"] + sw[key]["cost_part"] - sw[key]["gap"]) <= 0.1, (book, key, sw[key])
            sb["cost_swap"] = sw
        summary[book] = sb
    res["summary"] = summary
    (OUT / "results.json").write_text(json.dumps(res, indent=1, sort_keys=True, default=float) + "\n")
    print(json.dumps(summary, indent=1, default=float)[:6000])
    return 0


if __name__ == "__main__":
    raise SystemExit(check(sys.argv[2:] or list(B.BOOKS)) if sys.argv[1] == "check" else results())
