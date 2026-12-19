"""082 amendment 5 (research/kraken_hold/preregistration.json): HE2 + S25 vs g03 / E2 / HE2 on f15 at 1-minute detail.

    PYTHONPATH=.:evaluation:NNNC ../../.venv/bin/python -m research.kraken_hold.f15h data|flags|build|keys|check|verdict
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
STRAT = HERE.parents[1]
ROOT = STRAT.parents[1]
sys.path[:0] = [str(STRAT), str(STRAT / "evaluation"), str(STRAT / "NNNC")]
os.environ.setdefault("FT_CRASH_FLAGS", str(STRAT / "research" / "kraken_crash" / "flags_A1_f15.json"))
os.environ.setdefault("FT_BEAR_BTC", str(ROOT / "user_data" / "data" / "kraken_f15" / "BTC_USDT-15m.feather"))

from research.forward_f15 import f15 as F  # noqa: E402
from research.kraken_hold import opt1 as O  # noqa: E402
from research.kraken_hold import hold as HO  # noqa: E402

DATA = ROOT / "user_data" / "data"
ARCH = DATA / "kraken_priced"
KF15 = F.KRK_F15
TRADES = DATA / "external" / "kraken" / "trades"
TRADED = ("ZEC", "XRP", "SOL", "LINK", "NEAR", "AAVE", "AVAX", "LTC", "BCH", "DOT")
OVL = (pd.Timestamp("2026-09-01", tz="UTC"), pd.Timestamp("2026-10-01", tz="UTC"))
END = F.DATA_END                                                   # 2026-12-07 (exclusive)
OUT = HERE / "out_f15"
FLAGS_F15 = STRAT / "research" / "kraken_crash" / "flags_A1_f15.json"
CFG = {"taker": "user_data/strategies/config/config_wf_krk_f15_1m.json",
       "maker": "user_data/strategies/config/config_wf_krk_mk_f15_1m.json"}
BASE = "NNNC_CS_ARO_KN_G03_F15"
# label -> (class, maker, hold, bear scale)
LAB = {"g03": (BASE, False, False, None), "E2": (f"{BASE}_MKE2", True, False, None),
       "HE2": (f"{BASE}_CHE2", True, True, None), "HE2S25": (f"{BASE}_CHE2S25", True, True, 0.25)}
BOOKS = {f"{l}_f15m_s{s}": (f"f15m_{l.lower()}_{s}", s) for l in LAB for s in (1, 2)}


# ---- data ---------------------------------------------------------------------------------------------------------
def _m1_trades(sym: str) -> pd.DataFrame:
    t = pd.read_parquet(TRADES / f"{sym}USD.parquet").sort_values(["ts", "id"])
    t["date"] = pd.to_datetime(t.ts, unit="ms", utc=True).dt.floor("1min")
    g = t.groupby("date")
    return pd.DataFrame({"open": g.price.first(), "high": g.price.max(), "low": g.price.min(), "close": g.price.last(),
                         "volume": g.amount.sum()})


def data() -> int:
    man, ok = {}, True
    for s in TRADED:
        a = pd.read_feather(ARCH / f"{s}_USDT-1m.feather")
        b = _m1_trades(s)
        # acceptance 1: trade-built minutes vs the archive on 2026-09 (traded minutes)
        ao = a.set_index("date").loc[OVL[0]:OVL[1] - pd.Timedelta(minutes=1)]
        ao = ao[ao.volume > 0]
        j = ao.join(b, rsuffix="_t", how="left")
        px = np.all([np.isclose(j[c], j[f"{c}_t"], rtol=1e-9, atol=0) for c in ("open", "high", "low", "close")], axis=0)
        vol = np.isclose(j.volume, j.volume_t, rtol=1e-6, atol=0)
        r1 = float((px & vol).mean())
        r1_px = float(px.mean())
        # forward minutes 2026-10-01 .. END, empty minutes at the previous close with zero volume
        idx = pd.date_range(a.date.max() + pd.Timedelta(minutes=1), END - pd.Timedelta(minutes=1), freq="1min", tz="UTC")
        f = b.reindex(idx)
        present = int(f.close.notna().sum())
        f["close"] = f["close"].ffill().fillna(float(a.close.iloc[-1]))
        for c in ("open", "high", "low"):
            f[c] = f[c].fillna(f["close"])
        f["volume"] = f["volume"].fillna(0.0)
        f = f.rename_axis("date").reset_index()[["date", "open", "high", "low", "close", "volume"]]
        t = pd.concat([a[["date", "open", "high", "low", "close", "volume"]], f], ignore_index=True)
        t["date"] = t["date"].astype(a["date"].dtype)
        if not (t.date.diff().dropna() == pd.Timedelta(minutes=1)).all():
            raise SystemExit(f"REFUSED: {s} 1m bars not continuous")
        # acceptance 2: the 1m bars rebuild kraken_f15's 15m bars on 2026-10-01 .. END
        q = pd.read_feather(KF15 / f"{s}_USDT-15m.feather")
        q["date"] = pd.to_datetime(q.date, utc=True)
        q = q.set_index("date").loc[OVL[1]:END - pd.Timedelta(minutes=15)]
        m = t.set_index("date").loc[OVL[1]:END - pd.Timedelta(minutes=1)]
        m.index = pd.DatetimeIndex(m.index).tz_convert("UTC")
        m = m[m.volume > 0]                       # traded minutes only (a filled minute carries the previous close)
        r15 = m.resample("15min").agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
        jj = q.join(r15, rsuffix="_m")
        good = np.all([np.isclose(jj[c], jj[f"{c}_m"], rtol=1e-9) for c in ("open", "high", "low", "close")], axis=0) \
            & np.isclose(jj.volume, jj.volume_m, rtol=1e-6)
        r2 = float(good.mean())
        man[s] = {"overlap_traded_minutes": int(len(j)), "overlap_match": round(r1, 5), "overlap_price_match": round(r1_px, 5),
                  "forward_minutes": int(len(f)), "forward_traded": present, "rebuild_15m_bars": int(len(jj)),
                  "rebuild_15m_match": round(r2, 5), "last": str(t.date.max())}
        acc = r1 >= 0.99 and r2 >= 0.99
        man[s]["accepted"] = acc
        ok &= acc
        if acc:
            p = KF15 / f"{s}_USDT-1m.feather"
            t.to_feather(p)
            man[s]["sha256"] = hashlib.sha256(p.read_bytes()).hexdigest()
        print(s, json.dumps(man[s]))
    OUT.mkdir(exist_ok=True)
    (OUT / "data_1m.json").write_text(json.dumps({"accepted": bool(ok), "pairs": man}, indent=1) + "\n")
    if not ok:
        print("REFUSED: 1m data not accepted")
        return 1
    for kind, src in (("taker", "config_wf_krk_1m.json"), ("maker", "config_wf_krk_mk_1m.json")):
        txt = (STRAT / "config" / src).read_text()
        assert txt.count('"datadir": "user_data/data/kraken_priced"') == 1, src
        (ROOT / CFG[kind]).write_text(f"// 082 amendment 5 (research/kraken_hold/f15h.py): {src} with datadir -> kraken_f15\n"
                                      + txt.replace('"datadir": "user_data/data/kraken_priced"', '"datadir": "user_data/data/kraken_f15"'))
    print("data accepted; configs written")
    return 0


def flags() -> int:
    """A1 flags and BEAR sets on kraken_f15 closes; must equal the kraken_priced ones up to 2026-09-30"""
    from research.kraken_crash import crash as C

    old = json.loads((C.HERE / "flags_A1.json").read_text())
    C.KRK = KF15
    f = C.flag_series(C.DEFS["A1"])
    f = f[f.index >= "2022-01-01"]
    on = [t.strftime("%Y-%m-%dT%H:%M") for t in f[f].index]
    cut = "2026-09-30T23:45"
    same = [x for x in on if x <= cut] == [x for x in old["flagged"] if x <= cut]
    doc = {**{k: v for k, v in old.items() if k not in ("flagged", "share_of_bars")}, "source": "kraken_f15", "flagged": on}
    FLAGS_F15.write_text(json.dumps(doc) + "\n")
    import _crash_hold as CH

    CH._BEAR.clear()
    base = {k: set(v) for k, v in CH.bear_sets().items()}
    CH._BEAR.clear()
    CH.BTC = KF15 / "BTC_USDT-15m.feather"
    new = CH.bear_sets()
    lim_d, lim_t = pd.Timestamp("2026-09-30").date(), pd.Timestamp("2026-09-30 23:45", tz="UTC")
    bear_same = ({d for d in new["sma200"] if d <= lim_d} == {d for d in base["sma200"] if d <= lim_d}
                 and {t for t in new["dd30"] if t <= lim_t} == {t for t in base["dd30"] if t <= lim_t})
    days = pd.date_range("2026-09-07", "2026-12-06").date
    r = {"flags_equal_to_2026_09_30": same, "bear_equal_to_2026_09_30": bear_same,
         "f15_flagged_bars": sum(1 for x in on if "2026-09-07" <= x < "2026-12-07"),
         "f15_sma200_bear_day_share": round(float(np.mean([d in new["sma200"] for d in days])), 3)}
    print(json.dumps(r))
    OUT.mkdir(exist_ok=True)
    (OUT / "flags.json").write_text(json.dumps(r, indent=1) + "\n")
    return 0 if same and bear_same else 1


# ---- classes, plans, keys -----------------------------------------------------------------------------------------
def _class(name: str, maker: bool, hold: bool, scale: float | None) -> None:
    mix, parents, body = [], [], []
    if scale is not None:
        mix.append("from _bear_size import BearSizeMixin  # noqa: E402")
        parents.append("BearSizeMixin")
        body += ['BS_BEAR = "sma200"', f"BS_SCALE = {scale}"]
    if hold:
        mix.append("from _crash_hold import CrashHoldMixin  # noqa: E402")
        parents.append("CrashHoldMixin")
        body.append("CH_ON = True")
    if maker:
        mix.append("from _mk_exec import MakerMixin  # noqa: E402")
        parents.append("MakerMixin")
        body += ["MK_ENTRY = True", "MK_FALLBACK = True"]
    if len(parents) > 1:
        body += ["MODEL_KEY_IGNORED = " + " + ".join(f"{p}.MODEL_KEY_IGNORED" for p in parents),
                 "MODEL_KEY_METHODS_IGNORED = " + " + ".join(f"{p}.MODEL_KEY_METHODS_IGNORED" for p in parents)]
    (O.NNNC / f"{name}.py").write_text(
        "# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301\n# type: ignore\n"
        f'"""{name}: 082 amendment 5, f15 at 1-minute detail (research/kraken_hold/f15h.py; GENERATED)."""\n'
        "import sys\nfrom pathlib import Path\n\nsys.path.append(str(Path(__file__).parent))\n\n"
        + "\n".join(mix) + f"\nfrom {BASE} import {BASE}  # noqa: E402\n\n\n"
        f"class {name}({', '.join(parents + [BASE])}):\n    " + "\n    ".join(body) + "\n")
    d = json.loads((O.NNNC / f"{BASE}.json").read_text())
    d["strategy_name"] = name
    (O.NNNC / f"{name}.json").write_text(json.dumps(d, indent=4) + "\n")


def build() -> int:
    for lab, (cls, maker, hold, scale) in LAB.items():
        if cls != BASE:
            _class(cls, maker, hold, scale)
        for s in (1, 2):
            src = f"f15_g03_{s}"
            r = BOOKS[f"{lab}_f15m_s{s}"][0]
            F._derive(r, src, cls, CFG["maker" if maker else "taker"], f"082 amendment 5: {lab} at 1-minute detail, seed {s}",
                      F._plan(src)["thresholds"]["f15"])     # f15's own picked threshold for this seed
    print("built")
    return 0


def keys() -> int:
    bad = [(b, F._key(r, s), F.expected_key(f"g03_s{s}")) for b, (r, s) in BOOKS.items() if F._key(r, s) != F.expected_key(f"g03_s{s}")]
    print("model keys differing from f15 g03's:", bad or "none")
    return 1 if bad else 0


# ---- readout ------------------------------------------------------------------------------------------------------
from research.kraken_maker import m1 as M1  # noqa: E402
from research.kraken_maker import mk  # noqa: E402

mk.BOOKS.update(BOOKS)


def _log_bad(book: str, maker: bool) -> list:
    r, s = BOOKS[book]
    bad = []
    for f in O.GC._tags(r, s)["folds"]:
        log = Path(f"/tmp/wf_arm_{f['arm_tag']}.log")
        txt = log.read_text(errors="ignore") if log.exists() else ""
        if f"Using config: {CFG['maker' if maker else 'taker']} ..." not in txt or f"saved_data/models/{F.expected_key(f'g03_s{s}')}/" not in txt:
            bad.append(f["fold_id"])
    return bad


def _held(book: str, t: pd.DataFrame) -> pd.Series:
    """opt1._held reads folds f00-f14 only; f15's hold log is <class>_f15[_s2].jsonl"""
    r, s = BOOKS[book]
    f = HO.SIDECAR / (f"{LAB[book.split('_')[0]][0]}_f15" + ("" if s == 1 else "_s2") + ".jsonl")
    k = set()
    if f.is_file():
        k = {(d["pair"], d["open"]) for d in map(json.loads, filter(str.strip, f.read_text().splitlines()))
             if d.get("event") == "hold"}
    return pd.Series([(p, o.isoformat()) in k for p, o in zip(t.pair, t.open_date)], index=t.index)


def _bs(book: str) -> dict:
    r, s = BOOKS[book]
    f = HO.SIDECAR / (f"{LAB[book.split('_')[0]][0]}_f15" + ("" if s == 1 else "_s2") + "_bs.jsonl")
    out = {}
    if f.is_file():
        for d in map(json.loads, filter(str.strip, f.read_text().splitlines())):
            out[(d["pair"], d["time"])] = d
    return out


def check() -> int:
    import _crash_hold as CH
    import _crash_timing as CT

    assert CT.FLAGS == FLAGS_F15 and CH.BTC == KF15 / "BTC_USDT-15m.feather", (CT.FLAGS, CH.BTC)
    out = {"books": {}, "data_1m_accepted": json.loads((OUT / "data_1m.json").read_text())["accepted"],
           "flags": json.loads((OUT / "flags.json").read_text())}
    ok_all = out["data_1m_accepted"] and out["flags"]["flags_equal_to_2026_09_30"] and out["flags"]["bear_equal_to_2026_09_30"]
    for b in BOOKS:
        lab, s = b.split("_")[0], int(b[-1])
        cls, maker, hold, scale = LAB[lab]
        t = M1.trades(b)
        held, crash = _held(b, t), HO._crash(t)
        want = crash if hold else pd.Series(False, index=t.index)
        r = {"trades": int(len(t)), "crash_entries": int(crash.sum()), "held": int(held.sum()),
             "held_not_wanted": int((held & ~want).sum()), "wanted_not_held": int((want & ~held).sum()),
             "held_cut_after_grace": int(((t.exit_reason == "trailing_stop_loss") & held).sum()),
             "folds_bad_log": _log_bad(b, maker)}
        ok = len(t) > 0 and not (r["held_not_wanted"] or r["wanted_not_held"] or r["held_cut_after_grace"] or r["folds_bad_log"])
        if maker:
            ref = M1.trades(f"E2_1m_s{s}").entry_first_bar.mean()
            r["maker_fill_share"] = round(float(t.entry_first_bar.mean()), 4)
            r["maker_fill_ratio_vs_E2_1m"] = round(float(t.entry_first_bar.mean() / ref), 3)
            ok &= 0.5 <= r["maker_fill_ratio_vs_E2_1m"] <= 1.5
        if scale is not None:
            lg = _bs(b)
            rec = [lg.get((p, o.isoformat())) for p, o in zip(t.pair, t.open_date)]
            r["bear_entries"] = int(sum(bool(x and x["bear"]) for x in rec))
            r["log_scale_mismatch"] = int(sum(1 for x in lg.values() if abs(
                x["out"] - (max(round(x["in"] * scale, 2), x["min"]) if x["bear"] else x["in"])) > 0.011))
            r["trades_unmatched_or_stake_mismatch"] = int(sum(1 for x, st in zip(rec, t.stake_amount)
                                                              if x is None or abs(st - x["out"]) > 0.02 * x["out"] + 0.01))
            ok &= not (r["log_scale_mismatch"] or r["trades_unmatched_or_stake_mismatch"])
        r["pass"] = bool(ok)
        ok_all &= ok
        out["books"][b] = r
        print(b, json.dumps(r))
    out["pass"] = bool(ok_all)
    print("instrument", "PASS" if out["pass"] else "FAIL")
    (OUT / "instrument.json").write_text(json.dumps(out, indent=1) + "\n")
    return 0 if out["pass"] else 1


def _book(b: str) -> tuple[dict, pd.Series]:
    t = M1.trades(b)
    w = O.net("E2y22m_s1" if LAB[b.split("_")[0]][1] else "g03_1m_s1", t)    # maker or taker book (opt1.net keys on label)
    tot = 100 * float(w.net.sum()) / F.WALLET
    eq = pd.concat([pd.Series([F.WALLET]), (w.sort_values("close_date").net.cumsum() + F.WALLET).reset_index(drop=True)])
    dd = float(-100 * (eq / eq.cummax() - 1).min())
    return ({"pct_per_year": round(tot / F.YEARS, 2), "total_pct": round(tot, 2), "max_dd": round(dd, 2), "trades": int(len(t))},
            F._daily(w, "net"))


def verdict() -> int:
    if not json.loads((OUT / "instrument.json").read_text())["pass"]:
        print("REFUSED: instrument failed -- INCONCLUSIVE, no P&L read")
        return 1
    from research.cash_hurdle.cash import cash_pct

    res, daily = {}, {}
    for b in BOOKS:
        res[b], daily[b] = _book(b)
    mean = {l: round((res[f"{l}_f15m_s1"]["pct_per_year"] + res[f"{l}_f15m_s2"]["pct_per_year"]) / 2, 2) for l in LAB}
    holds = mean["HE2S25"] > mean["g03"] and all(res[f"HE2S25_f15m_s{s}"]["pct_per_year"] > res[f"g03_f15m_s{s}"]["pct_per_year"]
                                                for s in (1, 2))
    rng = np.random.default_rng(5)
    boot = {}
    for s in (1, 2):
        x = (daily[f"HE2S25_f15m_s{s}"] - daily[f"g03_f15m_s{s}"]).to_numpy(float)
        m = [x[rng.integers(0, len(x), len(x))].sum() for _ in range(2000)]
        boot[s] = [round(100 * float(np.quantile(m, q)) / F.WALLET / F.YEARS, 2) for q in (0.05, 0.95)]
    cash = cash_pct(F.F15["test_start"], F.F15["test_end"])
    doc = {"basis": "f15 (2026-09-07..12-06), 1-minute detail on kraken_f15, opt1.net, %/yr = fold total x 365.25/90 at a fixed 10k wallet",
           "books": res, "seed_mean_pct_per_year": mean, "HOLDS": bool(holds),
           "HE2S25_minus_g03_90pct_interval_pct_per_year": boot,
           "pairwise_seed_mean": {f"{a}-{c}": round(mean[a] - mean[c], 2) for a, c in
                                  (("E2", "g03"), ("HE2", "E2"), ("HE2", "g03"), ("HE2S25", "HE2"), ("HE2S25", "g03"))},
           "cash_pct_per_year": round(cash, 2), "excess_over_cash_seed_mean": {l: round(v - cash, 2) for l, v in mean.items()},
           "sma200_bear_day_share": json.loads((OUT / "flags.json").read_text())["f15_sma200_bear_day_share"]}
    (OUT / "verdict.json").write_text(json.dumps(doc, indent=1) + "\n")
    print(json.dumps(doc, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit({"data": data, "flags": flags, "build": build, "keys": keys, "check": check, "verdict": verdict}[sys.argv[1]]())
