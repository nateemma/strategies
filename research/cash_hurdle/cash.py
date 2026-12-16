"""077 cash-hurdle goals (specs/077-cash-hurdle-goals): the cash benchmark and the floor.

FLOOR: a book beats cash (US 3-month T-bill, FRED DTB3) of the same days by >= MARGIN points per year, in each half.
Cash %/yr of a period = the mean daily rate over its calendar days (blanks and weekends carry the last rate forward),
the same simple-annual kind of number as the books' %/yr (profit / 10,000 / years).

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.cash_hurdle.cash manifest|halves|restate
"""
from __future__ import annotations

import hashlib
import json
import sys
from functools import lru_cache
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
STRAT = HERE.parents[1]
RAW = HERE / "dtb3_raw.csv"
MANIFEST = HERE / "dtb3.json"
OUT = HERE / "out"
PLAN = STRAT / "evaluation" / "folds" / "plan_kn_cs_aro_g03.json"
SOURCE = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DTB3&cosd=2021-01-01"
FETCHED = "2026-12-16"
RATES_NOTE = f"FRED DTB3 (3-month T-bill, discount basis) fetched {FETCHED}"
MARGIN = 3.0
EARLY = [f"f{i:02d}" for i in range(8)]
LATE = [f"f{i:02d}" for i in range(8, 15)]


class CoverageError(ValueError):
    """the period is not covered by the stored rates (FR-009): extend the rates, never assume one"""


@lru_cache(maxsize=1)
def rates() -> pd.Series:
    d = pd.read_csv(RAW)
    s = pd.Series(pd.to_numeric(d.iloc[:, 1], errors="coerce").to_numpy(), index=pd.to_datetime(d.iloc[:, 0]))
    s = s.sort_index()
    idx = pd.date_range(s.index[0], s.index[-1], freq="D")
    return s.reindex(idx).ffill()


def cash_pct(start, end) -> float:
    """mean rate (percent / yr) over calendar days [start, end)"""
    r = rates()
    a, b = pd.Timestamp(start).tz_localize(None).normalize(), pd.Timestamp(end).tz_localize(None).normalize()
    if a < r.index[0] or b - pd.Timedelta(days=1) > r.index[-1]:
        raise CoverageError(f"cash rates cover {r.index[0].date()}..{r.index[-1].date()}, not {a.date()}..{b.date()}: "
                            "extend dtb3_raw.csv (re-fetch with permission) and re-run `manifest`")
    if b <= a:
        raise ValueError("empty period")
    return float(r.loc[a:b - pd.Timedelta(days=1)].mean())


def _folds() -> dict:
    return {f["fold_id"]: (f["test_start"], f["test_end"]) for f in json.loads(PLAN.read_text())["folds"]}


def half_periods() -> dict:
    f = _folds()
    return {"early": (f[EARLY[0]][0], f[EARLY[-1]][1]), "late": (f[LATE[0]][0], f[LATE[-1]][1])}


def fold_period(fold_id: str) -> tuple:
    return _folds()[fold_id]


def add_floor(book_pct: dict, periods: dict | None = None, basis: str = "", provisional: str | None = None,
              trades: dict | None = None) -> dict:
    """book_pct: period -> %/yr; periods: period -> (start, end), default the halves. Returns the cash_floor block."""
    periods = periods or half_periods()
    halves = {}
    for h, (a, b) in periods.items():
        c = cash_pct(a, b)
        x = float(book_pct[h])
        n = None if trades is None else int(trades.get(h, 0))
        halves[h] = {"book_pct": round(x, 2), "cash_pct": round(c, 2), "excess_pts": round(x - c, 2),
                     "met": bool(x - c >= MARGIN - 1e-9 and (n is None or n > 0)), **({"trades": n} if n is not None else {})}
    return {"margin_pts": MARGIN, "basis": basis, "halves": halves, "met": all(v["met"] for v in halves.values()),
            "provisional": provisional, "rates": RATES_NOTE}


def manifest() -> int:
    d = pd.read_csv(RAW)
    v = pd.to_numeric(d.iloc[:, 1], errors="coerce")
    m = {"source": SOURCE, "series": "DTB3 (3-Month Treasury Bill Secondary Market Rate, Discount Basis, percent, daily)",
         "fetched": FETCHED, "first": str(d.iloc[0, 0]), "last": str(d.iloc[-1, 0]), "rows": int(len(d)),
         "blank": int(v.isna().sum()), "sha256": hashlib.sha256(RAW.read_bytes()).hexdigest()}
    MANIFEST.write_text(json.dumps(m, indent=1) + "\n")
    print(json.dumps(m, indent=1))
    return 0


def halves() -> int:
    p = {**half_periods(), "f15": ("2026-09-07", "2026-12-06")}
    for k, (a, b) in p.items():
        print(f"{k:6s} {a} .. {b}  cash {cash_pct(a, b):.2f} %/yr")
    return 0


# ---- restatement (US2) -------------------------------------------------------------------------------------------
BUS_PROV = "binance.us backtest costs (0.10 % a side); live US costs not yet in (cost gate)"


def _bus_pct(rid: str, seed: int) -> tuple[dict, dict]:
    """%/yr per half at the 10,000 USD wallet from the committed arm records; seed-2 runs keep the plan's arm tags and
    store their records with an _s2 suffix (run_folds --seed 2)"""
    from evaluation.pool import pool
    from research.venue_kraken.tiers import YEARS

    plan = json.loads((STRAT / "evaluation" / "folds" / f"plan_{rid}.json").read_text())
    if seed != 1:
        for f in plan["folds"]:
            f["arm_tag"] = f"{f['arm_tag']}_s{seed}"
    p = pool(plan)
    if p["folds_missing"]:
        raise SystemExit(f"REFUSED: {rid} seed {seed} missing {p['folds_missing']}")
    t = pd.DataFrame(p["trades"])
    era = t.fold_id.isin(EARLY).map({True: "early", False: "late"})
    pct = {e: 100 * float(t[era == e].profit_abs.astype(float).sum()) / 10000 / YEARS[e] for e in ("early", "late")}
    n = {e: int((era == e).sum()) for e in ("early", "late")}
    return pct, n


def restate() -> int:
    m1 = json.loads((STRAT / "research/kraken_maker/out/verdict_m1.json").read_text())
    p2 = json.loads((STRAT / "research/kraken_maker/out/verdict_part2.json").read_text())["books_pct_per_year"]
    rows = []
    for name, key, key15 in (("g03", "g03_1m", "g03"), ("E2 maker", "E2_1m", "E2")):
        per = []
        for s in (1, 2):
            b = m1["books_pct_per_year_1m"][f"{key}_s{s}"]
            pct = {e: b[e] for e in ("early", "late")}
            per.append(pct)
            rows.append({"candidate": name, "venue": "Kraken", "seed": s, "source": "research/kraken_maker/out/verdict_m1.json",
                         "trades": b["trades"], "pct_15m": {e: p2[f"{key15}_s{s}"][e] for e in ("early", "late")},
                         "cash_floor": add_floor(pct, basis="Kraken fee tiers, 1-minute simulation, 10,000 USD wallet")})
        mean = {e: (per[0][e] + per[1][e]) / 2 for e in ("early", "late")}
        rows.append({"candidate": name, "venue": "Kraken", "seed": "mean", "source": "seed mean of the rows above",
                     "cash_floor": add_floor(mean, basis="Kraken fee tiers, 1-minute simulation, 10,000 USD wallet")})
    for name, rids in (("all3k", ("cs_aro_all3k", "cs_aro_all3k_r2")), ("cs_aro", ("cs_aro", "cs_aro_r2")),
                       ("w_free (no model)", ("w_free",))):
        per = []
        for s, rid in enumerate(rids, 1):
            pct, n = _bus_pct(rid, s)
            per.append(pct)
            rows.append({"candidate": name, "venue": "binance.us", "seed": s if len(rids) > 1 else "-",
                         "source": f"regime/arms records of plan {rid}, seed {s} (evaluation/folds/results_{rid}_seed{s}.json)", "trades": sum(n.values()),
                         "cash_floor": add_floor(pct, basis="binance.us backtest, 10,000 USD wallet", provisional=BUS_PROV, trades=n)})
        if len(per) > 1:
            mean = {e: (per[0][e] + per[1][e]) / 2 for e in ("early", "late")}
            rows.append({"candidate": name, "venue": "binance.us", "seed": "mean", "source": "seed mean of the rows above",
                         "cash_floor": add_floor(mean, basis="binance.us backtest, 10,000 USD wallet", provisional=BUS_PROV)})
    # f15 blind fold: information only (its rules were fixed before 077; whether a single blind fold must meet the
    # floor is decided when f16 is pre-registered)
    f15 = json.loads((STRAT / "research/forward_f15/out/verdict.json").read_text())
    per15 = {"f15": ("2026-09-07", "2026-12-06")}
    info = []
    for s in (1, 2):
        info.append({"candidate": "g03", "venue": "Kraken", "seed": s, "source": "research/forward_f15/out/verdict.json",
                     "cash_floor": add_floor({"f15": f15["kraken_pct_per_year"][f"g03_s{s}"]["taker"]}, per15,
                                             basis="Kraken fee tiers (taker), 15-minute candles, one 90-day fold")})
    for k, name in (("all3k_s1", "all3k"), ("all3k_s2", "all3k"), ("cs_aro_s1", "cs_aro"), ("cs_aro_s2", "cs_aro"),
                    ("w_free", "w_free (no model)")):
        b = f15["binanceus"][k]
        info.append({"candidate": name, "venue": "binance.us", "seed": k[-1] if k[-2] == "s" else "-",
                     "source": "research/forward_f15/out/verdict.json", "trades": b["trades"],
                     "cash_floor": add_floor({"f15": b["pct_per_year"]}, per15, basis="binance.us backtest, one 90-day fold",
                                             provisional=BUS_PROV)})
    hp = half_periods()
    doc = {"what": "077: current candidates vs the cash floor (excess over the 3-month T-bill rate of the same days >= "
                   f"{MARGIN} points per year, in each half)", "rates": RATES_NOTE,
           "cash_pct": {h: round(cash_pct(*hp[h]), 2) for h in hp}, "periods": hp, "rows": rows,
           "f15_information_only": {"cash_pct": round(cash_pct(*per15["f15"]), 2), "rows": info}}
    OUT.mkdir(exist_ok=True)
    (OUT / "restatement.json").write_text(json.dumps(doc, indent=1) + "\n")
    print(f"cash %/yr: early {doc['cash_pct']['early']}, late {doc['cash_pct']['late']}  (floor = cash + {MARGIN})")
    print(f"{'candidate':18s} {'venue':10s} {'seed':5s} {'early':>7s} {'exc':>6s} {'late':>7s} {'exc':>6s}  floor")
    for r in rows:
        h = r["cash_floor"]["halves"]
        print(f"{r['candidate']:18s} {r['venue']:10s} {str(r['seed']):5s} {h['early']['book_pct']:7.2f} {h['early']['excess_pts']:6.2f} "
              f"{h['late']['book_pct']:7.2f} {h['late']['excess_pts']:6.2f}  {'MET' if r['cash_floor']['met'] else 'NOT MET'}"
              + ("  (provisional)" if r["cash_floor"]["provisional"] else ""))
    print(f"f15 blind fold (information only), cash {doc['f15_information_only']['cash_pct']} %/yr:")
    for r in info:
        h = r["cash_floor"]["halves"]["f15"]
        print(f"  {r['candidate']:18s} {r['venue']:10s} {str(r['seed']):3s} {h['book_pct']:7.2f}  excess {h['excess_pts']:7.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit({"manifest": manifest, "halves": halves, "restate": restate}[sys.argv[1]]())
