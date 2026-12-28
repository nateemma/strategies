"""116 can 115's cheap check see the long edge we know exists? (research/long_check/preregistration.json)

    PYTHONPATH=.:evaluation:NNNC:utils ../../.venv/bin/python -m research.long_check.lc check|verdict
"""
from __future__ import annotations

import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from research.exit_coupling import paths as P
from research.short_model import sm
from research.short_side import ss

OUT = Path(__file__).resolve().parent / "out"
H, ERAS = sm.H, sm.SETS["RALLY"]
sm.SETS.update(DIP=ERAS, WIDE=ERAS)
NEVER = pd.Timestamp("2100-01-01")


@lru_cache(maxsize=None)
def longs(name: str) -> pd.DataFrame:
    params, roi = ss.exit_params(ss.TAKER)
    rows = []
    for s in ss.SYMS:
        t = ss.perp(s)
        b, _, dates, _ = t
        end = len(dates) - 2
        sig = np.flatnonzero(ss.signals(t, ss.WIDTH, "long"))
        if name == "DIP":
            at = sig[np.diff(sig, prepend=-99) > 1]
        else:
            at = np.flatnonzero(ss.signals(t, ss.WIDTH, "long", True))
            c = pd.DatetimeIndex(dates[at]) + ss.BAR
            at = at[(c.minute == 0) & (c.hour % 4 == 0)]
        at = at[(at > 3000) & (at + 1 < end)]
        sup = frozenset((sig + 1).tolist())                        # no ROI exit while the entry signal is on, as the book
        E = [P.replay(b, int(i) + 1, float(b.open[i + 1]), params, roi=roi, roi_suppressed=sup, end=end) for i in at]
        d = pd.DataFrame({"pair": s, "open_date": dates[at + 1], "close_date": [dates[e.idx] for e in E], "open_rate": b.open[at + 1],
                          "close_rate": [e.price for e in E], "stake": 1.0})
        rows.append(sm.facts(s, at).assign(y=ss.price(d, "long").net3.to_numpy(), coin=s, t=dates[at + 1], end=pd.DatetimeIndex(d.close_date) + ss.BAR))
    x = pd.concat(rows, ignore_index=True).sort_values(["t", "coin"], ignore_index=True)
    return _era(x)


def _era(x: pd.DataFrame) -> pd.DataFrame:
    x["era"] = ""
    for e, (a, z) in sm.CUT.items():
        x.loc[(x.t >= a) & (x.t < z), "era"] = e
    return x


def check() -> int:
    v = json.loads((sm.OUT / "verdict.json").read_text())["sets"]["RALLY"]["eras"]
    out: dict = {"115_instrument": json.loads((sm.OUT / "instrument.json").read_text())["pass"],
                 "115_rally_reproduced": json.loads(json.dumps(sm.judge("RALLY", sm.score("RALLY", sm.table("RALLY"))))) == v, "sets": {}}
    d = longs("DIP")
    book = ss.book("long")
    j = book.assign(y_book=book.net3 / book.stake).merge(d, left_on=["pair", "open_date"], right_on=["coin", "t"])
    j = j[j.close_date + ss.BAR < pd.Timestamp("2026-11-30")]
    j = j[j.reason != "force_exit"]                                # closed by a fold's end, not by a rule
    params, roi = ss.exit_params(ss.TAKER)
    cut, match = {f["id"]: f["cut"] for f in ss.folds()}, []
    for r in j.itertuples():                                       # with the book's own entry signal, which holds back the ROI exit
        b, _, dates, _ = t = ss.perp(r.pair)
        i = int(np.searchsorted(dates, np.datetime64(r.open_date)))
        sup = frozenset((np.flatnonzero(ss.signals(t, cut[r.fold], "long")) + 1).tolist())
        match.append(dates[P.replay(b, i, float(b.open[i]), params, roi=roi, roi_suppressed=sup, end=len(dates) - 2).idx] == np.datetime64(r.close_date))
    here = j.close_date + ss.BAR == j.end
    out["engine"] = {"book_trades": len(book), "on_a_dip_bar": len(j), "same_exit_share": round(float(np.mean(match)), 4),
                     "same_exit_share_with_the_wider_signal": round(float(here.mean()), 4),
                     "largest_return_difference": float((j.y_book - j.y)[here].abs().max())}
    ok = len(j) > 200 and out["engine"]["same_exit_share"] >= .99 and out["engine"]["largest_return_difference"] < 1e-9
    for name in ("DIP", "WIDE"):
        x = longs(name)
        miss = x[sm._cols(x)].isna().mean()
        r = {"rows": x.groupby("era").size().to_dict(), "facts": len(sm._cols(x)), "worst_missing_fact_pct": [str(miss.idxmax()), round(100 * float(miss.max()), 1)],
             "missing_outcomes": int(x.y.isna().sum()), "in_order": bool(x.t.is_monotonic_increasing)}
        for key, edge in (("planted_1pct", .01), ("nothing_planted", 0.0)):
            g = sm.judge(name, sm.score(name, sm._fake(x, edge)))
            r[key] = {e: {a: g[e][a] for a in ("rank_corr", "random_beaten_pct", "picked_share")} for e in g}
        r["ok"] = bool(r["missing_outcomes"] == 0 and r["in_order"] and all(r["planted_1pct"][e]["random_beaten_pct"] >= 90 for e in H)
                       and all(abs(r["nothing_planted"][e]["rank_corr"]) < .05 for e in H))
        ok &= r["ok"]
        out["sets"][name] = r
    out["pass"] = bool(ok and out["115_instrument"] and out["115_rally_reproduced"])
    (OUT / "instrument.json").write_text(json.dumps(out, indent=1, default=str) + "\n")
    print(json.dumps(out, indent=1, default=str))
    return 0 if out["pass"] else 1


def _gap(y: np.ndarray, k: np.ndarray, week: np.ndarray) -> list:
    """mean return of chosen minus the rest, %, with a 90 % range from resampled weeks"""
    g = lambda i: 100 * (y[i][k[i]].mean() - y[i][~k[i]].mean())  # noqa: E731
    W = [np.flatnonzero(week == w) for w in np.unique(week)]
    rng = np.random.default_rng(116)
    b = [g(np.concatenate([W[i] for i in rng.integers(0, len(W), len(W))])) for _ in range(1000)]
    return [round(float(v), 3) for v in (g(np.arange(len(y))), *np.nanquantile(b, [.05, .95]))]


def neural() -> dict:
    """the recorded long trades, split by the neural model's own tag and by the small models"""
    T = pd.concat([ss.RO.M1.trades(f"gl_cs_aro_{p}_1") for p in ("y22", "wf")], ignore_index=True)
    T["t"] = pd.to_datetime(T.open_date, utc=True).dt.tz_localize(None).dt.floor("15min").astype("datetime64[ns]")
    rows = []
    for p, g in T.groupby("pair"):
        s = p.split("/")[0]
        at = np.searchsorted(ss.perp(s)[2], g.t.to_numpy()) - 1
        rows.append(sm.facts(s, at).assign(y=(g.profit_abs.astype(float) / g.stake_amount.astype(float)).to_numpy(), coin=s, t=g.t.to_numpy(), end=NEVER,
                                           nn=g.enter_tag.str.endswith(":agree").to_numpy()))
    R = _era(pd.concat(rows, ignore_index=True))
    tag = R[["coin", "t", "nn"]]
    assert not tag.duplicated(["coin", "t"]).any()
    x = pd.concat([longs("DIP"), R.drop(columns="nn")], ignore_index=True)      # end=NEVER: these rows are scored, never learned from
    z = sm.score("DIP", x)
    z = z[z.end == NEVER].merge(tag, on=["coin", "t"], validate="1:1")
    assert len(z) == len(R)
    res = {}
    q = z.t.dt.to_period("Q")
    z["small"] = z.groupby(q).score.rank(ascending=False, method="first") <= z.groupby(q).nn.transform("sum")
    for e in ("y22", *H):
        g = z[z.era == e]
        w = g.t.dt.to_period("W").astype(str).to_numpy()
        res[e] = {"trades": len(g), "chosen": int(g.nn.sum()), "mean_pct": round(100 * float(g.y.mean()), 3), "neural_gap": _gap(g.y.to_numpy(), g.nn.to_numpy(), w),
                  "small_gap": _gap(g.y.to_numpy(), g.small.to_numpy(), w), "width_gap": _gap(g.y.to_numpy(), (g.width.rank(ascending=False) <= g.nn.sum()).to_numpy(), w),
                  "both_choose_share": round(float((g.nn & g.small).sum() / g.nn.sum()), 3), "share_chosen": round(float(g.nn.mean()), 3)}
    return res


def verdict() -> int:
    if not json.loads((OUT / "instrument.json").read_text())["pass"]:
        print("REFUSED: instrument failed -- no result read")
        return 1
    res: dict = {"basis": "mean % per long after costs (taker 0.05 % and 3 bp per side, funding), Binance USD-M", "sets": {}}
    for name in ("DIP", "WIDE"):
        z = sm.score(name, longs(name))
        j = sm.judge(name, z)
        seen = all(j[e]["random_beaten_pct"] >= 90 and j[e]["rank_corr"] > 0 for e in H)
        res["sets"][name] = {"seen": seen, "eras": j, "single_facts_rank_corr": {f: {e: round(sm._rank(z[z.era == e], f), 3) for e in ERAS} for f in sm._cols(z) if f not in ("score", "pick", "q")}}
        if name == "WIDE":
            res["dip_rule_on_WIDE"] = sm.judge(name, z.assign(pick=z.guard < ss.GUARD, score=-z.guard))
    rule = all(res["dip_rule_on_WIDE"][e]["random_beaten_pct"] >= 90 for e in H)
    res["verdict"] = "CHECK_WORKS" if any(r["seen"] for r in res["sets"].values()) else "CHECK_BLIND" if rule else "UNCLEAR"
    res["simple_against_neural"] = neural()
    (OUT / "verdict.json").write_text(json.dumps(res, indent=1, default=str) + "\n")
    print(json.dumps(res, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit({"check": check, "verdict": verdict}[sys.argv[1]]())
