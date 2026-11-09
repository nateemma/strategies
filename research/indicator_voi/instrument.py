"""045 T008: instrument checks (a) and (b) -- the 037 cache agrees with 044's own record of band width.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.indicator_voi.instrument

(a) the bit log(bw[t+24]/bw[t]) > log k recomputed from the cache agrees with the 044 census sink's bit on
    >= 99% of matched census candidates;
(b1) 044's descriptive split (results/descriptive_split.json) is reproduced exactly from the census bit
     (the trade join); (b2) on trades matched to both, the cache-bit split equals the census-bit split
     within 2 trades and 1% net5 per half (amended before registration: 13 E0 trades sit on the cache's
     warm-up bars, meta:data_ok = 0, and are reported, not matched).
Checks (c) and (d) (controls) are run by stage1.
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from research.indicator_screen import harvest as H
from research.indicator_voi import common as C
from research.indicator_voi.extract import positions
from research.width_oracle import census as CE
from research.width_oracle import common as WC

SPLIT_044 = WC.RESULTS / "descriptive_split.json"


def cache_ratio(pair: str, t: pd.Series) -> np.ndarray:
    f = H.read_cache(pair, ["meta:data_ok", "base:bb_width"], C.CACHE)
    p0, p1 = positions(pd.DatetimeIndex(f["date"]), f["meta:data_ok"].to_numpy() > 0, t)
    bw = f["base:bb_width"].to_numpy(np.float64)
    r = np.full(len(t), np.nan)
    m = p0 >= 0
    with np.errstate(divide="ignore", invalid="ignore"):
        r[m] = np.log(bw[p1[m]] / bw[p0[m]])
    return r


def check_a(census: pd.DataFrame, lk: float) -> dict:
    parts = []
    for pair, g in census.groupby("pair"):
        parts.append(pd.DataFrame({"r": g["r"].to_numpy(), "rc": cache_ratio(pair, g["date"])}))
    d = pd.concat(parts)
    m = np.isfinite(d["r"]) & np.isfinite(d["rc"])
    agree = float(((d["r"][m] > lk) == (d["rc"][m] > lk)).mean())
    return {"n_census": int(len(d)), "n_matched": int(m.sum()), "bit_agreement": round(agree, 6),
            "value_close_1e-4": round(float(np.isclose(d["r"][m], d["rc"][m], atol=1e-4).mean()), 6),
            "ok": agree >= 0.99}


def _split(d: pd.DataFrame, col: str, lk: float) -> dict:
    return {name: {"n": int(len(x)), "net5": round(float(x["net5"].sum()), 1)}
            for name, x in (("bit1_width_holds", d[d[col] > lk]), ("bit0_width_collapses", d[d[col] <= lk]))}


def _close(x: dict, r: dict, n_tol: int, v_tol: float) -> bool:
    return abs(x["n"] - r["n"]) <= n_tol and abs(x["net5"] - r["net5"]) <= v_tol * abs(r["net5"]) + 0.05


def check_b(census: pd.DataFrame, lk: float) -> dict:
    """(b1) 044's published split reproduced from the census bit on census-matched trades (the join);
    (b2) on the trades matched to both census and cache, the cache-bit split equals the census-bit split
    within 2 trades and 1% net5 per half. Census-matched trades the cache cannot match (warm-up bars,
    meta:data_ok = 0) are listed."""
    from research.indicator_voi import trades as TR
    t = TR.load()
    s = census[["pair", "date", "r"]].assign(open_date=census["date"] + pd.Timedelta(minutes=15))
    t = t.merge(s[["pair", "open_date", "r"]], on=["pair", "open_date"], how="left")
    t = t[t["r"].notna()].copy()
    t["rc"] = np.nan
    for pair, g in t.groupby("pair"):
        t.loc[g.index, "rc"] = cache_ratio(pair, g["t"])
    ref = json.loads(SPLIT_044.read_text())["eras"]
    out, ok = {}, True
    for era in C.ERAS:
        d = t[t["era"] == era]
        b1 = _split(d, "r", lk)
        both = d[np.isfinite(d["rc"])]
        b2c, b2r = _split(both, "rc", lk), _split(both, "r", lk)
        e1 = all(_close(b1[k], ref[era][k], 0, 0.0) for k in b1)
        e2 = all(_close(b2c[k], b2r[k], 2, 0.01) for k in b2c)
        un = d[~np.isfinite(d["rc"])]
        out[era] = {"b1_census_split": b1, "b1_ref": {k: {"n": v["n"], "net5": v["net5"]} for k, v in ref[era].items()},
                    "b1_ok": bool(e1), "b2_cache_split": b2c, "b2_census_split_same_trades": b2r, "b2_ok": bool(e2),
                    "cache_unmatched": {"n": int(len(un)), "net5": round(float(un["net5"].sum()), 1),
                                        "pairs": un.groupby("pair").size().to_dict(),
                                        "first": str(un["t"].min()) if len(un) else None, "last": str(un["t"].max()) if len(un) else None}}
        ok &= e1 and e2
    return {"eras": out, "ok": bool(ok)}


def main() -> int:
    census, missing = CE.load("census")
    if missing:
        print(f"REFUSED: 044 census sinks missing {missing}")
        return 5
    lk = float(np.log(WC.k_value()))
    a, b = check_a(census, lk), check_b(census, lk)
    doc = json.loads(C.INSTRUMENT.read_text()) if C.INSTRUMENT.exists() else {}
    doc.update({"a_cache_equals_census": a, "b_split_reproduced": b})
    C.write_json(C.INSTRUMENT, doc)
    print(json.dumps(a), "\n", json.dumps(b, indent=1))
    print("INSTRUMENT (a,b)", "OK" if a["ok"] and b["ok"] else "FAILED")
    return 0 if a["ok"] and b["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
