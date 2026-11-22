"""073 story 2 reading (preregistration_books.json): reference books on Kraken candles (krk_<book>) vs the same-code,
same-device binance.us control (bus_<book>), Kraken costs offline; VOID and data-directory checks; parity vs stored.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.venue_kraken.books
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BOOKS = {"w_free_b150w": 2500, "cs_aro": 10000, "cs_aro_all3k": 10000}
KRK_DIR = "user_data/data/kraken_priced"


def _datadir_ok(tag: str, folds) -> bool:
    for f in folds:
        p = Path(f"/tmp/wf_arm_{tag}_{f}.log")
        if not p.exists() or f"Using data directory: {KRK_DIR}" not in p.read_text(errors="ignore"):
            return False
    return True


def book(b: str, wallet: int) -> dict:
    import research.venue_price.judge as vp
    from research.wfilter.judge import trades

    a, c = trades(f"krk_{b}"), trades(f"bus_{b}")
    key = ["fold_id", "pair", "open_date", "close_date", "profit_abs"]
    void = len(a) == len(c) and (a[key].astype(str).sort_values(key).to_numpy()
                                 == c[key].astype(str).sort_values(key).to_numpy()).all()
    doc = vp.read(a, c)
    for e, r in doc["halves"].items():
        for k in vp.FEES:
            r[f"arm_pct_per_year_{k}"] = round(100 * r[f"arm_net_{k}"] / wallet / vp.YEARS[e], 2)
        r["control_pct_per_year_0.10"] = round(100 * r["control_net_0.10"] / wallet / vp.YEARS[e], 2)
    h = doc["halves"]
    worth = ("WORTHWHILE_AT_BASE" if all(h[e]["arm_pct_per_year_kraken_base_0.40"] > 10 for e in h)
             else "WORTHWHILE_AT_TIER" if all(h[e]["arm_pct_per_year_kraken_tier_0.26"] > 10 for e in h) else "BELOW_BAR")
    datadir = _datadir_ok(f"krk_{b}", sorted(a.fold_id.unique()))
    doc |= {"wallet": wallet, "void": bool(void), "datadir_verified": datadir,
            "reading": "VOID" if void or not datadir else doc["reading"], "bar": "VOID" if void or not datadir else worth}
    try:
        s = trades(b)
        doc["parity_vs_stored"] = {"stored_trades": int(len(s)), "control_trades": int(len(c)),
                                   "stored_net_0.10": round(float(vp.net_at(s, "binanceus_0.10").sum()), 2),
                                   "control_net_0.10": round(float(vp.net_at(c, "binanceus_0.10").sum()), 2)}
    except Exception as e:                                   # noqa: BLE001 -- descriptive
        doc["parity_vs_stored"] = {"error": f"{type(e).__name__}: {e}"}
    return doc


def main(argv) -> int:
    out = {}
    for b, w in BOOKS.items():
        if argv and b not in argv:
            continue
        out[b] = d = book(b, w)
        print(b, d["reading"], d["bar"], "void" if d["void"] else "", "datadir ok" if d["datadir_verified"] else "DATADIR NOT VERIFIED")
        for e, r in d["halves"].items():
            print("  ", e, r["trades"], {k.replace("arm_pct_per_year_", ""): v for k, v in r.items() if "pct_per_year" in k})
        print("   parity", d["parity_vs_stored"])
    (HERE / "verdict_books.json").write_text(json.dumps(out, indent=1, default=str) + "\n")
    return 0


if __name__ == "__main__":
    sys.path[:0] = [str(HERE.parents[1]), str(HERE.parents[1] / "evaluation")]
    sys.exit(main(sys.argv[1:]))
