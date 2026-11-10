"""048 R5: instrument checks i-v -> instrument.json (no forward P&L difference is read). Exit 1 on failure."""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from research.burst_forward import common as C


def data_audit() -> dict:
    """(v) no gap > 1 h in the window on any traded pair or BTC; no candle before the window differs from the
    037 cache (over the cache's last 120 days, where the forward warm-up lives)."""
    from research.indicator_screen import harvest as H

    gaps, changed = {}, {}
    lo, hi = pd.Timestamp(C.TEST_START, tz="UTC"), pd.Timestamp(C.TEST_END, tz="UTC")
    for p in C.PAIRS + ("BTC",):
        d = pd.read_feather(C.DATA / f"{p}_USDT-15m.feather")
        d["date"] = pd.to_datetime(d["date"], utc=True)
        w = d[(d["date"] >= lo - pd.Timedelta(days=2)) & (d["date"] <= hi)]
        g = w["date"].diff().max()
        gaps[p] = str(g)
        c = H.read_cache(f"{p}/USDT", ["close", "volume"])
        c["date"] = pd.to_datetime(c["date"], utc=True)
        c = c[c["date"] >= c["date"].max() - pd.Timedelta(days=120)]
        mm = c.merge(d[["date", "close", "volume"]], on="date", suffixes=("_c", "_d"))
        changed[p] = int((~np.isclose(mm.close_c, mm.close_d) | ~np.isclose(mm.volume_c, mm.volume_d)).sum())
    ok = all(pd.Timedelta(v) <= pd.Timedelta(hours=1) for v in gaps.values()) and not any(changed.values())
    return {"max_gap_in_window": gaps, "changed_vs_cache": changed, "ok": bool(ok)}


def run() -> dict:
    from research.burst_forward.dymi import burst_flags
    from research.burst_sizer.instrument import check_entries, check_liveness_realised, trades

    out = {"v_data": data_audit()}
    n, w = trades("fwd_neutral_b150w"), trades("fwd_width_b150w")
    rn, rw = (json.loads(C.record_paths(r)[0].read_text()) for r in ("fwd_neutral_b150w", "fwd_width_b150w"))
    same = rn["trades_hash"] == rw["trades_hash"] and abs(n.profit_abs.sum() - w.profit_abs.sum()) < 1e-6
    out["i_neutral"] = {"hash": [rn["trades_hash"], rw["trades_hash"]], "n": [len(n), len(w)], "ok": bool(same)}
    s, pl = trades("fwd_sizer_b150w"), trades("fwd_placebo_b150w")
    lv = check_liveness_realised(s, w, min_burst=1, min_dose=0.0)
    out["ii_liveness"] = {k: lv[k] for k in ("burst_mult", "calm_mult", "dose", "untagged")}
    out["ii_liveness"]["ok"] = bool(lv["burst_mult"] > lv["calm_mult"] and lv["untagged"] == 0)
    tag = s["enter_tag"].astype(str).str.endswith(":burst").to_numpy()
    flag = burst_flags(s)
    out["iii_flag"] = {"n": len(s), "agreement": round(float((tag == flag).mean()), 6), "n_burst": int(tag.sum()),
                       "ok": bool((tag == flag).mean() >= 0.99)}
    out["iv_entries"] = {"sizer": check_entries(s, w), "placebo": check_entries(pl, w)}
    out["iv_entries"]["ok"] = out["iv_entries"]["sizer"]["ok"] and out["iv_entries"]["placebo"]["ok"]
    out["ok"] = all(v["ok"] for v in out.values() if isinstance(v, dict))
    return out


def main() -> int:
    bad = C.refusals(C.ORDER)
    missing = [str(q) for r in C.ORDER for q in C.record_paths(r) if not q.is_file()]
    if bad or missing:
        print("REFUSED:\n  " + "\n  ".join(bad + [f"missing {m}" for m in missing]))
        return 2
    out = run()
    C.write_json(C.INSTRUMENT, out)
    print({k: (v.get("ok") if isinstance(v, dict) else v) for k, v in out.items()})
    return 0 if out["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
