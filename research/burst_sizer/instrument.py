"""046 T010: instrument checks i-v (preregistration.json "instrument") -> instrument.json.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.burst_sizer.instrument

Reads trades, tags and stakes only: no P&L is compared, except the neutral arm's byte identity (check i).
Exit 1 if any check fails (INSTRUMENT_FAILED), 2 if refused.
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from research.burst_sizer import common as C


def trades(run_id: str) -> pd.DataFrame:
    from evaluation.pool import pool

    p = pool(C.plan(run_id))
    df = pd.DataFrame(p["trades"])
    df.attrs["missing"] = p["folds_missing"]
    return df


def _key(df: pd.DataFrame) -> pd.Series:
    return df["pair"].astype(str) + "|" + pd.to_datetime(df["open_date"], utc=True).astype(str)


def check_neutral() -> dict:
    out, ok = {}, True
    paths = {f: (C.ARMS_DIR / f"{C.R('bs_neutral')}_{f}_{f.upper()}.json",
                 C.ARMS_DIR / f"{C.R('w_free')}_{f}_{f.upper()}.json") for f in ("f00", "f08")}
    missing = [a.name for a, _ in paths.values() if not a.is_file()]
    if missing:
        return {"ok": False, "missing": missing}
    ta, tb = trades(C.R("bs_neutral")), trades(C.R("w_free"))
    for f, (a, b) in paths.items():
        ra, rb = (json.loads(q.read_text()) for q in (a, b))
        pa = float(ta.loc[ta.fold_id == f, "profit_abs"].sum())
        pb = float(tb.loc[tb.fold_id == f, "profit_abs"].sum())
        same = ra["trades_hash"] == rb["trades_hash"] and abs(pa - pb) < 1e-6
        out[f] = {"hash": [ra["trades_hash"], rb["trades_hash"]], "n": [int(ra["n_trades"]), int(rb["n_trades"])],
                  "profit_abs_equal": abs(pa - pb) < 1e-6, "ok": bool(same)}
        ok &= bool(same)
    out["ok"] = ok
    return out


def check_liveness(bs: pd.DataFrame) -> dict:
    burst = bs["enter_tag"].astype(str).str.endswith(":burst")
    folds, good = 0, 0
    per = {}
    for f, g in bs.groupby("fold_id"):
        b = burst[g.index]
        if b.any() and (~b).any():
            folds += 1
            mb, mc = float(g.loc[b, "stake_amount"].mean()), float(g.loc[~b, "stake_amount"].mean())
            good += mb > mc
            per[f] = round(mb / mc, 4)
    untagged = int((~bs["enter_tag"].astype(str).str.contains(r":(?:burst|calm)$")).sum())
    return {"folds_with_both": folds, "folds_burst_stake_higher": good, "stake_ratio_by_fold": per,
            "untagged": untagged, "ok": folds > 0 and good >= 0.95 * folds and untagged == 0}


def check_liveness_realised(bs: pd.DataFrame, ctl: pd.DataFrame, min_burst: int = 5, min_dose: float = 1.5) -> dict:
    """Amended check ii (preregistration_b150.json): on trades matched to the control by (pair, open_date), the
    realised multiplier (stake / control stake) of ':burst' trades > that of ':calm' trades on >= 95% of the folds
    with >= min_burst burst trades, and the pooled burst/calm realised-multiplier ratio >= min_dose."""
    m = bs.merge(ctl[["pair", "open_date", "stake_amount"]], on=["pair", "open_date"], suffixes=("", "_ctl"))
    m["mult"] = m["stake_amount"] / m["stake_amount_ctl"]
    burst = m["enter_tag"].astype(str).str.endswith(":burst")
    folds, good, per = 0, 0, {}
    for f, g in m.groupby("fold_id"):
        b = burst[g.index]
        if b.sum() >= min_burst and (~b).any():
            folds += 1
            mb, mc = float(g.loc[b, "mult"].mean()), float(g.loc[~b, "mult"].mean())
            good += mb > mc
            per[f] = [round(mb, 4), round(mc, 4)]
    dose = float(m.loc[burst, "mult"].mean() / m.loc[~burst, "mult"].mean())
    untagged = int((~bs["enter_tag"].astype(str).str.contains(r":(?:burst|calm)$")).sum())
    return {"folds_eligible": folds, "folds_burst_mult_higher": good, "mult_by_fold": per,
            "burst_mult": round(float(m.loc[burst, "mult"].mean()), 4), "calm_mult": round(float(m.loc[~burst, "mult"].mean()), 4),
            "dose": round(dose, 4), "untagged": untagged,
            "ok": folds > 0 and good >= 0.95 * folds and untagged == 0 and dose >= min_dose}


def check_flag(bs: pd.DataFrame) -> dict:
    from research.burst_sizer.shares import flags

    tag = bs["enter_tag"].astype(str).str.endswith(":burst").to_numpy()
    cache = flags(bs)
    agree = float((tag == cache).mean())
    return {"n": int(len(bs)), "agreement": round(agree, 6), "burst_share": round(float(tag.mean()), 4),
            "ok": agree >= 0.99}


def check_entries(arm: pd.DataFrame, ctl: pd.DataFrame) -> dict:
    ka, kc = set(_key(arm)), set(_key(ctl))
    share = len(ka & kc) / len(kc)
    return {"n_arm": len(ka), "n_ctl": len(kc), "matched_share_of_ctl": round(share, 6),
            "only_arm": len(ka - kc), "only_ctl": len(kc - ka), "ok": share >= 0.98}


def check_capital(arm: pd.DataFrame, ctl: pd.DataFrame) -> dict:
    out, ok = {}, True
    for h, ids in (("early", C.EARLY), ("late", C.LATE)):
        r = float(arm.loc[arm.fold_id.isin(ids), "stake_amount"].mean() / ctl.loc[ctl.fold_id.isin(ids), "stake_amount"].mean())
        out[h] = round(r, 4)
        ok &= abs(r - 1) <= 0.10
    out["ok"] = bool(ok)
    return out


def run() -> dict:
    out = {"i_neutral": check_neutral()}
    if not out["i_neutral"]["ok"]:
        return {**out, "ok": False}
    w = trades(C.R("w_free"))
    bs, pl = trades(C.R("bs_free")), trades(C.R("bs_placebo"))
    miss = bs.attrs["missing"] + pl.attrs["missing"] + w.attrs["missing"]
    if miss:
        return {**out, "ok": False, "missing_folds": miss}
    out["ii_liveness"] = check_liveness_realised(bs, w) if C.VARIANT else check_liveness(bs)
    out["iii_flag"] = check_flag(bs)
    out["iv_entries"] = {"bs_free": check_entries(bs, w), "bs_placebo": check_entries(pl, w)}
    out["iv_entries"]["ok"] = out["iv_entries"]["bs_free"]["ok"] and out["iv_entries"]["bs_placebo"]["ok"]
    out["v_capital"] = {"bs_free": check_capital(bs, w), "bs_placebo": check_capital(pl, w)}
    out["v_capital"]["ok"] = out["v_capital"]["bs_free"]["ok"] and out["v_capital"]["bs_placebo"]["ok"]
    out["ok"] = all(v["ok"] for k, v in out.items() if isinstance(v, dict))
    return out


def main() -> int:
    bad = C.refusals([C.R(r) for r in ("bs_neutral", "bs_free", "bs_placebo")] + ([C.R("w_free")] if C.VARIANT else []))
    if bad:
        print("REFUSED:\n  " + "\n  ".join(bad))
        return 2
    out = run()
    C.write_json(C.INSTRUMENT, out)
    print({k: (v.get("ok") if isinstance(v, dict) else v) for k, v in out.items()})
    return 0 if out["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
