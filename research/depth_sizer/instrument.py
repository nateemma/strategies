"""054: instrument checks i-vi (preregistration.json "instrument") -> instrument.json. No P&L compared except
the neutral arm's identity (i). Exit 1 if any check fails.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.depth_sizer.instrument
"""
from __future__ import annotations

import json
import sys

import pandas as pd

from research.burst_sizer import instrument as BI
from research.depth_sizer import common as C

RUNS = tuple(C.R(r) for r in ("d3_neutral_b150w", "d3_free_b150w", "d3_placebo_b150w", "w_free_b150w35",
                               "bs_free_b150w35", "d3bs_free_b150w35"))
#: the runs made under the active registration (a variant re-uses the original's controls)
OWN = tuple(r for r in RUNS if r.startswith("d3")) if C.VARIANT else RUNS


def check_neutral() -> dict:
    out, ok = {}, True
    ta, tb = BI.trades(C.R("d3_neutral_b150w")), BI.trades("w_free_b150w")
    for f in ("f00", "f08"):
        a = C.ARMS_DIR / f"{C.R('d3_neutral_b150w')}_{f}_{f.upper()}.json"
        b = C.ARMS_DIR / f"w_free_b150w_{f}_{f.upper()}.json"
        if not a.is_file() or not b.is_file():
            return {"ok": False, "missing": [str(a), str(b)]}
        ra, rb = json.loads(a.read_text()), json.loads(b.read_text())
        pa = float(ta.loc[ta.fold_id == f, "profit_abs"].sum())
        pb = float(tb.loc[tb.fold_id == f, "profit_abs"].sum())
        same = ra["trades_hash"] == rb["trades_hash"] and abs(pa - pb) < 1e-6
        out[f] = {"hash": [ra["trades_hash"], rb["trades_hash"]], "ok": bool(same)}
        ok &= bool(same)
    out["ok"] = ok
    return out


def check_liveness(arm: pd.DataFrame, ctl: pd.DataFrame, min_thin: int = 5, min_dose: float = 1.5) -> dict:
    m = arm.merge(ctl[["pair", "open_date", "stake_amount"]], on=["pair", "open_date"], suffixes=("", "_ctl"))
    m["mult"] = m["stake_amount"] / m["stake_amount_ctl"]
    thin = m["enter_tag"].astype(str).str.endswith(":thin")
    folds, good, per = 0, 0, {}
    for f, g in m.groupby("fold_id"):
        t = thin[g.index]
        if t.sum() >= min_thin and (~t).any():
            folds += 1
            mt, md = float(g.loc[t, "mult"].mean()), float(g.loc[~t, "mult"].mean())
            good += mt > md
            per[f] = [round(mt, 4), round(md, 4)]
    dose = float(m.loc[thin, "mult"].mean() / m.loc[~thin, "mult"].mean())
    untagged = int((~arm["enter_tag"].astype(str).str.contains(r":(?:thin|deep)$")).sum())
    return {"folds_eligible": folds, "folds_thin_higher": good, "mult_by_fold": per, "dose": round(dose, 4),
            "thin_share": round(float(thin.mean()), 4), "untagged": untagged,
            "ok": folds > 0 and good >= 0.95 * folds and untagged == 0 and dose >= min_dose}


def check_flag(arm: pd.DataFrame) -> dict:
    from research.depth_sizer.shares import flags

    tag = arm["enter_tag"].astype(str).str.endswith(":thin").to_numpy()
    d, _ = flags(arm.assign(open_date=pd.to_datetime(arm["open_date"], utc=True)))
    agree = float((tag == d).mean())
    return {"n": int(len(arm)), "agreement": round(agree, 6), "ok": agree >= 0.99}


def check_wallet(a: pd.DataFrame, b: pd.DataFrame) -> dict:
    k = lambda df: set(zip(df.pair, pd.to_datetime(df.open_date, utc=True).astype(str), df.stake_amount.round(6)))
    ka, kb = k(a), k(b)
    share = len(ka & kb) / len(kb)
    return {"matched_share": round(share, 6), "ok": share >= 0.99}


def check_capital_one_sided(arm: pd.DataFrame, ctl: pd.DataFrame) -> dict:
    """Amendment 1: mean stake vs control <= 1.10 in each half (under-deployment biases against the arm)."""
    out, ok = {}, True
    for h, ids in (("early", C.EARLY), ("late", C.LATE)):
        r = float(arm.loc[arm.fold_id.isin(ids), "stake_amount"].mean() / ctl.loc[ctl.fold_id.isin(ids), "stake_amount"].mean())
        out[h] = round(r, 4)
        ok &= r <= 1.10
    out["ok"] = bool(ok)
    return out


def run() -> dict:
    out = {"i_neutral": check_neutral()}
    if not out["i_neutral"]["ok"]:
        return {**out, "ok": False}
    w, w35 = BI.trades("w_free_b150w"), BI.trades("w_free_b150w35")
    d3, pl = BI.trades(C.R("d3_free_b150w")), BI.trades(C.R("d3_placebo_b150w"))
    bs35, j = BI.trades("bs_free_b150w35"), BI.trades(C.R("d3bs_free_b150w35"))
    miss = sum((x.attrs["missing"] for x in (w, w35, d3, pl, bs35, j)), [])
    if miss:
        return {**out, "ok": False, "missing_folds": miss}
    out["ii_liveness"] = check_liveness(d3, w)
    out["iii_flag"] = check_flag(d3)
    ent = {"d3_free": BI.check_entries(d3, w), "d3_placebo": BI.check_entries(pl, w),
           "d3bs_free": BI.check_entries(j, w35), "bs_free35": BI.check_entries(bs35, w35)}
    out["iv_entries"] = {**ent, "ok": all(v["ok"] for v in ent.values())}
    # amendment 1 (preregistration_amend1.json): one-sided; t90 (preregistration_t90.json) restores two-sided
    cc = BI.check_capital if C.VARIANT == "t90" else check_capital_one_sided
    cap = {"d3_free": cc(d3, w), "d3_placebo": cc(pl, w), "d3bs_free": cc(j, w35)}
    out["v_capital"] = {**cap, "ok": all(v["ok"] for v in cap.values())}
    out["vi_wallet"] = check_wallet(w35, w)
    out["ok"] = all(v["ok"] for v in out.values() if isinstance(v, dict))
    return out


def main() -> int:
    bad = C.refusals(OWN)
    if bad:
        print("REFUSED:\n  " + "\n  ".join(bad))
        return 2
    out = run()
    C.write_json(C.INSTRUMENT, out)
    print(json.dumps(out, indent=1, default=str))
    return 0 if out["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
