"""068 forward extension (preregistration_combo_forward_ext.json): build the next window's plan, or read fwd1..fwdN.

    PYTHONPATH=.:evaluation:NNNC ../../.venv/bin/python -m research.wsizer.forward_ext plan   # writes plan_fwdN_width_b150w.json
    (run_folds on it), then ... forward_ext refresh (fld caches aside), then
    PYTHONPATH=.:evaluation:NNNC ../../.venv/bin/python -m research.wsizer.forward_ext read   # forward_combo_fwd1-N.json
"""
from __future__ import annotations

import json
import sys

import pandas as pd

from research.wsizer.build import HERE, STRAT

FOLDS = STRAT / "evaluation" / "folds"
BASE = "fwd_width_b150w"                               # fwd1
DECISIVE = pd.Timestamp("2027-03-07", tz="UTC")


def windows() -> list[str]:
    """run ids fwd1 (the 048 record), fwd2, ... in order, only those whose records exist or plans exist"""
    out, n = [BASE], 2
    while (FOLDS / f"plan_fwd{n}_width_b150w.json").exists():
        out.append(f"fwd{n}_width_b150w")
        n += 1
    return out


def data_end() -> pd.Timestamp:
    from research.xvenue.screen import DATA, PAIRS

    ends = []
    for s in PAIRS:
        ends.append(pd.to_datetime(pd.read_feather(DATA / "binanceus" / f"{s}_USDT-15m.feather", columns=["date"]).date,
                                   utc=True).max())
    for pid in (*[f"{s}-USD" for s in PAIRS], "USDT-USD"):
        ends.append(pd.Timestamp(pd.read_feather(DATA / "external" / "coinbase" / f"{pid}_ext.feather", columns=["time"]).time.max()))
    return min(ends).floor("D")                          # 00:00 UTC of the last day every series reaches


def plan() -> int:
    ids = windows()
    last = json.loads((FOLDS / f"plan_{ids[-1]}.json").read_text())
    start = pd.Timestamp(last["folds"][0]["test_timerange"].split("-")[1], tz="UTC")
    end = data_end()
    if end - start < pd.Timedelta(days=7):
        print(f"REFUSED: only {(end - start).days} days of new data after {start.date()}")
        return 2
    n = len(ids) + 1
    rid = f"fwd{n}_width_b150w"
    p = json.loads((FOLDS / f"plan_{BASE}.json").read_text())
    f = dict(p["folds"][0])
    tr = f"{start:%Y%m%d}-{end:%Y%m%d}"
    f.update(fold_id=f"fwd{n}", test_start=f"{start:%Y-%m-%d}", test_end=f"{end:%Y-%m-%d}", test_timerange=tr,
             test_days=int((end - start).days), strategy_class=f"NNNC_W_FREE_fwd{n}", arm_tag=f"{rid}_fwd{n}", status="planned")
    p.update(run_id=rid, folds=[f], thresholds={f"fwd{n}": p["thresholds"]["fwd1"]},
             fwd_note=f"068 forward extension (research/wsizer/preregistration_combo_forward_ext.json): w_free_b150w's f14 "
                      f"frozen on {tr}; never trains")
    (FOLDS / f"plan_{rid}.json").write_text(json.dumps(p, indent=1) + "\n")
    print(f"plan_{rid}.json {tr}")
    return 0


def refresh() -> int:
    """move the fld OHLCV / future / raw8_xa input caches aside (never deleted) so the next read rebuilds them from
    the current data files; forward_combo's f14 reproduction check confirms history is unchanged"""
    import shutil

    cache = STRAT / "research" / "fld" / "cache"
    dst = cache / f"superseded_fwd_{pd.Timestamp.now(tz='UTC'):%Y%m%d%H%M}"
    dst.mkdir(parents=True)
    moved = []
    for src in [cache / "ohlcv", cache / "future", *sorted((cache / "inputs").glob("raw8_xa__*"))]:
        if src.exists():
            target = dst / src.relative_to(cache)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(src), str(target))
            moved.append(str(src.relative_to(cache)))
    print(f"moved to {dst.name}: {moved}")
    return 0


def read() -> int:
    from research.wsizer import forward_combo as FC

    ids = windows()
    last = json.loads((FOLDS / f"plan_{ids[-1]}.json").read_text())["folds"][0]["test_timerange"].split("-")[1]
    decisive = pd.Timestamp(last, tz="UTC") >= DECISIVE
    out = HERE / f"forward_combo_fwd1-{len(ids)}.json"
    rc = FC.main(tuple(ids), out, expected=None)
    d = json.loads(out.read_text())
    d["look"] = {"windows": ids, "end": last, "decisive": decisive}
    if not decisive and "reading" in d and d["reading"] != "INSTRUMENT_FAILED":
        d["reading_if_decisive"] = d.pop("reading")
        d["reading"] = "DESCRIPTIVE (interim look)"
    out.write_text(json.dumps(d, indent=1, default=str) + "\n")
    return rc


if __name__ == "__main__":
    sys.path[:0] = [str(STRAT), str(STRAT / "NNNC")]
    sys.exit({"plan": plan, "refresh": refresh, "read": read}[sys.argv[1]]())
