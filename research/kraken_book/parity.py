"""124 SC-001: NNNC_Kraken with the hand-set numbers against the recorded trades of the research book (HE2+S25+MX with 104's sizing).

    PYTHONPATH=.:evaluation:NNNC:utils:LongShort ../../.venv/bin/python -W ignore -m research.kraken_book.parity [run name]
"""
from __future__ import annotations

import json
import sys
import zipfile
from pathlib import Path

import pandas as pd

from research.kraken_book.run import PLANS, ROOT, RUNS, STRAT

KEYS = ["pair", "open_date"]


def recorded(period: str, fold: str, seed: int) -> pd.DataFrame:
    rid = PLANS[period][seed - 1]
    f = [x for x in (STRAT / "regime" / "arms").glob(f"{rid}_{fold}_*.json") if ("_s2_" in x.name) == (seed == 2)]
    assert len(f) == 1, (rid, fold, f)
    z = json.loads(f[0].read_text())["result_file"]
    with zipfile.ZipFile(ROOT / "user_data" / "backtest_results" / z) as x:
        d = pd.DataFrame(next(iter(json.loads(x.read(f"{z[:-4]}.json"))["strategy"].values()))["trades"])
    for c in ("open_date", "close_date"):
        d[c] = pd.to_datetime(d[c], utc=True)
    return d


def compare(name: str, period: str, fold: str, seed: int) -> tuple[dict, pd.DataFrame]:
    a, b = pd.read_feather(RUNS / name / f"{period}_{fold}_s{seed}.feather"), recorded(period, fold, seed)
    for c in ("open_date", "close_date"):
        a[c] = pd.to_datetime(a[c], utc=True)
    m = a.merge(b, on=KEYS, how="outer", suffixes=("", "_r"), indicator=True)
    x = m[m._merge == "both"]
    ex = (x.close_date == x.close_date_r) & (x.exit_reason == x.exit_reason_r)
    st = (x.stake_amount / x.stake_amount_r - 1).abs() < .005
    pr = ((x.open_rate / x.open_rate_r - 1).abs() < 1e-6) & ((x.close_rate / x.close_rate_r - 1).abs() < 1e-6)
    m["same"] = False
    m.loc[x.index, "same"] = ex & st & pr
    return {"mine": len(a), "recorded": len(b), "same_entry": len(x), "same_exit": int(ex.sum()), "same_stake": int(st.sum()), "same_price": int(pr.sum()),
            "same_all": int((ex & st & pr).sum())}, m


def main(name: str) -> int:
    out, diff = {}, []
    for f in sorted((RUNS / name).glob("*.feather")):
        p, k, s = f.stem.split("_")
        r, m = compare(name, p, k, int(s[1:]))
        out[f.stem] = r
        diff.append(m[~m.same].assign(run=f.stem))
    t = {k: sum(v[k] for v in out.values()) for k in next(iter(out.values()))}
    res = {"runs": len(out), "total": t, "share_entry": round(t["same_entry"] / max(t["mine"], t["recorded"]), 5),
           "share_exit_and_stake": round(min(t["same_exit"], t["same_stake"]) / t["same_entry"], 5)}
    res["pass"] = bool(res["share_entry"] >= .995 and res["share_exit_and_stake"] >= .99)
    print(json.dumps(res))
    d = pd.concat(diff)
    if len(d):
        print(d[["run", *KEYS, "_merge", "close_date", "close_date_r", "exit_reason", "exit_reason_r", "stake_amount", "stake_amount_r"]].to_string()[:7000])
    if name == "frozen":
        (Path(__file__).parent / "out" / "parity.json").write_text(json.dumps(res | {"by_run": out}, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main((sys.argv[1:] or ["frozen"])[0]))
