"""cs_aro 2022 stress test, seed 2 (research/bear2022/preregistration_cs_aro_s2.json; descriptive).

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.bear2022.cs_aro_s2 check    # instrument, no P&L
    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.bear2022.cs_aro_s2 report   # refuses unless check passed
"""

import json
import sys
import zipfile
from pathlib import Path

import pandas as pd

HERE = Path(__file__).parent
STRAT = HERE.parent.parent
ARMS = STRAT / "regime" / "arms"
RESULTS = STRAT.parent / "backtest_results"
PLAN_R2 = STRAT / "evaluation" / "folds" / "plan_y22cs_aro_r2.json"
CHECK = HERE / "cs_aro_s2_check.json"
OUT = HERE / "cs_aro_s2_result.json"
Q = ["f00", "f01", "f02", "f03"]
WF_PP = {1: 59.95, 2: 57.16}
YEARS = 4.68


def _arm(prefix: str, seed: int, fid: str) -> dict:
    s = "" if seed == 1 else "_s2"
    return json.loads((ARMS / f"{prefix}_{fid}{s}_F{fid[1:]}.json").read_text())


def _cs(seed: int, fid: str) -> dict:
    return _arm("y22cs_aro", seed, fid)


def _aro(seed: int, fid: str) -> dict:
    return _arm("y22aro", seed, fid)


def _trades(rec: dict) -> list[tuple[str, float]]:
    z = zipfile.ZipFile(RESULTS / rec["result_file"])
    name = [n for n in z.namelist() if n.endswith(".json") and not n.endswith("_config.json") and "meta" not in n][0]
    st = list(json.loads(z.read(name))["strategy"].values())[0]
    return [(t["close_date"], float(t["profit_abs"])) for t in st["trades"]]


def chained_dd(recs: list[dict]) -> float:
    tr = sorted(t for r in recs for t in _trades(r))
    eq = pd.Series([p for _, p in tr]).cumsum() + 10_000
    return round(float(100 * (eq / eq.cummax() - 1).min()), 2)


def check() -> int:
    fails = []
    try:
        cs2 = {f: _cs(2, f) for f in Q}
        ar2 = {f: _aro(2, f) for f in Q}
    except FileNotFoundError as e:
        fails.append(f"missing record: {e}")
        cs2, ar2 = {}, {}
    if cs2:
        h1 = {_cs(1, f)["model_key"]["hash"] for f in Q} | {_aro(1, f)["model_key"]["hash"] for f in Q}
        for f in Q:
            k_cs, k_ar = cs2[f]["model_key"]["hash"], ar2[f]["model_key"]["hash"]
            if k_ar in h1:
                fails.append(f"I1 {f}: y22aro seed-2 key {k_ar} equals a seed-1 key")
            if k_cs != k_ar or k_cs in h1:
                fails.append(f"I2 {f}: sizer key {k_cs} vs seed-2 model key {k_ar}")
            if cs2[f]["returncode"] != 0 or cs2[f]["n_trades"] == 0:
                fails.append(f"I4 {f}: rc {cs2[f]['returncode']} trades {cs2[f]['n_trades']}")
            if not (RESULTS / cs2[f]["result_file"]).is_file():
                fails.append(f"I4 {f}: result zip missing")
            log = Path(f"/tmp/wf_arm_y22cs_aro_{f}_s2.log")
            if not (log.is_file() and "user_data/data/binanceus" in log.read_text(errors="ignore")):
                fails.append(f"I4 {f}: binanceus data directory not confirmed in {log}")
    plan = json.loads(PLAN_R2.read_text())
    th = plan.get("thresholds", {})
    if len({th.get(f) for f in Q}) != 1 or th.get("f00") is None:
        fails.append(f"I3 thresholds not one value on all four folds: {th}")
    rec = {"pass": not fails, "failures": fails, "threshold": th.get("f00"),
           "keys_seed2": sorted({r["model_key"]["hash"] for r in cs2.values()})}
    CHECK.write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps(rec, indent=1))
    return 0 if not fails else 1


def report() -> int:
    if not (CHECK.is_file() and json.loads(CHECK.read_text())["pass"]):
        print("*** instrument check missing or failed -- INCONCLUSIVE, no P&L read")
        return 1
    out = {"preregistration": "research/bear2022/preregistration_cs_aro_s2.json", "seeds": {}}
    for seed in (1, 2):
        cs = [_cs(seed, f) for f in Q]
        pp = round(sum(r["wallet_profit_pct"] for r in cs), 2)
        dd = chained_dd(cs)
        g1 = round((WF_PP[seed] + pp) / YEARS, 2)
        out["seeds"][seed] = {
            "quarters_pp": {f: round(r["wallet_profit_pct"], 2) for f, r in zip(Q, cs)},
            "quarter_dd_pct": {f: r["max_drawdown_pct"] for f, r in zip(Q, cs)},
            "trades": {f: r["n_trades"] for f, r in zip(Q, cs)},
            "y2022_pp": pp, "chained_dd_pct": dd, "full_cycle_pct_yr": g1,
            "goal_1": g1 >= 10, "goal_2a": pp >= -15, "goal_2b": dd >= -25,
            "aro_standalone_2022_pp": round(sum(_aro(seed, f)["wallet_profit_pct"] for f in Q), 2),
        }
    s = out["seeds"]
    out["verdict"] = {g: ("MET" if s[1][g] and s[2][g] else "NOT MET" if not (s[1][g] or s[2][g]) else "SPLIT")
                      for g in ("goal_1", "goal_2a", "goal_2b")}
    OUT.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit({"check": check, "report": report}[sys.argv[1]]())
