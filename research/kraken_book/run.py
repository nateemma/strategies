"""124 runner: NNNC_Kraken on the recorded test periods, with the existing models (specs/124-kraken-book-live).

    PYTHONPATH=.:evaluation:NNNC:utils:LongShort ../../.venv/bin/python -W ignore -m research.kraken_book.run data | one <job json> | all <frozen|learn|learned> [workers]

  frozen   the hand-set numbers of each period (band-width cut, agree threshold, volatility reference): must repeat the recorded trades
  learn    what a training run of each period would have learned, worked out with the existing model
  learned  the periods again with those numbers
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
STRAT = HERE.parents[1]
ROOT = STRAT.parents[1]
RUNS = ROOT / "user_data" / "backtest_results" / "kraken_book"
DATA = ROOT / "user_data" / "data" / "kraken_book"
SRC = {"priced": "kraken_priced", "f15": "kraken_f15"}
PLANS = {"wf": ("kn_he2s25mxvt_1m", "kn_he2s25mxvt_1m_2"), "y22": ("y22m_he2s25mxvt_1", "y22m_he2s25mxvt_2"), "f15": ("f15m_he2s25mxvt_1", "f15m_he2s25mxvt_2")}
LAST_DAY = "20261207"                        # blind fold f16 starts here: nothing later may be read before 2027-02-15 (FR-008)
for _k in [k for k in os.environ if k.startswith("FREQTRADE__")]:
    del os.environ[_k]                       # the bots' own settings and logins: not needed here, and never to be in a log


def plan(period: str, seed: int) -> dict:
    return json.loads((STRAT / "evaluation" / "folds" / f"plan_{PLANS[period][seed - 1]}.json").read_text())


def data() -> int:
    """links to the candles of the recorded runs, plus Bitcoin's daily candles made from its 15-minute ones"""
    import pandas as pd

    for name, src in SRC.items():
        d = DATA / name
        d.mkdir(parents=True, exist_ok=True)
        for f in (DATA.parent / src).glob("*.feather"):
            if not (d / f.name).exists():
                (d / f.name).symlink_to(f)
        b = pd.read_feather(d / "BTC_USDT-15m.feather")
        x = b.set_index("date").resample("1D").agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}).dropna().reset_index()
        x["date"] = x["date"].astype(b["date"].dtype)
        x.to_feather(d / "BTC_USDT-1d.feather")
        print(name, "Bitcoin days", len(x), x.date.min().date(), x.date.max().date())
    return 0


def one(j: dict) -> int:
    """j: mode, period, fold, seed, attrs"""
    p = plan(j["period"], j["seed"])
    f = next(x for x in p["folds"] if x["fold_id"] == j["fold"])
    from evaluation.fingerprint import load_strategy_class

    w = f["train_timerange"]
    pool = json.loads((STRAT / "research" / "vol_sizer" / "pools.json").read_text())[j["period"]][str(j["seed"])].get(j["fold"], [])
    frozen = {"cut": load_strategy_class(p["base_strategy"]).WIDTH_CUTS[w], "threshold": p["thresholds"][j["fold"]], "volatility": pool}
    stem = f"{j['period']}_{j['fold']}_s{j['seed']}"
    out = RUNS / j.get("name", j["mode"])
    src = out / "src" / stem
    src.mkdir(parents=True, exist_ok=True)
    num = frozen
    if j["mode"] == "learned":
        num = {k: v for k, v in json.loads((RUNS / "learn" / f"{stem}.json").read_text()).items() if k in frozen}
    span = f["test_timerange"] if j["mode"] != "learn" else w
    assert span.split("-")[1] <= LAST_DAY
    cls = f"KB_{j.get('name', j['mode'])}_{stem}"
    attrs = {"MODEL_TRAIN_TIMERANGE": w, "MODEL_SEED": j["seed"], "LEARNED": num, "BEAR_PAIR": "BTC/USDT", **j.get("attrs", {})}
    (src / f"{cls}.py").write_text("from NNNC_Kraken import NNNC_Kraken\n\n\n" + f"class {cls}(NNNC_Kraken):\n" + "".join(f"    {k} = {v!r}\n" for k, v in attrs.items())
                                   + f"\n    def _mx_log(self, rec):\n        with open({str(out / (stem + '.events.jsonl'))!r}, 'a') as f:\n"
                                   + "            f.write(__import__('json').dumps(rec) + '\\n')\n")
    (out / f"{stem}.events.jsonl").write_text("")           # which planned sells filled as resting orders, for the costs
    (src / f"{cls}.json").write_text(json.dumps(json.loads((STRAT / "NNNC" / "NNNC_Kraken.json").read_text()) | {"strategy_name": cls}))
    import pandas as pd
    from freqtrade.commands.optimize_commands import setup_optimize_configuration
    from freqtrade.configuration.load_config import load_config_file
    from freqtrade.enums import RunMode
    from freqtrade.optimize.backtesting import Backtesting

    base = load_config_file(str(ROOT / p["config"]))
    base.pop("api_server", None)             # expects the bots' logins; a backtest has no use for it
    base["datadir"] = str(DATA / ("f15" if j["period"] == "f15" else "priced"))
    (src / "config.json").write_text(json.dumps(base))
    args = {"config": [str(src / "config.json")], "strategy": cls, "strategy_path": str(src), "timerange": span, "backtest_cache": "none", "export": "none",
            "user_data_dir": str(ROOT / "user_data"), "datadir": base["datadir"]}
    t0 = time.time()
    bt = Backtesting(setup_optimize_configuration(args, RunMode.BACKTEST))
    if j["mode"] == "learn":
        st = bt.strategylist[0]
        bt._set_strategy(st)
        st.LEARNED, st._learn_due = None, True
        st.calibration_file = lambda: out / f"{stem}.json"
        d, _ = bt.load_bt_data()
        st.ft_bot_start()
        ind = st.advise_all_indicators(d)
        st.advise_entry(ind[next(iter(ind))].copy(), {"pair": next(iter(ind))})
        x = json.loads((out / f"{stem}.json").read_text()) | {"job": j, "frozen": frozen}
        (out / f"{stem}.json").write_text(json.dumps(x) + "\n")
        print({k: v for k, v in x.items() if k not in ("volatility", "frozen")}, {k: v for k, v in frozen.items() if k != "volatility"})
        return 0
    bt.start()
    r = bt.results["strategy"][cls] if bt.results else bt.all_bt_content[cls]
    d = pd.DataFrame(r["trades"]) if isinstance(r.get("trades"), list) else r["results"]
    d.attrs = {}
    d["orders"] = d["orders"].map(json.dumps)
    d.to_feather(out / f"{stem}.feather")
    (out / f"{stem}.json").write_text(json.dumps({"job": j, "trades": len(d), "seconds": round(time.time() - t0)}) + "\n")
    print("trades", len(d), "seconds", round(time.time() - t0))
    return 0


def jobs(mode: str) -> list:
    return [{"mode": mode, "period": p, "fold": f["fold_id"], "seed": s} for s in (1, 2) for p in PLANS for f in plan(p, s)["folds"]]


def every(mode: str, workers: int) -> int:
    env = os.environ | {"FT_MLX_DEVICE": "cpu", "FT_MODEL_EVAL_STRICT": "1", "PYTHONPATH": ":".join(str(STRAT / x) for x in ("", "evaluation", "NNNC", "utils", "LongShort"))}

    def go(j: dict) -> tuple:
        stem = f"{j['period']}_{j['fold']}_s{j['seed']}"
        done = RUNS / mode / f"{stem}.json"
        if done.is_file() and json.loads(done.read_text())["job"] == j:
            return j, 0
        log = RUNS / mode / "src" / stem / "log.txt"
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("w") as f:
            rc = subprocess.run([sys.executable, "-W", "ignore", "-m", "research.kraken_book.run", "one", json.dumps(j)], cwd=STRAT, stdout=f, stderr=subprocess.STDOUT, env=env).returncode
        print(mode, stem, "rc", rc, re.findall(r"trades \d+ seconds \d+", log.read_text())[-1:], flush=True)
        return j, rc

    with ThreadPoolExecutor(workers) as ex:
        bad = [j for j, rc in ex.map(go, jobs(mode)) if rc]
    print("failed", len(bad))
    return 1 if bad else 0


if __name__ == "__main__":
    a = sys.argv[1:]
    raise SystemExit(data() if a[0] == "data" else one(json.loads(a[1])) if a[0] == "one" else every(a[1], int((a[2:] or [3])[0])))
