"""122 runner: one test period of NNNC_LongShort in a real freqtrade futures backtest, with the existing models.

    PYTHONPATH=.:evaluation:NNNC:utils:LongShort ../../.venv/bin/python -m research.long_short.run one <job json>
    ... run all <plan name> [workers]      (plans: PLANS below)

Binance's API refuses this machine, and freqtrade asks an exchange for its market list even in a backtest. The list is therefore built
here from the archive's candles (names, price steps). Orders use a fine amount step (1e-6 coins): the exchange's coarser steps
change a 300-dollar order by a fraction of a percent. Nothing else in freqtrade is replaced.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
STRAT = HERE.parents[1]
ROOT = STRAT.parents[1]
RUNS = ROOT / "user_data" / "backtest_results" / "long_short"
for _k in [k for k in os.environ if k.startswith("FREQTRADE__")]:
    del os.environ[_k]                       # the bots' own settings and logins: not needed here, and never to be in a log
FEE = 0.0005                                 # futures taker fee; the readout prices every order by its own type


def _exchange_offline(pairs: list, ticks: dict) -> None:
    from freqtrade.exchange import Exchange
    from freqtrade.exchange.binance import Binance
    from freqtrade.util import dt_ts

    M = {}
    for p in pairs:
        b = p.split("/")[0]
        M[p] = {"id": f"{b}USDT", "symbol": p, "base": b, "quote": "USDT", "settle": "USDT", "baseId": b, "quoteId": "USDT", "settleId": "USDT",
                "type": "swap", "spot": False, "margin": False, "swap": True, "future": False, "option": False, "contract": True, "linear": True,
                "inverse": False, "active": True, "contractSize": 1.0, "taker": FEE, "maker": .0002, "percentage": True, "tierBased": False,
                "precision": {"amount": 1e-6, "price": ticks[b]}, "info": {},
                "limits": {"amount": {"min": 1e-6, "max": None}, "price": {"min": None, "max": None}, "cost": {"min": 5.0, "max": None}, "leverage": {"min": 1, "max": 20}}}

    def reload_markets(self, force=False, *, load_leverage_tiers=True):
        self._markets = M
        for a in (self._api, self._api_async):
            a.set_markets(list(M.values()))
        self._last_markets_refresh = dt_ts()

    tiers = Binance.load_leverage_tiers

    def load_leverage_tiers(self):           # a coin no longer listed has none: borrow a small coin's (leverage stays 1)
        t = tiers(self)
        return {p: t.get(p) or t["ZEC/USDT:USDT"] for p in pairs}

    Exchange.reload_markets, Binance.load_leverage_tiers = reload_markets, load_leverage_tiers


def _numbers(period: str, seed: int, long_tag: str) -> dict:
    """our frozen numbers: band-width cut, agree threshold and volatility reference of the research book"""
    g = "y22" if period.startswith("y22") else "f15" if period == "f15" else "wf"
    f = period.removeprefix("y22_")
    plan = json.loads((STRAT / "evaluation" / "folds" / f"plan_gl_he2s25_{g}_{seed}.json").read_text())
    from evaluation.fingerprint import load_strategy_class

    cls = load_strategy_class(plan["base_strategy"])
    w = next(x["train_timerange"] for x in plan["folds"] if x["fold_id"] == f)
    pool = json.loads((STRAT / "research" / "vol_sizer" / "pools.json").read_text())[g][str(seed)].get(f, []) if long_tag == "vt" else []
    return {"window": w, "learned": {"cut": cls.WIDTH_CUTS[w], "threshold": plan["thresholds"][f], "volatility": pool}}


def one(j: dict) -> int:
    """j: name, period, seed, clock, attrs, long ('he2s25' or 'vt'), spot (bool), shorts (bool: put the list in the run), fee"""
    from research.long_short import data as D
    from research.long_short import lists as L

    a, z, _, _ = L.periods()[j["period"]]
    if j.get("learn"):                       # what a training run of this period would have learned, with the existing model
        a, z = _numbers(j["period"], j["seed"], "vt")["window"].split("-")
    longs = D.coins()[0]
    shorts = L.short_list(j["period"]) if j.get("shorts", True) else []
    info = json.loads((HERE / "out" / "data.json").read_text())
    names = [*longs, *shorts]
    _exchange_offline([D.pair(s) for s in {*names, "BTC"}], {s: info[s]["tick"] for s in {*names, "BTC"}})
    x = _numbers(j["period"], j["seed"], j.get("long", "vt"))
    if j.get("learned"):                     # the numbers a training run would have saved ("learn"), instead of our frozen ones
        x["learned"] = {k: v for k, v in json.loads((RUNS / "learn" / f"{j['period']}_s{j['seed']}_c0.json").read_text()).items() if k in ("cut", "threshold", "volatility")}
    out = RUNS / j["name"]
    out.mkdir(parents=True, exist_ok=True)
    stem = f"{j['period']}_s{j['seed']}_c{j['clock']}"
    cls = f"LS_{j['name']}_{stem}"
    src = out / "src" / stem
    src.mkdir(parents=True, exist_ok=True)
    attrs = {"DATA_VENUE": "kraken", "MODEL_TRAIN_TIMERANGE": x["window"], "MODEL_SEED": j["seed"], "LEARNED": x["learned"], "SHORT_CLOCK": j["clock"],
             "VOL_TILT": j.get("long", "vt") == "vt", **j.get("attrs", {})}
    (src / f"{cls}.py").write_text("from NNNC_LongShort import NNNC_LongShort\n\n\n" + f"class {cls}(NNNC_LongShort):\n"
                                   + "".join(f"    {k} = {v!r}\n" for k, v in attrs.items()))
    par = json.loads((STRAT / "LongShort" / "NNNC_LongShort.json").read_text())
    (src / f"{cls}.json").write_text(json.dumps(par | {"strategy_name": cls}))
    from freqtrade.commands.optimize_commands import setup_optimize_configuration
    from freqtrade.enums import RunMode
    from freqtrade.optimize.backtesting import Backtesting

    base = json.loads((STRAT / "config" / "config_longshort.json").read_text())
    base["exchange"]["pair_whitelist"] = [D.pair(s) for s in names]
    base |= {"longshort": {"long_pairs": [D.pair(s) for s in longs], "short_pairs": [D.pair(s) for s in shorts]},
             "model_whitelist": [f"{s}/USDT" for s in longs], "timeframe_detail": "1m"}
    (src / "config.json").write_text(json.dumps(base))
    args = {"config": [str(src / "config.json")], "strategy": cls, "strategy_path": str(src), "timerange": f"{a}-{z}", "backtest_cache": "none",
            "export": "none", "user_data_dir": str(ROOT / "user_data"), "fee": j.get("fee", FEE), "datadir": str(ROOT / "user_data" / "data" / ("binance_um_spotcopy" if j.get("spot") else "binance_um"))}
    t0 = time.time()
    bt = Backtesting(setup_optimize_configuration(args, RunMode.BACKTEST))
    if j.get("learn"):
        st = bt.strategylist[0]
        bt._set_strategy(st)
        st.LEARNED, st._learn_due = None, True
        st.calibration_file = lambda: out / f"{stem}.json"
        d, _ = bt.load_bt_data()
        st.ft_bot_start()
        ind = st.advise_all_indicators(d)
        st.advise_entry(ind[next(iter(ind))].copy(), {"pair": next(iter(ind))})
        x = json.loads((out / f"{stem}.json").read_text()) | {"job": j, "frozen": _numbers(j["period"], j["seed"], "vt")["learned"]}
        (out / f"{stem}.json").write_text(json.dumps(x) + "\n")
        print({k: v for k, v in x.items() if k not in ("volatility", "frozen")}, {k: v for k, v in x["frozen"].items() if k != "volatility"})
        return 0
    bt.start()
    r = bt.results["strategy"][cls] if bt.results else bt.all_bt_content[cls]
    import pandas as pd

    d = pd.DataFrame(r["trades"]) if isinstance(r.get("trades"), list) else r["results"]
    d.attrs = {}
    d["orders"] = d["orders"].map(json.dumps) if "orders" in d else None
    d.to_feather(out / f"{stem}.feather")
    meta = {"job": j, "trades": len(d), "rejected": int(r.get("rejected_signals", 0)), "seconds": round(time.time() - t0), "model": sink(src)}
    (out / f"{stem}.json").write_text(json.dumps(meta, default=str) + "\n")
    print(json.dumps(meta, default=str)[:400])
    return 0


def sink(src: Path) -> list:
    d = src / "modelkey"
    return [json.loads(f.read_text()) for f in d.glob("*.json")] if d.is_dir() else []


# ------------------------------------------------------------------------------------------------ plans

def plan(name: str) -> list:
    from research.long_short import lists as L

    allp = list(L.periods())
    jobs = []
    for spec in PLANS[name]:
        for c in spec["clocks"]:
            for s in spec.get("seeds", (1, 2)):
                for p in spec.get("periods", allp):
                    jobs.append({x: v for x, v in spec.items() if x not in ("clocks", "seeds", "periods")} | {"clock": c, "seed": s, "period": p})
    return jobs


OFF_S, OFF_L = {"SHORTS_ON": False}, {"LONGS_ON": False}
ALL4 = (0, 1, 2, 3)
PLANS = {
    "both": [{"name": "both", "long": "he2s25", "clocks": ALL4}],
    "long": [{"name": "long", "long": "he2s25", "shorts": False, "attrs": OFF_S, "clocks": (0,)}],
    "both_x": [{"name": "both_x", "long": "he2s25", "attrs": {"SELL_LONG_ON_SHORT_SIGNAL": True}, "clocks": ALL4}],
    "both_d": [{"name": "both_d", "clocks": ALL4}],
    "long_d": [{"name": "long_d", "shorts": False, "attrs": OFF_S, "clocks": (0,)}],
    "parity_vt": [{"name": "par_vt", "attrs": OFF_S, "shorts": False, "spot": True, "fee": .001, "clocks": (0,)}],
    "learn": [{"name": "learn", "learn": True, "shorts": False, "attrs": OFF_S, "clocks": (0,)}],
    "long_l": [{"name": "long_l", "learned": True, "shorts": False, "attrs": OFF_S, "clocks": (0,)}],
    "switch": [{"name": f"sw_{n}", "attrs": a, "clocks": (0,), "seeds": (1,), "periods": ("y22_f01",)} for n, a in {
        "base": {}, "crash": {"CRASH_HOLD": False}, "bear": {"BEAR_SCALE": 1.0}, "vol": {"VOL_TILT": False}, "maker": {"MK_ENTRY": False},
        "long_stake": {"LONG_STAKE": 450.0}, "short_stake": {"SHORT_STAKE": 150.0}, "low": {"SHORT_LOW": .05}, "target": {"SHORT_TARGET": .06},
        "stop": {"SHORT_STOP": .03}, "hours": {"SHORT_MAX_HOURS": 48}, "clock": {"SHORT_CLOCK": 2}, "sell": {"SELL_LONG_ON_SHORT_SIGNAL": True},
        "no_long": OFF_L, "no_short": OFF_S}.items()],
    "shorts": [{"name": "shorts", "attrs": OFF_L, "clocks": ALL4, "seeds": (1,)}],
    "parity": [{"name": "par_he2s25", "attrs": OFF_S, "shorts": False, "spot": True, "fee": .001, "long": "he2s25", "clocks": (0,)}],
}


def every(name: str, workers: int) -> int:
    env = os.environ | {"FT_MLX_DEVICE": "cpu", "FT_MODEL_EVAL_STRICT": "1", "PYTHONPATH": ":".join(str(STRAT / x) for x in ("", "evaluation", "NNNC", "utils", "LongShort"))}

    def go(j: dict) -> tuple:
        out = RUNS / j["name"]
        stem = f"{j['period']}_s{j['seed']}_c{j['clock']}"
        if (out / f"{stem}.json").is_file() and json.loads((out / f"{stem}.json").read_text())["job"] == json.loads(json.dumps(j)):
            return j, 0
        (out / "src" / stem).mkdir(parents=True, exist_ok=True)
        with (out / "src" / stem / "log.txt").open("w") as f:
            rc = subprocess.run([sys.executable, "-W", "ignore", "-m", "research.long_short.run", "one", json.dumps(j)], cwd=STRAT, stdout=f, stderr=subprocess.STDOUT,
                                env=env | {"FT_MODEL_KEY_SINK": str(out / "src" / stem / "modelkey")}).returncode
        print(j["name"], stem, "rc", rc, flush=True)
        return j, rc

    with ThreadPoolExecutor(workers) as ex:
        r = list(ex.map(go, plan(name)))
    bad = [j for j, rc in r if rc]
    print("jobs", len(r), "failed", len(bad))
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(one(json.loads(sys.argv[2])) if sys.argv[1] == "one" else every(sys.argv[2], int((sys.argv[3:] or [3])[0])))
