"""125 runner: the three width books with learned numbers on the recorded test periods, with the existing models
(specs/125-learned-width-numbers). 124's runner (research/kraken_book/run.py), cut down.

    PYTHONPATH=.:evaluation:NNNC:utils:LongShort ../../.venv/bin/python -W ignore -m research.width_learned.run one <job json> | all <frozen|learn|learned> [workers] | check

  frozen   the hand-set numbers of each period: must repeat the recorded trades (check)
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
RUNS = ROOT / "user_data" / "backtest_results" / "width_learned"
LAST_DAY = "20261207"                        # blind fold f16 starts here: nothing later may be read before 2027-02-15 (FR-006)
#: book -> (class, family folder, {period: {seed: (plan, class with the hand-set numbers, tag ending of the records)}})
BOOKS = {
    "nnnc": ("NNNC_BinanceUS", "NNNC", {
        "wf": {1: ("cs_aro_all3k", "NNNC_CS_ARO_ALL3K", ""), 2: ("cs_aro_all3k_r2", "NNNC_CS_ARO_ALL3K", "_s2")},
        "y22": {1: ("y22cs_aro", "NNNC_CS_ARO_ALL3K_Y22", None), 2: ("y22cs_aro_r2", "NNNC_CS_ARO_ALL3K_Y22", None)},
        "f15": {1: ("f15_all3k_1", "NNNC_CS_ARO_ALL3K_F15", ""), 2: ("f15_all3k_2", "NNNC_CS_ARO_ALL3K_F15", "_s2")}}),
    "nnmt": ("NNMT_Width", "NNMT", {"wf": {1: ("cs_aro", "NNMT_LR_RI_CS", "mt_lr_ri_cs"), 2: ("cs_aro", "NNMT_LR_RI_CS2", "mt_lr_ri_cs2")}}),
    "nnpredict": ("NNPredict_Width", "NNPredict", {
        "wf": {1: ("bwf_b150", "NNP_TGT_RAW16_BWF_B150", "")}, "f15": {1: ("bwf15", "NNP_TGT_RAW16_F15_BWF", "")}}),
}
for _k in [k for k in os.environ if k.startswith("FREQTRADE__")]:
    del os.environ[_k]                       # the bots' own settings and logins: not needed here, and never to be in a log


def plan(book: str, period: str, seed: int) -> dict:
    return json.loads((STRAT / "evaluation" / "folds" / f"plan_{BOOKS[book][2][period][seed][0]}.json").read_text())


def by_hand(book: str, period: str, seed: int, fold: dict, p: dict) -> dict:
    from evaluation.fingerprint import load_strategy_class

    c, w = load_strategy_class(BOOKS[book][2][period][seed][1]), fold["train_timerange"]
    if book == "nnpredict":
        return {"cut": c.ATR_CUTS[w]}
    return {"cut": c.WIDTH_CUTS[w], "threshold": c.SIZER_THRESHOLDS[w] if book == "nnmt" else p["thresholds"][fold["fold_id"]]}


def one(j: dict) -> int:
    """j: mode, book, period, fold, seed"""
    p = plan(j["book"], j["period"], j["seed"])
    f = next(x for x in p["folds"] if x["fold_id"] == j["fold"])
    base, family, _ = BOOKS[j["book"]]
    stem = f"{j['book']}_{j['period']}_{j['fold']}_s{j['seed']}"
    out = RUNS / j["mode"]
    src = out / "src" / stem
    src.mkdir(parents=True, exist_ok=True)
    num = frozen = by_hand(j["book"], j["period"], j["seed"], f, p)
    if j["mode"] == "learned":
        num = {k: v for k, v in json.loads((RUNS / "learn" / f"{stem}.json").read_text()).items() if k in frozen}
    span = f["test_timerange"] if j["mode"] != "learn" else f["train_timerange"]
    assert span.split("-")[1] <= LAST_DAY
    cls = f"WL_{j['mode']}_{stem}"
    attrs = {"MODEL_TRAIN_TIMERANGE": f["train_timerange"], "MODEL_SEED": j["seed"], "LEARNED": num}
    (src / f"{cls}.py").write_text(f"import sys\n\nsys.path.append({str(STRAT / family)!r})\nfrom {base} import {base}\n\n\nclass {cls}({base}):\n"
                                   + "".join(f"    {k} = {v!r}\n" for k, v in attrs.items()))
    params = STRAT / family / f"{base}.json"
    if params.is_file():
        (src / f"{cls}.json").write_text(json.dumps(json.loads(params.read_text()) | {"strategy_name": cls}))
    from freqtrade.commands.optimize_commands import setup_optimize_configuration
    from freqtrade.configuration.load_config import load_config_file
    from freqtrade.enums import RunMode
    from freqtrade.optimize.backtesting import Backtesting

    conf = load_config_file(str(ROOT / p["config"]))
    conf.pop("api_server", None)             # expects the bots' logins; a backtest has no use for it
    (src / "config.json").write_text(json.dumps(conf))
    args = {"config": [str(src / "config.json")], "strategy": cls, "strategy_path": str(src), "timerange": span, "backtest_cache": "none",
            "export": "none", "user_data_dir": str(ROOT / "user_data")}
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
        print({k: v for k, v in x.items() if k != "volatility"})
        return 0
    bt.start()
    r = bt.results["strategy"][cls] if bt.results else bt.all_bt_content[cls]
    import pandas as pd

    d = pd.DataFrame(r["trades"]) if isinstance(r.get("trades"), list) else r["results"]
    d.attrs = {}
    d = d[["pair", "open_date", "close_date", "stake_amount", "profit_abs", "exit_reason", "enter_tag"]]
    d.to_feather(out / f"{stem}.feather")
    (out / f"{stem}.json").write_text(json.dumps({"job": j, "trades": len(d), "wallet": conf["dry_run_wallet"], "wallet_pct": 100 * float(d.profit_abs.sum()) / conf["dry_run_wallet"],
                                                  "seconds": round(time.time() - t0)}) + "\n")
    print("trades", len(d), "seconds", round(time.time() - t0))
    return 0


def jobs(mode: str) -> list:
    return [{"mode": mode, "book": b, "period": p, "fold": f["fold_id"], "seed": s}
            for b, (_, _, ps) in BOOKS.items() for p, ss in ps.items() for s in ss for f in plan(b, p, s)["folds"]]


def every(mode: str, workers: int) -> int:
    env = os.environ | {"FT_MLX_DEVICE": "cpu", "FT_MODEL_EVAL_STRICT": "1",
                        "PYTHONPATH": ":".join(str(STRAT / x) for x in ("", "evaluation", "NNNC", "utils", "LongShort"))}

    def go(j: dict) -> tuple:
        stem = f"{j['book']}_{j['period']}_{j['fold']}_s{j['seed']}"
        done = RUNS / mode / f"{stem}.json"
        if done.is_file() and json.loads(done.read_text()).get("job") == j:
            return j, 0
        log = RUNS / mode / "src" / stem / "log.txt"
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("w") as f:
            rc = subprocess.run([sys.executable, "-W", "ignore", "-m", "research.width_learned.run", "one", json.dumps(j)], cwd=STRAT, stdout=f,
                                stderr=subprocess.STDOUT, env=env).returncode
        print(mode, stem, "rc", rc, re.findall(r"trades \d+ seconds \d+", log.read_text())[-1:], flush=True)
        return j, rc

    with ThreadPoolExecutor(workers) as ex:
        bad = [j for j, rc in ex.map(go, jobs(mode)) if rc]
    print("failed", len(bad))
    return 1 if bad else 0


def check() -> int:
    """SC-001: trades and profit of the hand-set runs against the records of the existing classes"""
    rows = []
    for j in jobs("frozen"):
        plan_id, _, end = BOOKS[j["book"]][2][j["period"]][j["seed"]]
        if end is None:
            continue                         # 2022 was never recorded for this book
        f = next(x for x in plan(j["book"], j["period"], j["seed"])["folds"] if x["fold_id"] == j["fold"])
        tag = f"{end}_{j['fold']}{'_s2' if j['seed'] == 2 else ''}" if j["book"] == "nnmt" else f["arm_tag"] + end
        rec = json.loads((STRAT / "regime" / "arms" / f"{tag}_{j['fold'].upper()}.json").read_text())
        me = json.loads((RUNS / "frozen" / f"{j['book']}_{j['period']}_{j['fold']}_s{j['seed']}.json").read_text())
        rows.append({"book": j["book"], "run": f"{j['fold']}_s{j['seed']}", "trades": [rec["n_trades"], me["trades"]],
                     "wallet_pct": [rec["wallet_profit_pct"], round(me["wallet_pct"], 3)],
                     "same": rec["n_trades"] == me["trades"] and abs(rec["wallet_profit_pct"] - me["wallet_pct"]) < .005})
    (HERE / "out" / "check.json").write_text(json.dumps(rows, indent=1) + "\n")
    for b in BOOKS:
        x = [r for r in rows if r["book"] == b]
        print(b, "runs", len(x), "same", sum(r["same"] for r in x), "trades", [sum(r["trades"][i] for r in x) for i in (0, 1)])
        for r in x:
            if not r["same"]:
                print("  ", r)
    return 0 if all(r["same"] for r in rows) else 1


if __name__ == "__main__":
    a = sys.argv[1:]
    raise SystemExit(one(json.loads(a[1])) if a[0] == "one" else check() if a[0] == "check" else every(a[1], int((a[2:] or [3])[0])))
