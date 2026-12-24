"""099 existing regime switches on earlier bear markets (research/old_bears/preregistration.json).

    PYTHONPATH=.:evaluation:NNNC ../../.venv/bin/python -m research.old_bears.ob build|feasibility
"""
from __future__ import annotations

import copy
import json
import sys
import zipfile
from pathlib import Path

import pandas as pd

from research.kraken_hold import y22 as Y

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
RID, CLS = "krk_w_free_old", "NNNC_W_FREE_OLD"
CFG = "user_data/strategies/config/config_wf_b150w_krk.json"
KRK_DIR = "user_data/data/kraken_priced"
BEARS = {"A": ("2018-03-11", "2019-04-02"), "B": ("2019-09-27", "2020-01-28"), "C": ("2020-02-27", "2020-04-29"),
         "D": ("2021-05-20", "2021-08-19"), "E": ("2021-12-14", "2023-01-13")}


def build() -> int:
    (Y.NNNC / f"{CLS}.py").write_text(
        f'"""{CLS}: the width book of the 2022 test on earlier quarters (research/old_bears/ob.py; GENERATED)."""\n'
        "import sys\nfrom pathlib import Path\n\nsys.path.append(str(Path(__file__).parent))\n\n"
        f"from NNNC_W_FREE_Y22 import NNNC_W_FREE_Y22  # noqa: E402\n\n\nclass {CLS}(NNNC_W_FREE_Y22):\n    pass\n")
    p = copy.deepcopy(Y._plan("w_free_y22_b150w"))
    f0, thr = p["folds"][0], p["thresholds"]["f00"]
    q = pd.date_range("2018-01-01", "2023-01-01", freq="QS")
    p["folds"] = [{**f0, "fold_id": f"f{i:02d}", "test_start": str(a.date()), "test_end": str(b.date()),
                   "test_timerange": f"{a:%Y%m%d}-{b:%Y%m%d}", "test_days": (b - a).days, "strategy_class": f"{CLS}_f{i:02d}",
                   "model_dir": f"user_data/strategies/saved_data/{CLS}_f{i:02d}", "arm_tag": f"{RID}_f{i:02d}",
                   "status": "planned"} for i, (a, b) in enumerate(zip(q[:-1], q[1:]))]
    p.update(run_id=RID, base_strategy=CLS, config=CFG, derived_from="w_free_y22_b150w", note="099 width book, 2018-2022, Kraken candles",
             thresholds={f["fold_id"]: thr for f in p["folds"]}, data_start="2018-01-01")
    p.pop("threshold_picks", None)
    Y._write(RID, p)
    from run_folds import fold_has_model

    print("folds", len(p["folds"]), "model found", all(fold_has_model(f, CLS, CFG, 1) for f in p["folds"][:1]))
    return 0


def trades() -> pd.DataFrame:
    """entries only: pair, open date, stake (no profit column is loaded in step 1)"""
    rows = []
    for f in Y._plan(RID)["folds"]:
        arm = json.loads((Y.STRAT / "regime/arms" / f"{f['arm_tag']}_{f['fold_id'].upper()}.json").read_text())
        z = zipfile.ZipFile(Y.mk.RESULTS / arm["result_file"])
        for t in list(json.loads(z.read(Path(arm["result_file"]).with_suffix(".json").name))["strategy"].values())[0]["trades"]:
            rows.append({"fold_id": f["fold_id"], "pair": t["pair"], "open_date": pd.Timestamp(t["open_date"]), "stake": t["stake_amount"]})
    return pd.DataFrame(rows)


def feasibility() -> int:
    from _crash_hold import bear_sets

    t, folds = trades(), Y._plan(RID)["folds"]
    d = t.open_date.dt.date
    bear = d.isin(bear_sets()["sma200"])
    bad = [f["fold_id"] for f in folds if f"Using data directory: {KRK_DIR}" not in Path(f"/tmp/wf_arm_{f['arm_tag']}.log").read_text(errors="ignore")]
    sig = [f["fold_id"] for f in folds if json.loads((Y.NNNC / f"{f['strategy_class']}.json").read_text())["params"]["sell"]["enable_exit_signal"]]
    r = {"trades": len(t), "per_quarter": {f["test_start"]: int((t.fold_id == f["fold_id"]).sum()) for f in folds},
         "instrument": {"wrong_datadir": bad, "exit_signal_on": sig, "trades_2022": int((t.open_date.dt.year == 2022).sum())}, "bears": {}}
    for k, (a, b) in BEARS.items():
        x = t[bear & (d >= pd.Timestamp(a).date()) & (d <= pd.Timestamp(b).date())]
        m = {"trades": len(x), "pairs": x.pair.value_counts().to_dict(), "days": int(x.open_date.dt.date.nunique()),
             "median_stake": round(float(x.stake.median()), 1) if len(x) else None}
        m["usable"] = bool(len(x) >= 30 and len(m["pairs"]) >= 2 and m["days"] >= 10 and m["median_stake"] >= 75)
        r["bears"][k] = m
        print(k, m)
    ok = not bad and not sig and r["instrument"]["trades_2022"] > 0
    r["result"] = "INSTRUMENT_FAILED" if not ok else "GO" if r["bears"]["A"]["usable"] and any(r["bears"][k]["usable"] for k in "BCD") else "NO_GO"
    print(r["instrument"], r["per_quarter"], "non-bear trades", int((~bear).sum()), r["result"])
    OUT.mkdir(exist_ok=True)
    (OUT / "feasibility.json").write_text(json.dumps(r, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit({"build": build, "feasibility": feasibility}[sys.argv[1]]())
