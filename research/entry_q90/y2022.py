"""057h (preregistration_y2022.json): the 2022 distant-era read of the confirmed q90 entry.

    zsh -ic '... -m research.entry_q90.y2022 train'     # trains y1-y4 once (stake-900 plan tgt_raw16_y22)
    PYTHONPATH=.:evaluation ... -m research.entry_q90.y2022 predict   # strict inference per fold -> cuts_y2022.json
    PYTHONPATH=.:evaluation ... -m research.entry_q90.y2022 arms      # classes + plans (needs cuts)
    zsh -ic '... -m research.entry_q90.y2022 run'       # backtest arms (strict)
    PYTHONPATH=.:evaluation ... -m research.entry_q90.y2022 judge
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from research.atr_sizer.build import B150, SOURCE
from research.entry_q90.arms import CONF, CUT
from research.model_check.core.busy import require_heavy_ok
from research.zlema_oracle import zo
from research.zlema_target import innov as I
from research.zlema_target.build import FOLDS, STRAT

HERE = Path(__file__).resolve().parent
PREREG = HERE / "preregistration_y2022.json"
TRAIN = "tgt_raw16_y22"
TRAIN_TESTS = [("y1", "2022-01-01", "2022-04-01"), ("y2", "2022-04-01", "2022-06-30"),
               ("y3", "2022-06-30", "2022-09-28"), ("y4", "2022-09-28", "2022-12-27")]
#: amendment 1: y1 cannot be trained (LINK / NEAR have no 2021 data; the trainer waits for every whitelisted pair),
#: so the read starts at y2, whose cut comes from its own first 30 days; judging starts 2022-05-01
TESTS = TRAIN_TESTS[1:]
JUDGE_FROM = pd.Timestamp("2022-05-01", tz="UTC")
RUNS = {"ctl22": ("NNP_TGT_RAW16_Y22_CTL", ""), "q90c22": ("NNP_TGT_RAW16_Y22_Q90C", CUT + CONF),
        "q9022": ("NNP_TGT_RAW16_Y22_Q90", CUT),
        **{f"pcc{k:02d}_22": (f"NNP_TGT_RAW16_Y22_PCC{k:02d}", '    Q90_SOURCE = "placebo"\n    Q90_PLACEBO_SHARE = 0.2134\n'
                              f'    Q90_PLACEBO_SEED = {860 + k}\n' + CONF) for k in range(1, 11)}}
PCC = [r for r in RUNS if r.startswith("pcc")]


def _d(s: str) -> pd.Timestamp:
    return pd.Timestamp(s)


def folds(cls: str, rid: str, source: str | None, tests=None) -> list[dict]:
    out = []
    for fid, a, b in (tests or TESTS):
        te = _d(a) - pd.Timedelta(days=1)
        out.append({"fold_id": fid, "train_start": "2021-01-01", "train_end": str(te.date()), "test_start": a,
                    "test_end": b, "test_timerange": f"{_d(a):%Y%m%d}-{_d(b):%Y%m%d}", "test_days": 90,
                    "train_timerange": f"20210101-{te:%Y%m%d}", "strategy_class": f"{cls}_{fid}",
                    "model_dir": f"user_data/strategies/saved_data/{SOURCE}_{fid}", "arm_tag": f"{rid}_{fid}",
                    "status": "planned"})
    return out


def write_plan(rid: str, cls: str, config: str, source: str | None) -> None:
    sys.path.insert(0, str(STRAT / "evaluation"))
    from foldplan import validate_plan

    sp = json.loads((FOLDS / "plan_tgt_raw16.json").read_text())
    p = {k: v for k, v in sp.items() if k not in ("folds", "note", "validated", "validation_errors")}
    p.update(run_id=rid, base_strategy=cls, derived_from="plan_tgt_raw16.json", config=config, data_end="2022-12-27",
             min_train_days=365, note=f"057h 2022 read {rid} (research/entry_q90/preregistration_y2022.json)")
    if source:
        p["model_source"] = source
    p["folds"] = folds(cls, rid, source, TRAIN_TESTS if rid == TRAIN else TESTS)
    err = validate_plan(p)
    if err:
        raise SystemExit(f"REFUSED: {rid}: {err}")
    p["validated"], p["validation_errors"] = True, []
    (FOLDS / f"plan_{rid}.json").write_text(json.dumps(p, indent=1) + "\n")
    print("plan", rid)


def run_plan(rid: str, strict: bool) -> int:
    env = {**os.environ, "PYTHONPATH": "user_data/strategies"}
    if strict:
        env["FT_MODEL_EVAL_STRICT"] = "1"
    else:
        env.pop("FT_MODEL_EVAL_STRICT", None)
    print(f"== {rid}", flush=True)
    return subprocess.run([str(zo.ROOT / ".venv" / "bin" / "python"), "user_data/strategies/evaluation/run_folds.py",
                           "--plan", str((FOLDS / f"plan_{rid}.json").relative_to(zo.ROOT))], cwd=zo.ROOT, env=env).returncode


def train() -> int:
    require_heavy_ok(PREREG)
    write_plan(TRAIN, SOURCE, json.loads((FOLDS / "plan_tgt_raw16.json").read_text())["config"], None)
    return run_plan(TRAIN, strict=False)


def predict() -> int:
    require_heavy_ok(PREREG)
    from research.model_check.core.spec import get_adapter

    ad = get_adapter("nnpredict")
    plan = json.loads((FOLDS / f"plan_{TRAIN}.json").read_text())
    plan["folds"] = [f for f in plan["folds"] if f["fold_id"] in {t[0] for t in TESTS}]
    preds = {}
    for f in plan["folds"]:
        p = HERE / f"pred_{f['fold_id']}.parquet"
        if not p.exists():
            d = ad.fold_predictions(plan, f)
            d = d[(d.date >= pd.Timestamp(f["test_start"], tz="UTC")) & (d.date < pd.Timestamp(f["test_end"], tz="UTC"))]
            d.to_parquet(p)
        preds[f["fold_id"]] = pd.read_parquet(p)
    cuts, rows = {}, {}
    for i, f in enumerate(plan["folds"]):
        if i == 0:
            d = preds[f["fold_id"]]
            src = d[pd.to_datetime(d.date, utc=True) < JUDGE_FROM]
            how = f"{f['fold_id']}'s own predictions {f['test_start']} .. {JUDGE_FROM.date()} (exclusive)"
        else:
            src = preds[plan["folds"][i - 1]["fold_id"]]
            how = f"{plan['folds'][i - 1]['fold_id']}'s whole test window"
        q = round(float(src["pred__predict_gain"].quantile(0.9)), 8)
        cuts[f["train_timerange"]] = q
        rows[f["fold_id"]] = {"train_timerange": f["train_timerange"], "q90": q, "from": how, "n_bars": len(src)}
    (HERE / "cuts_y2022.json").write_text(json.dumps({"cuts": cuts, "folds": rows}, indent=1) + "\n")
    print(json.dumps(rows, indent=1))
    return 0


def arms() -> int:
    cuts = json.loads((HERE / "cuts_y2022.json").read_text())["cuts"]
    log = 'str(Path(__file__).resolve().parents[1] / "research" / "entry_q90" / "logs" / "{rid}.jsonl")'
    for rid, (cls, body) in RUNS.items():
        (STRAT / "NNPredict" / f"{cls}.py").write_text(
            "# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301\n# type: ignore\n"
            f'"""057h 2022 arm {rid} (research/entry_q90/y2022.py; GENERATED)."""\n\n'
            "import sys\nfrom pathlib import Path\n\nsys.path.append(str(Path(__file__).parent))\n\n"
            "from _atr_sizer import AtrSizerMixin  # noqa: E402\nfrom _q90_entry import Q90EntryMixin  # noqa: E402\n"
            "from NNP_TGT_RAW16 import NNP_TGT_RAW16  # noqa: E402\n\n\n"
            f"class {cls}(Q90EntryMixin, AtrSizerMixin, NNP_TGT_RAW16):\n    ATR_WEIGHTS = (1.0, 1.0)\n"
            f"    ATR_LOG = {log.format(rid=rid)}\n    Q90_CUTS = {cuts!r}\n{body}")
        write_plan(rid, cls, B150, SOURCE)
    return 0


def keys_match() -> list[str]:
    from evaluation.fingerprint import load_config, load_strategy_class
    from Framework import ModelKey as MK

    cfg = load_config(zo.ROOT / B150)
    bad = []
    for f in folds(SOURCE, TRAIN, None, TESTS):
        want = MK.locate_for(type(f"{SOURCE}_{f['fold_id']}", (load_strategy_class(SOURCE),),
                                  {"MODEL_TRAIN_TIMERANGE": f["train_timerange"], "MODEL_SEED": 1}), cfg).hash
        for cls, _ in RUNS.values():
            k = load_strategy_class(cls)
            got = MK.locate_for(type(f"{cls}_{f['fold_id']}", (k,), {"MODEL_TRAIN_TIMERANGE": f["train_timerange"],
                                                                       "MODEL_SEED": 1}), cfg).hash
            if got != want:
                bad.append(f"{cls}/{f['fold_id']}")
    return bad


def run() -> int:
    require_heavy_ok(PREREG)
    if not os.environ.get("FREQTRADE__API_SERVER__JWT_SECRET_KEY"):
        print("REFUSED: run under `zsh -ic`")
        return 2
    bad = keys_match()
    if bad:
        print(f"REFUSED: model key mismatch {bad}")
        return 2
    for rid in RUNS:
        rc = run_plan(rid, strict=True)
        if rc:
            return rc
    return 0


def trades(rid: str) -> pd.DataFrame:
    t = zo._trades(json.loads((FOLDS / f"plan_{rid}.json").read_text()))
    st = t.stake_amount.astype(float)
    t["net5"] = t.profit_abs.astype(float) - st * 2 * 5 / 1e4
    t["net15"] = t.profit_abs.astype(float) - st * 2 * 15 / 1e4
    t["day"] = pd.to_datetime(t.close_date, utc=True).dt.floor("D")
    t["judged"] = pd.to_datetime(t.open_date, utc=True) >= JUDGE_FROM
    return t


def judge() -> int:
    from research.atr_sizer.judge_filter import cap_time
    from research.model_check.diag_entries import gbb_flags

    sys.path.append(str(STRAT / "NNNC"))
    from _burst_sizer import placebo_u

    arms_ = {r: trades(r) for r in RUNS}
    cuts = json.loads((HERE / "cuts_y2022.json").read_text())["cuts"]
    tr_of = {f["fold_id"]: f["train_timerange"] for f in folds(SOURCE, TRAIN, None)}
    sig = pd.concat([pd.read_parquet(HERE / f"pred_{fid}.parquet").assign(fold_id=fid) for fid, _, _ in TESTS])
    sig["date"] = pd.to_datetime(sig.date, utc=True)
    sig = sig.merge(gbb_flags(sorted(sig.pair.unique())), on=["date", "pair"], how="left")
    sig["gbb"] = sig.gbb.fillna(False).astype(bool)
    sig["R"] = sig.gbb & (sig.pred__predict_gain >= sig.fold_id.map(lambda f: cuts[tr_of[f]]) - 1e-9)
    sig = sig.sort_values(["pair", "date"]).reset_index(drop=True)
    g = sig.groupby("pair")
    cont = (sig.date - g.date.shift(1)) == pd.Timedelta(minutes=15)
    sig["R_prev"] = g.R.shift(1, fill_value=False) & cont
    sig["gbb_prev"] = g.gbb.shift(1, fill_value=False) & cont

    def merged(r):
        return arms_[r].assign(date=pd.to_datetime(arms_[r].open_date, utc=True) - pd.Timedelta(minutes=15)).merge(
            sig[["date", "pair", "R", "R_prev", "gbb", "gbb_prev"]], on=["date", "pair"], how="left")

    x = merged("q90c22")
    first_bar = x.date.isin(pd.to_datetime([a for _, a, _ in TESTS], utc=True))
    # a signal on a fold's first test bar has no previous bar in the stored frames: excluded from the check
    rule = float((x.R.fillna(False) & x.R_prev.fillna(False))[~first_bar].mean())
    pl = []
    for r in PCC:
        z = merged(r)
        ts = ((z.date - pd.Timestamp(0, tz="UTC")) // pd.Timedelta(seconds=1)).to_numpy()
        u = np.array([placebo_u(p, np.array([t]), 860 + int(r[3:5]))[0] for p, t in zip(z.pair, ts, strict=True)])
        pl.append(float((z.gbb.fillna(False) & z.gbb_prev.fillna(False) & (u < 0.2134)).mean()))
    au = {"q90c22_entry_rule_share": round(rule, 4), "placebo_entry_rule_share_min": round(min(pl), 4)}
    refused = rule < 0.99 or min(pl) < 0.99
    J = {k: v[v.judged] for k, v in arms_.items()}
    days = sorted(set().union(*[set(v.day) for v in J.values()]))
    daily = {k: v.groupby("day").net5.sum().reindex(days, fill_value=0.0).to_numpy() for k, v in J.items()}
    pick = np.random.default_rng(1).integers(0, len(days), size=(2000, len(days)))
    diff = daily["q90c22"] - np.mean([daily[p] for p in PCC], axis=0)
    ci = I.ci(diff[pick].sum(axis=1))
    net = {k: round(float(v.net5.sum()), 2) for k, v in J.items()}
    h2h = daily["q90c22"] - daily["ctl22"]
    pn = np.array([net[p] for p in PCC])
    doc = {"audit": au, "judged_from": str(JUDGE_FROM), "days": len(days),
           "n": {k: int(len(v)) for k, v in J.items()}, "net5": net,
           "net15": {k: round(float(v.net15.sum()), 2) for k, v in J.items()},
           "net5_per_10k_stake_hours": {k: round(net[k] / cap_time(v) * 1e4, 4) for k, v in J.items() if len(v)},
           "placebo_net5_mean": round(float(pn.mean()), 2), "rank_among_placebos": int((pn >= net["q90c22"]).sum()) + 1,
           "q90c_minus_placebo_mean": round(float(diff.sum()), 2), "q90c_minus_placebo_mean_ci": ci,
           "q90c_minus_ctl": round(float(h2h.sum()), 2), "q90c_minus_ctl_ci": I.ci(h2h[pick].sum(axis=1)),
           "per_quarter_net5": {k: v.groupby("fold_id").net5.sum().round(2).to_dict() for k, v in J.items()
                                if k in ("ctl22", "q90c22", "q9022")},
           "unjudged_january_net5": {k: round(float(v[~v.judged].net5.sum()), 2) for k, v in arms_.items()
                                     if k in ("ctl22", "q90c22", "q9022")},
           "a": bool(net["q90c22"] > net["ctl22"]), "b": bool(ci[0] > 0)}
    tp = json.loads((FOLDS / f"plan_{TRAIN}.json").read_text())
    tp["folds"] = [f for f in tp["folds"] if f["fold_id"] in {t[0] for t in TESTS}]     # amendment 1: no y1
    ctl900 = zo._trades(tp)
    doc["stake900_control_profit_abs"] = round(float(ctl900.profit_abs.astype(float).sum()), 2)
    doc["verdict"] = "REFUSED_AUDIT" if refused else ("PASS" if doc["a"] and doc["b"] else
                                                      ("FAIL (direction holds, not significant)" if doc["a"] else "FAIL"))
    (HERE / "verdict_y2022.json").write_text(json.dumps(doc, indent=1, default=str) + "\n")
    print(json.dumps({k: v for k, v in doc.items()}, indent=1, default=str))
    return 0


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    sys.exit({"train": train, "predict": predict, "arms": arms, "run": run, "judge": judge}[cmd]())
