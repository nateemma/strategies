"""Book snapshots (feature 042, research R5): what each arm ACTUALLY ran, as committed JSON, so replay needs no freqtrade.

Values come from the arm's own record (`framework_resolved`: buy, sell, attributes, run) and plan, not from today's class:
fold classes get reused (NNNC_ARO_f00.json now has 24 h grace; wf_aro_a029 ran at 6.5 h). The class only supplies what
those do not hold: width cuts, family exits, the transition settings. This module imports freqtrade through the class.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.rules_sandbox.snapshot
"""
from __future__ import annotations

import dataclasses
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
STRAT = HERE.parents[1]
FOLDS = STRAT / "evaluation" / "folds"
ARMS = STRAT / "regime" / "arms"
OUT = HERE / "books"

#: book (= plan) -> table source, seed, entry kind, the rule that makes it from its source's entries, and whether a class
#: other than the fold class declares its settings. `base` is the class holding width cuts and transition settings.
BOOKS = {
    "w_aro": dict(source="ARO", seed=1, entry="width", base="NNNC_W_ARO"),
    "w_aro_s2c": dict(source="ARO", seed=2, entry="width", base="NNNC_W_ARO_S2C"),
    "cs_aro": dict(source="ARO", seed=1, entry="width", base="NNNC_CS_ARO", sizer=True),
    "cs_aro_s2": dict(source="ARO", seed=2, entry="width", base="NNNC_CS_ARO", sizer=True),
    "cs_aro_hp": dict(source="ARO", seed=1, entry="width", base="NNNC_CS_ARO_HP", sizer=True),
    "cs_aro_rv": dict(source="ARO", seed=1, entry="width", base="NNNC_CS_ARO_RV", sizer=True, rule={"name": "rolling_sizer", "params": {}}),
    "cs_aro_rvb": dict(source="ARO", seed=1, entry="width", base="NNNC_CS_ARO_RVB", sizer=True, rule={"name": "rolling_sizer", "params": {"guard": "breadth"}}),
    "cs_aro_rvc": dict(source="ARO", seed=1, entry="width", base="NNNC_CS_ARO_RVC", sizer=True,
                       rule={"name": "rolling_sizer", "params": {"guard": "down", "clip": [0.8, 1.25]}}),
    "cs_aro_rvr": dict(source="ARO", seed=1, entry="width", base="NNNC_CS_ARO_RVR", sizer=True, rule={"name": "rolling_sizer", "params": {"guard": "recovery"}}),
    "cs_aro_rvp": dict(source="ARO", seed=1, entry="width", base="NNNC_CS_ARO_RVP", sizer=True, rule={"name": "rolling_sizer", "params": {"guard": "recovery72"}}),
    "cs_aro_rvt": dict(source="ARO", seed=1, entry="width", base="NNNC_CS_ARO_RVT", sizer=True, rule={"name": "rolling_sizer", "params": {"guard": "recovery_btc"}}),
    "cs_aro_rvb_s2": dict(source="ARO", seed=2, entry="width", base="NNNC_CS_ARO_RVB", sizer=True, rule={"name": "rolling_sizer", "params": {"guard": "breadth"}}),
    "wf_aro_g24": dict(source="ARO", seed=1, entry="recorded", base="NNNC_A_Raw_Open"),
    "wf_aro_a029": dict(source="ARO", seed=1, entry="recorded", base="NNNC_A_Raw_Open"),
    "sw_aro_gateoff": dict(source="SW_ARO_GATEOFF", seed=1, entry="recorded", base="NNNC_SW_ARO_GateOff"),
    "sw_aro_gate": dict(source="SW_ARO_GATEOFF", seed=1, entry="recorded", base="NNNC_SW_ARO_Gate", rule={"name": "volreg_gate", "params": {}}),
    "sw_aro_c2": dict(source="ARO", seed=1, entry="recorded", base="NNNC_SW_ARO_C2"),
    "mt2b": dict(source="MT2B", seed=1, entry="recorded", base="NNMT2_LR_RI_TBA_BT"),
    "mt2b_s2": dict(source="MT2B", seed=2, entry="recorded", base="NNMT2_LR_RI_TBA_BT"),
    "mt2b_s3": dict(source="MT2B", seed=3, entry="recorded", base="NNMT2_LR_RI_TBA_BT"),
    "mt2brc": dict(source="MT2B", seed=1, entry="recorded", base="NNMT2_LR_RI_TBA_BT_RC", rule={"name": "rate_cap", "params": {}}),
    "mt2brc_s2": dict(source="MT2B", seed=2, entry="recorded", base="NNMT2_LR_RI_TBA_BT_RC", rule={"name": "rate_cap", "params": {"rates_key": "rates_s2"}}),
    "mt2brc_s3": dict(source="MT2B", seed=3, entry="recorded", base="NNMT2_LR_RI_TBA_BT_RC", rule={"name": "rate_cap", "params": {"rates_key": "rates_s3"}}),
    "mt2b_e12": dict(source="MT2B", seed=1, entry="recorded", base="NNMT2_LR_RI_TBA_BT_E12", rule={"name": "seed_average", "params": {"seeds": [1, 2]}}),
    "mt2brc_e12": dict(source="MT2B", seed=1, entry="recorded", base="NNMT2_LR_RI_TBA_BT_RC_E12",
                       rule=[{"name": "seed_average", "params": {"seeds": [1, 2]}}, {"name": "rate_cap", "params": {"rates_key": "rates_e12"}}]),
    "y22b": dict(source="Y22B", seed=1, entry="recorded", base="NNMT2_LR_RI_TBA_BT_Y22"),
    "y22brc": dict(source="Y22B", seed=1, entry="recorded", base="NNMT2_LR_RI_TBA_BT_RC_Y22", rule={"name": "rate_cap", "params": {}}),
}
#: book -> seeds it can run, by book name per seed
SEEDS = {"cs_aro": {1: "cs_aro", 2: "cs_aro_s2"}, "w_aro": {1: "w_aro", 2: "w_aro_s2c"},
         "mt2b": {1: "mt2b", 2: "mt2b_s2", 3: "mt2b_s3"}, "mt2brc": {1: "mt2brc", 2: "mt2brc_s2", 3: "mt2brc_s3"}}


def _record(fold: dict) -> dict:
    return json.loads((ARMS / f"{fold['arm_tag']}_{fold['fold_id'].upper()}.json").read_text())


def _exit_params(cls, rec: dict) -> tuple:
    from research.exit_coupling import feasibility as F
    from utils.FamilyExits import class_level_exit_params

    res = rec["framework_resolved"]
    params = class_level_exit_params(cls, res["sell"])
    sell = res["sell"]
    over = {"stoploss_grace_hours": float(sell.get("stoploss_grace_hours", 0.0)),
            "stoploss_grace_level": float(sell.get("stoploss_grace_level", 0.0))}
    hold = getattr(cls, "HOLD_WINDOW_HOURS", None)
    if hold is not None:
        over["unclog_12h_hours"] = max(params.unclog_12h_hours, float(hold))
    attrs = res["attributes"]
    for k in ("use_atr_adaptive_stoploss", "atr_stoploss_multiplier", "atr_stoploss_floor", "atr_stoploss_cap",
              "use_volume_confirmation_stoploss"):
        if attrs.get(k) is not None:
            over[k] = attrs[k]
    params = dataclasses.replace(params, **over)
    fam = next(iter(rec.get("family_trade_counts") or {}), None)
    if fam:
        params = F.family_params(cls, params, fam)
    return params, fam


def _fold_threshold(plan: dict, f: dict, res: dict):
    """A plan without inline thresholds (judge plans like cs_aro_s2): the fold class's own .json, which the run read."""
    if res["buy"].get("prediction_threshold") is not None:
        return res["buy"]["prediction_threshold"]
    j = STRAT / plan["family"] / f"{f['strategy_class']}.json"
    return json.loads(j.read_text())["params"]["buy"].get("prediction_threshold") if j.is_file() else None


def build(book: str, spec: dict) -> dict:
    from evaluation.fingerprint import load_strategy_class

    plan = json.loads((FOLDS / f"plan_{book}.json").read_text())
    cls = load_strategy_class(spec["base"])
    folds, recs = {}, {}
    for f in plan["folds"]:
        rec = _record(f)
        recs[f["fold_id"]] = rec
        res = rec["framework_resolved"]
        params, fam = _exit_params(cls, rec)
        roi_map = res["attributes"].get("minimal_roi") or {}
        key = rec.get("model_key") or {}
        thr = plan.get("thresholds")
        folds[f["fold_id"]] = {
            "class": f["strategy_class"], "train_timerange": f["train_timerange"], "test_timerange": f["test_timerange"],
            "test_start": f["test_start"], "test_end": f["test_end"], "test_days": f["test_days"],
            "arm_tag": f["arm_tag"], "record_trades_hash": rec.get("trades_hash"), "model_key": key.get("hash"),
            "exit_config_hash": rec.get("exit_config_hash"), "buy": res["buy"], "family": fam,
            "exit_params": dataclasses.asdict(params), "roi": float(roi_map["0"]) if "0" in roi_map else None,
            "threshold": thr.get(f["fold_id"]) if isinstance(thr, dict) else _fold_threshold(plan, f, res),
        }
    first = recs[plan["folds"][0]["fold_id"]]
    res = first["framework_resolved"]
    attrs, run = res["attributes"], res["run"]
    entry: dict = {"kind": spec["entry"]}
    if spec["entry"] == "width":
        entry |= {"cuts": dict(cls.WIDTH_CUTS), "guard": cls.GBB_GUARD, "bb_width": cls.GBB_BB_WIDTH}
    sizer = None
    if spec.get("sizer"):
        sizer = {"rule": cls.AGREE_RULE, "share": cls.AGREE_SHARE, "weights": list(cls.STAKE_WEIGHTS)}
    tr = None
    if getattr(cls, "TR_UP_CELL", None) or getattr(cls, "TR_DOWN_CELL", None):
        tr = {"up": cls.TR_UP_CELL, "down": cls.TR_DOWN_CELL, "q": cls.TR_SCALE_Q, "weights": list(cls.TR_SCALE_WEIGHTS),
              "source": cls.TR_SOURCE, "root": cls.TR_STANDIN_ROOT}
    gate = getattr(cls, "REVERSION_REGIME_GATE", None)
    return {
        "book": book, "plan": book, "params_sha": plan.get("params_sha"), "family_kind": plan["family"],
        "source": spec["source"], "seed": spec["seed"], "entry": entry, "rule": spec.get("rule"),
        "sizer": sizer, "tr": tr, "gate": gate, "entry_score": getattr(cls, "ENTRY_SCORE", None),
        "held_add": attrs.get("HELD_PAIR_ADD_RESOLVED"),
        "startup_candle_count": attrs.get("startup_candle_count"),
        "ignore_roi_if_entry_signal": bool(attrs.get("ignore_roi_if_entry_signal")),
        "execution": {"max_open": run["max_open_trades"], "stake": float(run["stake_amount"]),
                      "wallet": float(run["dry_run_wallet"]), "tradable_ratio": 0.99,
                      "min_quote_volume": float(attrs.get("MIN_QUOTE_VOLUME") or 1000.0),
                      "headroom": float(attrs.get("QUOTE_VOLUME_HEADROOM_MULT") or 10.0), "min_stake": 10.0},
        "whitelist": _whitelist(), "folds": folds,
    }


_WL: list = []


def _whitelist() -> list:
    if not _WL:
        from research.indicator_screen import harvest as H

        _WL.extend(H.base_config()["exchange"]["pair_whitelist"])
    return list(_WL)


def main(argv=None) -> int:
    only = set(argv or sys.argv[1:])
    OUT.mkdir(exist_ok=True)
    for book, spec in BOOKS.items():
        if only and book not in only:
            continue
        snap = build(book, spec)
        (OUT / f"{book}.json").write_text(json.dumps(snap, indent=1, sort_keys=True, default=str) + "\n")
        print(book, "folds", len(snap["folds"]), "add", snap["held_add"], "tr", bool(snap["tr"]), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
