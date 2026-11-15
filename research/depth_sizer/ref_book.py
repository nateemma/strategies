"""054 step 2: the t90 depth sizer on the cs_aro reference book (preregistration_cs_aro.json). One module, stages:

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.depth_sizer.ref_book build      # control plan
    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.depth_sizer.ref_book shares     # after the control
    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.depth_sizer.ref_book arms       # classes + plans
    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.depth_sizer.ref_book instrument
    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.depth_sizer.ref_book judge

Runs are started with research.depth_sizer.ref_book run --arm <id> (one run_folds process at a time).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd

from research.burst_sizer import instrument as BI
from research.depth_sizer import build as B
from research.depth_sizer import common as C
from research.depth_sizer import instrument as DI
from research.depth_sizer import judge as DJ
from research.depth_sizer import shares as S
from research.depth_sizer import shares_t90 as T

PREREG = C.HERE / "preregistration_cs_aro.json"
CTL = "cs_aro_b150w35"
ARMS = {"d3cs_neutral_t90_b150w35": ("NNNC_D3_CS_ARO_NEUTRAL_T90", ("f00", "f08")),
        "d3cs_t90_b150w35": ("NNNC_D3_CS_ARO_T90", C.FOLDS),
        "d3cs_placebo_t90_b150w35": ("NNNC_D3_CS_ARO_PLACEBO_T90", C.FOLDS)}
SHARE_OUT = C.HERE / "results" / "shares_t90_cs_aro.feather"
SHARE_FILE = 'str(Path(__file__).resolve().parents[1] / "research" / "depth_sizer" / "results" / "shares_t90_cs_aro.feather")'
OUT_INSTRUMENT, OUT_VERDICT = C.HERE / "instrument_cs_aro.json", C.HERE / "verdict_cs_aro.json"


def _plan_from(src: str, rid: str, cls: str, folds) -> int:
    sp = json.loads((C.FOLDS_DIR / src).read_text())
    p = {k: v for k, v in sp.items() if k not in ("folds", "note", "derived_from")}
    p.update(run_id=rid, base_strategy=cls, config=B.B150W35, derived_from=src,
             note=f"054 step 2 cs_aro reference book {rid} (research/depth_sizer/{PREREG.name})")
    p["folds"] = [dict(f, strategy_class=f"{cls}_{f['fold_id']}", arm_tag=f"{rid}_{f['fold_id']}", status="planned")
                  for f in sp["folds"] if f["fold_id"] in folds]
    if "thresholds" in sp:
        p["thresholds"] = {k: v for k, v in sp["thresholds"].items() if k in folds}
    if len(p["folds"]) != len(folds):
        raise SystemExit(f"REFUSED: {rid}: {len(p['folds'])} folds, expected {len(folds)}")
    (C.FOLDS_DIR / f"plan_{rid}.json").write_text(json.dumps(p, indent=1) + "\n")
    return len(p["folds"])


def build() -> int:
    print({CTL: _plan_from("plan_cs_aro.json", CTL, "NNNC_CS_ARO", C.FOLDS)})
    return 0


def control() -> pd.DataFrame:
    t = BI.trades(CTL)
    if t.attrs["missing"]:
        raise SystemExit(f"REFUSED: {CTL} missing {t.attrs['missing']}")
    t["open_date"] = pd.to_datetime(t["open_date"], utc=True)
    return t.reset_index(drop=True)


def shares() -> int:
    t = control()
    d, b = S.flags(t)
    grid = pd.date_range("2021-01-01", "2026-09-08", freq="15min", tz="UTC")
    s = T.series(t, d, b, grid)
    s.to_feather(SHARE_OUT)
    C.write_json(C.HERE / "shares_t90_cs_aro.json", {"sha256": C.sha256(SHARE_OUT), "control": CTL,
                                                      "fallback_share_of_bars": round(float((s.n < T.MIN).mean()), 4),
                                                      "s_d_quantiles": s.s_d.quantile([.1, .5, .9]).round(3).tolist()})
    print(s[["s_d", "n"]].describe().round(3))
    return 0


def arms() -> int:
    if json.loads((C.HERE / "shares_t90_cs_aro.json").read_text())["sha256"] != C.sha256(SHARE_OUT):
        print("REFUSED: shares_t90_cs_aro.feather changed")
        return 2
    ds = f"    DEPTH_FEATURE = {B.FEAT}\n    DEPTH_SHARE_FILE = {SHARE_FILE}\n"
    body = {"NNNC_D3_CS_ARO_T90": ("the D3 depth sizer on cs_aro, trailing 90-day shares", ds),
            "NNNC_D3_CS_ARO_NEUTRAL_T90": ("instrument arm: weights (1, 1) -- must equal cs_aro",
                                           ds + "    DEPTH_WEIGHTS = (1.0, 1.0)\n"),
            "NNNC_D3_CS_ARO_PLACEBO_T90": ("placebo arm on cs_aro", ds + '    DEPTH_SOURCE = "placebo"\n')}
    for name, (doc, b) in body.items():
        (C.STRAT / "NNNC" / f"{name}.py").write_text(
            f'{B.HEAD}"""{doc} (054 step 2, research/depth_sizer/ref_book.py; GENERATED, {PREREG.name})."""\n\n'
            "import sys\nfrom pathlib import Path\n\nsys.path.append(str(Path(__file__).parent))\n\n"
            "from _depth_sizer import DepthSizerMixin  # noqa: E402\nfrom NNNC_CS_ARO import NNNC_CS_ARO  # noqa: E402\n\n\n"
            f"class {name}(DepthSizerMixin, NNNC_CS_ARO):\n{b}")
        bj = json.loads((C.STRAT / "NNNC" / "NNNC_CS_ARO.json").read_text())
        bj["strategy_name"] = name
        (C.STRAT / "NNNC" / f"{name}.json").write_text(json.dumps(bj, indent=4) + "\n")
    print({rid: _plan_from(f"plan_{CTL}.json", rid, cls, folds) for rid, (cls, folds) in ARMS.items()})
    import importlib

    from research.nnmt.build_arms import key_of

    kb, bad = key_of("NNNC_CS_ARO"), []
    base = importlib.import_module("NNNC_CS_ARO").NNNC_CS_ARO
    for cls in [c for c, _ in ARMS.values()]:
        if key_of(cls) != kb:
            bad.append(f"model key {cls} != NNNC_CS_ARO {kb}")
        a = getattr(importlib.import_module(cls), cls)
        if a.WIDTH_CUTS != base.WIDTH_CUTS:
            bad.append(f"WIDTH_CUTS {cls}")
    if bad:
        print("REFUSED:\n  " + "\n  ".join(bad))
        return 2
    print("model key", kb)
    return 0


def run(rids) -> int:
    from research.burst_sizer.run import busy

    bad = BI_refusals(rids)
    if not os.environ.get("FREQTRADE__API_SERVER__JWT_SECRET_KEY"):
        bad.append("JWT env unset: run under `zsh -ic`")
    if busy():
        bad.append(f"another heavy job is running: {busy()}")
    if bad:
        print("REFUSED:\n  " + "\n  ".join(bad))
        return 2
    env = {**os.environ, "PYTHONPATH": "user_data/strategies"}
    for rid in rids:
        print(f"== {rid}", flush=True)
        rc = subprocess.run([str(C.ROOT / ".venv" / "bin" / "python"), "user_data/strategies/evaluation/run_folds.py",
                             "--plan", f"user_data/strategies/evaluation/folds/plan_{rid}.json"],
                            cwd=C.ROOT, env=env).returncode
        if rc:
            print(f"{rid}: rc {rc}; stopping")
            return rc
    return 0


def BI_refusals(rids) -> list[str]:
    from research.leak_oracle import common as LC

    paths = [q for r in rids for q in C.record_paths(r) if q.is_file()]
    return LC.refusals(paths, PREREG)


def instrument() -> int:
    ctl = BI.trades(CTL)   # raw (string open_date), as the 054 checks expect
    out, ok = {}, True
    for f in ("f00", "f08"):
        a = C.ARMS_DIR / f"d3cs_neutral_t90_b150w35_{f}_{f.upper()}.json"
        b = C.ARMS_DIR / f"{CTL}_{f}_{f.upper()}.json"
        ra, rb = json.loads(a.read_text()), json.loads(b.read_text())
        out[f] = ra["trades_hash"] == rb["trades_hash"]
        ok &= out[f]
    res = {"i_neutral": {**out, "ok": bool(ok)}}
    if ok:
        d3, pl = BI.trades("d3cs_t90_b150w35"), BI.trades("d3cs_placebo_t90_b150w35")
        miss = d3.attrs["missing"] + pl.attrs["missing"]
        if miss:
            res["missing"] = miss
        else:
            res["ii_liveness"] = DI.check_liveness(d3, ctl)
            res["iii_flag"] = DI.check_flag(d3)
            ent = {"d3": BI.check_entries(d3, ctl), "placebo": BI.check_entries(pl, ctl)}
            res["iv_entries"] = {**ent, "ok": all(v["ok"] for v in ent.values())}
            cap = {"d3": BI.check_capital(d3, ctl), "placebo": BI.check_capital(pl, ctl)}
            res["v_capital"] = {**cap, "ok": all(v["ok"] for v in cap.values())}
    res["ok"] = "missing" not in res and all(v["ok"] for v in res.values() if isinstance(v, dict))
    C.write_json(OUT_INSTRUMENT, res)
    print(json.dumps(res, indent=1, default=str))
    return 0 if res["ok"] else 1


def judge() -> int:
    from research.nnnc_switches.judge import judge_one

    pr = json.loads(PREREG.read_text())
    pr["min_control_trades"] = pr["rule"]["min_control_trades"]
    ins = json.loads(OUT_INSTRUMENT.read_text()) if OUT_INSTRUMENT.exists() else {"ok": False}
    out = {"rule_commit": C._git("log", "-1", "--format=%H", "--", str(PREREG.relative_to(C.STRAT))),
           "instrument_ok": bool(ins.get("ok"))}
    if not ins.get("ok"):
        out.update(DJ.decide(False, {}, {}))
    else:
        m, p = judge_one(pr, "d3cs_t90_b150w35", CTL), judge_one(pr, "d3cs_placebo_t90_b150w35", CTL)
        out.update(DJ.decide(True, m, p), d3=m, placebo=p)
    C.write_json(OUT_VERDICT, out)
    print(f"VERDICT: {out['verdict']} {out['why']}")
    return 0


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    stage = argv[0] if argv else ""
    if stage == "run":
        rids = [a for a in argv[1:] if not a.startswith("--")]
        return run(rids or [CTL, *ARMS])
    fn = {"build": build, "shares": shares, "arms": arms, "instrument": instrument, "judge": judge}.get(stage)
    if fn is None:
        print(__doc__)
        return 2
    return fn()


if __name__ == "__main__":
    sys.exit(main())
